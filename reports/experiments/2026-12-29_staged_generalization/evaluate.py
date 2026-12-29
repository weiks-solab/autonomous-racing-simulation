"""100 組獨立驗證：定速預測、GP 共用／逐條推演 × 全段硬剔除／分段避撞 0.3 s（w 50、300、3000），共 9 種策略。

場景沿用 12/02 current_setup 的分布（起點隨機、相距 2～5 m、前車 3～6 m/s、攻方快 0.5～1.0 m/s，抽樣順序相同），
改用 seed 20261229、100 組（gv-000～gv-099），各 21 s，9 種策略共用。
策略只經由正式欄位設定：PaperRolloutOvertakingConfig.rollout、RelativeOvertakingConfig.hard_horizon、
soft_violation_weight；RBF paper_gp_v1、只用平均、ellipse_sigma 0、攻方週期 0.05 s、並排獎勵 0，其餘讀 main。
run_one 同 12/08 decision_period 的 run_one，只在每個可行候選多記一欄 soft_violation 成本（供換邊原因分類）。

    python evaluate.py check                 舊場景 5 場，與 12/08、12/28、12/29 逐項比對，寫入 closed_loop_check.json
    python evaluate.py drive [--workers 24]  每 20 組一批、每批 9 種策略；已完成的場次跳過，可中斷續跑
    python evaluate.py summarize [--upto K]  前 K 批（預設全部）：summary.json、per_episode.csv、圖
    python evaluate.py selftest              統計函式自測
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext, redirect_stdout
import csv
from dataclasses import asdict, replace
import importlib.util
import io
import json
import math
from pathlib import Path
import time
import traceback
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
_spec = importlib.util.spec_from_file_location(
    "per_candidate_staged_evaluate", EXPERIMENTS / "2026-12-29_per_candidate_staged" / "evaluate.py")
pcs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pcs)   # 連帶載入 12/28（st）、12/09（pc）、12/08（dp）、alongside（ev）、12/02（base）與 main
st, pc, dp = pcs.st, pcs.pc, pcs.dp
ev, base = dp.ev, dp.base

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import main  # noqa: E402
from core.track_geometry import world_to_track  # noqa: E402
from strategy.interaction_features import centerline_curvature  # noqa: E402

SEED, EPISODES, BATCH = 20261229, 100, 20
PERIOD, INTERVAL, SECONDS = 0.05, 0.06, 21.0
RBF = "models/compact/paper_gp_v1.npz"
HARD, WEIGHTS = 0.3, (50.0, 300.0, 3000.0)
BOOTSTRAP, BOOT_SEED = 10000, 20261229
STRAIGHT_KAPPA = 0.05   # |κ| 小於此值算直線，1/m（圓角矩形彎道半徑 3 m，κ≈0.33）
# 名稱 → (策略, rollout, hard_horizon, soft_violation_weight)
STRATEGIES = {
    "relative": ("relative", None, None, 0.0),
    "shared_hard": ("paper", "shared", None, 0.0),
    "own_hard": ("paper", "per_candidate", None, 0.0),
    **{f"shared_h0.3_w{w:g}": ("paper", "shared", HARD, w) for w in WEIGHTS},
    **{f"own_h0.3_w{w:g}": ("paper", "per_candidate", HARD, w) for w in WEIGHTS},
}
MODES = ("hard", *(f"h0.3_w{w:g}" for w in WEIGHTS))   # 避撞設定；共用／逐條各一個
RUNS, LOGS = HERE / "runs", HERE / "logs"


# ---------- 場景 ----------

def scenarios() -> list[dict]:
    """同 12/02 base.scenarios() 的抽樣順序與範圍，只換 seed 與組數。"""
    track = main.create_demo_track()
    length = base.track_length(track)
    rng = np.random.default_rng(SEED)
    result = []
    for number in range(EPISODES):
        origin, gap = rng.uniform(0.0, length), rng.uniform(2.0, 5.0)
        front, advantage = rng.uniform(3.0, 6.0), rng.uniform(0.5, 1.0)
        result.append({"episode": f"gv-{number:03d}", "origin": float(origin), "initial_gap": float(gap),
                       "front_speed": float(front), "attacker_speed": float(front + advantage),
                       "origin_curvature": round(float(centerline_curvature(track, float(origin))), 4)})
    return result


def old_scenario(episode: str) -> dict:
    return next(item for item in base.scenarios(base.track_length(main.create_demo_track()))
                if item["episode"] == episode)


# ---------- 單場 ----------

def _config_patches(name: str) -> dict:
    kind, rollout, hard, weight = STRATEGIES[name]
    if kind == "relative":
        return {}
    paper = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
    return {"PAPER_GP_MODEL_PATH": RBF, "PAPER_ROLLOUT_OVERTAKING_CONFIG": replace(
        paper, rollout=rollout, relative=replace(paper.relative, hard_horizon=hard, soft_violation_weight=weight))}


def run_one(name: str, scenario: dict) -> dict:
    """同 dp.run_one（12/08），每個可行候選另記 soft_violation 成本（第 5 欄）。"""
    kind = STRATEGIES[name][0]
    patches = _config_patches(name)
    with (patch.multiple(main, **patches) if patches else nullcontext()):
        return _run(kind, scenario, name)


def _run(strategy_name: str, scenario: dict, name: str) -> dict:
    decisions, box_steps, body_steps, onsets = [], [], [], []
    original = main.StrategyManager
    detect = main.find_vehicle_collisions

    class Recording(original):
        def update(self, observations, track, time_seconds):
            result = super().update(observations, track, time_seconds)
            decision = result[base.ATTACKER]
            snapshot = decision.candidate_snapshot
            if snapshot is not None and abs(snapshot.evaluated_at - time_seconds) < 1e-9:
                attacker = self.strategies[base.ATTACKER]
                feasible = [c for c in snapshot.candidates if c.feasible]
                terms = [dict(c.cost_terms) for c in feasible]
                prediction = attacker.last_target_prediction
                predicted = (None if prediction is None or not prediction.offsets else
                             [float(np.interp(lead, prediction.times, prediction.offsets)) for lead in dp.LEADS])
                decisions.append({
                    "t": round(time_seconds, 3), "target_d": decision.target_d,
                    "speed_limit": decision.speed_limit, "mode": str(decision.mode),
                    "gp_used": any(text.startswith("paper_gp") for text in decision.details),
                    "feasible_targets": sorted({c.maneuver.target_d for c in feasible}),
                    "feasible_count": len(feasible),
                    "alongside": ev._detail_value(decision.details, "alongside"),
                    "rewarded_candidates": sum(1 for t in terms if t.get("alongside", 0.0) < 0.0),
                    # [目標 d, 速度要求, J, 並排獎勵, 軟段侵入成本]
                    "candidates": [[c.maneuver.target_d, c.speed_limit,
                                    round(sum(value for _, value in c.cost_terms), 5),
                                    round(t.get("alongside", 0.0), 5), round(t.get("soft_violation", 0.0), 6)]
                                   for c, t in zip(feasible, terms)],
                    "predicted_front_d": predicted,
                    "predicted_front_d0": None if prediction is None or not prediction.offsets
                    else float(prediction.offsets[0]),
                })
            return result

    def counting(vehicles):
        pairs = detect(vehicles)
        box_steps.append(bool(pairs))
        by_id = {vehicle.vehicle_id: vehicle for vehicle in vehicles}
        attacker, defender = by_id[base.ATTACKER], by_id[base.DEFENDER]
        touching = dp.body_contact(attacker, defender)
        if touching and not (body_steps and body_steps[-1]):
            along, across = dp.contact_frame(attacker, defender)
            onsets.append({"step": len(body_steps), "along_m": round(along, 4), "across_m": round(across, 4)})
        body_steps.append(touching)
        return pairs

    patches = dp.period_patches(PERIOD)
    with patch.multiple(main, **patches):
        patches.update(ev.weight_patches(strategy_name, scenario, 0.0))
    patches.update(StrategyManager=Recording, find_vehicle_collisions=counting)
    started = time.perf_counter()
    with patch.multiple(main, **patches), patch("main.SimulationVisualizer") as visualizer, \
            redirect_stdout(io.StringIO()):
        main.run_simulation()
    wall = time.perf_counter() - started
    track = visualizer.call_args.args[0]
    trajectories = visualizer.return_value.update_vehicles.call_args.kwargs["trajectories"]
    gaps = base.relative_gaps(trajectories[base.ATTACKER], trajectories[base.DEFENDER], track,
                              scenario["initial_gap"])
    front_d = [round(world_to_track(state, track).d, 5) for state in trajectories[base.DEFENDER]]
    config = ev.attacker_config(strategy_name, patches)
    paper = patches["PAPER_ROLLOUT_OVERTAKING_CONFIG"]
    return {**scenario, "strategy": name, "period": PERIOD, "wall_seconds": wall,
            "time_step": main.MODEL_CONFIG.time_step, "relative_gap": [round(g, 5) for g in gaps],
            "front_d": front_d, "collision_steps": int(sum(box_steps)), "body_contact_steps": int(sum(body_steps)),
            "body_contact_onsets": onsets, "decisions": decisions,
            "settings": {"attacker": asdict(config), "defense_decision_period": main.DEFENSE_CONFIG.decision_period,
                         "simulation_seconds": main.SIMULATION_SECONDS,
                         "paper_model": main.PAPER_GP_MODEL_PATH if strategy_name == "paper" else None,
                         "paper": (None if strategy_name != "paper" else {
                             key: value for key, value in asdict(paper).items() if key != "relative"})}}


def _path(name: str, episode: str) -> Path:
    return RUNS / name / f"{episode}.json"


def task(name: str, scenario: dict) -> tuple[str, str, float]:
    """背景程序執行一場並寫檔；已存在就跳過。"""
    path = _path(name, scenario["episode"])
    if path.exists():
        return name, scenario["episode"], 0.0
    try:
        result = run_one(name, scenario)
    except Exception:
        (LOGS / "errors").mkdir(parents=True, exist_ok=True)
        (LOGS / "errors" / f"{name}_{scenario['episode']}.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result), encoding="utf-8")
    temporary.replace(path)   # 寫完才改名，中斷時不留下半份結果
    return name, scenario["episode"], result["wall_seconds"]


# ---------- 核對 ----------

def check() -> None:
    """舊場景：relative／shared_hard 對 12/08，shared 分段對 12/28，own 分段對 12/29；逐項比對。"""
    base_dir = EXPERIMENTS / "2026-12-08_decision_period"
    cases = (("relative", "pv-000", base_dir, "relative"), ("shared_hard", "pv-015", base_dir, "paper"),
             ("shared_h0.3_w50", "pv-000", st.HERE, "staged_h0.3_w50"),
             ("own_h0.3_w50", "pv-000", pcs.HERE, "own_staged_h0.3_w50"),
             ("own_h0.3_w3000", "pv-015", pcs.HERE, "own_staged_h0.3_w3000"))
    with ProcessPoolExecutor(len(cases)) as pool:
        futures = {pool.submit(run_one, name, old_scenario(episode)): (name, episode, folder, old)
                   for name, episode, folder, old in cases}
        report = {}
        for future in as_completed(futures):
            name, episode, folder, old_name = futures[future]
            new = future.result()
            old = dp._load(folder / "runs")[(old_name, PERIOD)][episode]
            report[f"{name}_{episode}"] = {**pcs._same(new, old), "compared_with": f"{folder.name}/{old_name}",
                                           "paper": new["settings"]["paper"],
                                           "hard_horizon": new["settings"]["attacker"]["hard_horizon"],
                                           "soft_violation_weight": new["settings"]["attacker"]["soft_violation_weight"],
                                           "paper_model": new["settings"]["paper_model"],
                                           "wall_seconds": round(new["wall_seconds"], 1)}
    first = scenarios()[0]
    report["gv_scenarios_in_gp_range"] = _range_check(scenarios())
    report["gv-000"] = first
    (HERE / "closed_loop_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def _range_check(items: list[dict]) -> dict:
    """前車、攻方速度與初始速度差是否落在 paper GP 的訓練範圍（初始狀態；閉迴路中的退回另計）。"""
    from strategy.interaction_features import PAPER_FEATURES
    from strategy.paper_gp import PaperGpModel
    model = PaperGpModel.load(RBF)
    rear, front, gap = (PAPER_FEATURES.index(k) for k in ("rear_speed", "front_speed", "gap"))
    low, high = model.relative_speed_range
    inside = [model.lower[front] <= s["front_speed"] <= model.upper[front]
              and model.lower[rear] <= s["attacker_speed"] <= model.upper[rear]
              and low <= s["attacker_speed"] - s["front_speed"] <= high
              and model.lower[gap] <= s["initial_gap"] <= model.upper[gap] for s in items]
    return {"episodes": len(items), "inside": int(sum(inside))}


# ---------- 執行 ----------

def drive(workers: int) -> None:
    items = scenarios()
    (HERE / "scenarios.json").write_text(json.dumps({"seed": SEED, "episodes": items}, indent=1) + "\n",
                                         encoding="utf-8")
    LOGS.mkdir(exist_ok=True)
    order = sorted(STRATEGIES, key=lambda n: (STRATEGIES[n][1] != "per_candidate", STRATEGIES[n][0] == "relative"))
    with ProcessPoolExecutor(workers) as pool:
        for batch in range(EPISODES // BATCH):
            chosen = items[batch * BATCH:(batch + 1) * BATCH]
            todo = [(n, s) for n in order for s in chosen if not _path(n, s["episode"]).exists()]
            started = time.perf_counter()
            print(f"batch {batch + 1}: {len(todo)} runs to do", flush=True)
            futures = [pool.submit(task, n, s) for n, s in todo]
            for done, future in enumerate(as_completed(futures), start=1):
                name, episode, wall = future.result()
                print(f"  [{done}/{len(todo)}] {name} {episode} {wall:.0f} s", flush=True)
            print(f"batch {batch + 1} done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)
            partial = summarize(batch + 1, write_outputs=False)
            (LOGS / f"batch_{batch + 1}.json").write_text(json.dumps(partial, indent=1) + "\n", encoding="utf-8")
            for name in STRATEGIES:
                row = partial["main"][name]
                print(f"  {name:17s} success {row['success']}/{row['episodes']} contact_steps "
                      f"{row['body_contact_steps_total']} switches {row['side_switches_before_lead_total']} "
                      f"no_feasible {row['no_feasible']}", flush=True)


# ---------- 統計 ----------

def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [math.nan, math.nan]
    p = k / n
    center, half = (p + z * z / (2 * n)), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((center - half) / (1 + z * z / n), 4), round((center + half) / (1 + z * z / n), 4)]


def exact_binomial_p(b: int, c: int) -> float | None:
    """exact McNemar：不一致對 b、c 在 H0 下為 Bin(b+c, 0.5)，雙尾。"""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    return round(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n), 5)


def _boot_index(n: int) -> np.ndarray:
    return np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOTSTRAP, n))


def boot_ci(values: np.ndarray) -> list[float]:
    """以場景為單位的 paired bootstrap：差值平均的 95% 百分位區間。"""
    values = np.asarray(values, dtype=float)
    means = values[_boot_index(len(values))].mean(axis=1)
    return [round(float(v), 4) for v in np.percentile(means, [2.5, 97.5])]


def wilcoxon_p(diff: np.ndarray) -> float | None:
    diff = np.asarray(diff, dtype=float)
    if not np.any(diff != 0):
        return None
    return round(float(stats.wilcoxon(diff, zero_method="wilcox").pvalue), 5)


def compare(first: dict[str, dict], second: dict[str, dict]) -> dict:
    """second 相對 first（同一場景）：成功的 exact McNemar 與率差 CI；連續指標的差值、CI 與 Wilcoxon。"""
    episodes = sorted(set(first) & set(second))
    a = np.array([_success(first[e]) for e in episodes], dtype=int)
    b = np.array([_success(second[e]) for e in episodes], dtype=int)
    only_first, only_second = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
    result = {"episodes": len(episodes), "success": {
        "first": int(a.sum()), "second": int(b.sum()), "only_first": only_first, "only_second": only_second,
        "rate_diff": round(float((b - a).mean()), 4), "rate_diff_ci": boot_ci(b - a),
        "mcnemar_p": exact_binomial_p(only_first, only_second)}}
    for key in ("body_contact_steps", "side_switches_before_lead_total", "no_feasible", "first_lead_censored"):
        diff = np.array([second[e][key] - first[e][key] for e in episodes], dtype=float)
        result[key] = {"mean_diff": round(float(diff.mean()), 4), "median_diff": round(float(np.median(diff)), 4),
                       "mean_diff_ci": boot_ci(diff), "lower": int(np.sum(diff < 0)), "same": int(np.sum(diff == 0)),
                       "higher": int(np.sum(diff > 0)), "wilcoxon_p": wilcoxon_p(diff)}
    both = [e for e in episodes if first[e]["first_lead_s"] is not None and second[e]["first_lead_s"] is not None]
    diff = np.array([second[e]["first_lead_s"] - first[e]["first_lead_s"] for e in both])
    result["first_lead_both"] = {"episodes": len(both),
                                 "median_diff": None if not both else round(float(np.median(diff)), 3),
                                 "mean_diff_ci": None if not both else boot_ci(diff),
                                 "wilcoxon_p": None if not both else wilcoxon_p(diff)}
    return result


def _success(metrics: dict) -> bool:
    return pc._success(metrics)


# ---------- 指標 ----------

def episode_metrics(item: dict) -> dict:
    """dp.episode_metrics（含 ev 的換邊分類）＋原側帶軟懲罰的換邊、選中帶軟懲罰的決策、首次領先以 21 s 設限。"""
    m = dp.episode_metrics(item)
    lead_t = m["first_lead_s"]
    before = [d for d in item["decisions"] if lead_t is None or d["t"] < lead_t]
    penalized = chosen_soft = 0
    if "staged_records" in item:   # 舊 20 組（12/28、12/29）：侵入記在 staged_records，候選沒有第 5 欄
        soft = st._soft_metrics(item, lead_t)
        penalized, chosen_soft = (soft["side_switches_same_speed_penalized_before_lead"],
                                  soft["chosen_soft_decisions_before_lead"])
    elif before and before[0]["candidates"] and len(before[0]["candidates"][0]) > 4:
        for previous, current in zip(before, before[1:]):
            if current["target_d"] != previous["target_d"] and ev._side(previous["target_d"]) * ev._side(
                    current["target_d"]) < 0:
                penalized += any(c[0] == previous["target_d"] and c[1] == current["speed_limit"] and c[4] > 0.0
                                 for c in current["candidates"])
        for d in before:
            chosen_soft += any(c[0] == d["target_d"] and c[1] == d["speed_limit"] and c[4] > 0.0
                               for c in d["candidates"])
    m.update({"side_switches_same_speed_penalized_before_lead": penalized,
              "chosen_soft_decisions_before_lead": chosen_soft,
              "first_lead_censored": SECONDS if lead_t is None else lead_t,
              "success": _success(m),
              "side_switches_before_lead_total": sum(m[f"side_switches_before_lead_{k}"] for k in ev.SWITCH_CLASSES)})
    return m


def aggregate(ms: dict[str, dict]) -> dict:
    values = list(ms.values())
    result = dp._aggregate(values)
    n, k = len(values), sum(m["success"] for m in values)
    success = [m["first_lead_s"] for m in values if m["success"]]
    alongside = [m["first_alongside_s"] for m in values if m["first_alongside_s"] is not None]
    result.update({
        "success": k, "success_rate": round(k / n, 4), "success_ci": wilson(k, n),
        "success_first_lead_median_s": None if not success else round(float(np.median(success)), 3),
        "first_alongside_median_s": None if not alongside else round(float(np.median(alongside)), 3),
        "episodes_with_alongside": len(alongside),
        "side_switches_per_s_before_lead": round(
            result["side_switches_before_lead_total"] / max(result["decisions_before_lead"] * INTERVAL, 1e-9), 3),
        "side_switches_same_speed_penalized_before_lead": sum(
            m["side_switches_same_speed_penalized_before_lead"] for m in values),
        "chosen_soft_decisions_before_lead": sum(m["chosen_soft_decisions_before_lead"] for m in values),
        "gp_used_fraction": round(result["gp_used"] / max(result["decisions"], 1), 4),
        "seconds_per_decision_median": round(float(np.median([m["seconds_per_decision"] for m in values])), 4),
    })
    return result


def _settings_problem(name: str, item: dict) -> str | None:
    kind, rollout, hard, weight = STRATEGIES[name]
    attacker, paper = item["settings"]["attacker"], item["settings"]["paper"]
    checks = [attacker["decision_period"] == PERIOD, attacker["alongside_weight"] == 0.0,
              attacker["progress_weight"] == 4.0, attacker["switch_weight"] == 0.0,
              item["settings"]["simulation_seconds"] == SECONDS]
    if kind == "paper":
        checks += [item["settings"]["paper_model"] == RBF, paper["rollout"] == rollout, paper["mean_only"],
                   paper["ellipse_sigma"] == 0.0, attacker["hard_horizon"] == hard,
                   attacker["soft_violation_weight"] == weight]
    else:
        checks += [attacker["hard_horizon"] is None]
    return None if all(checks) else f"{name} {item['episode']}"


def _groups(scenario: dict) -> dict:
    front, diff, gap = scenario["front_speed"], scenario["attacker_speed"] - scenario["front_speed"], \
        scenario["initial_gap"]
    return {"front_speed": "3-4" if front < 4 else ("4-5" if front < 5 else "5-6"),
            "speed_diff": "0.5-0.75" if diff < 0.75 else "0.75-1.0",
            "initial_gap": "2-3" if gap < 3 else ("3-4" if gap < 4 else "4-5"),
            "start": "straight" if abs(scenario["origin_curvature"]) < STRAIGHT_KAPPA else "curve"}


GROUP_ORDER = {"front_speed": ("3-4", "4-5", "5-6"), "speed_diff": ("0.5-0.75", "0.75-1.0"),
               "initial_gap": ("2-3", "3-4", "4-5"), "start": ("straight", "curve")}


def _key_comparisons(ms: dict[str, dict[str, dict]]) -> dict:
    pairs = {f"{b}_vs_{a}": (a, b) for a, b in (
        ("shared_hard", "own_h0.3_w50"), ("shared_hard", "own_h0.3_w3000"), ("shared_hard", "own_h0.3_w300"),
        ("relative", "own_h0.3_w50"), ("relative", "own_h0.3_w3000"), ("relative", "shared_hard"),
        ("own_hard", "own_h0.3_w50"), ("own_hard", "own_h0.3_w3000"),
        ("shared_hard", "own_hard"),
        *((f"shared_h0.3_w{w:g}", f"own_h0.3_w{w:g}") for w in WEIGHTS),
        *((f"shared_hard", f"shared_h0.3_w{w:g}") for w in WEIGHTS),
        ("shared_h0.3_w300", "shared_h0.3_w50"), ("shared_h0.3_w300", "shared_h0.3_w3000"),
        ("own_h0.3_w300", "own_h0.3_w50"), ("own_h0.3_w300", "own_h0.3_w3000"))}
    return {key: compare(ms[a], ms[b]) for key, (a, b) in pairs.items()}


def _interaction(ms: dict[str, dict[str, dict]]) -> dict:
    """Δ_m＝own_m−shared_m（每場成功 0／1 之差）；交互作用＝Δ_staged−Δ_hard，以場景為單位 bootstrap。"""
    episodes = sorted(ms["shared_hard"])
    success = {name: np.array([int(ms[name][e]["success"]) for e in episodes]) for name in STRATEGIES}
    contact = {name: np.array([ms[name][e]["body_contact_steps"] for e in episodes], dtype=float)
               for name in STRATEGIES}
    delta, steps = {}, {}
    for mode in MODES:
        own, shared = ("own_hard", "shared_hard") if mode == "hard" else (f"own_{mode}", f"shared_{mode}")
        delta[mode], steps[mode] = success[own] - success[shared], contact[own] - contact[shared]
    result = {"per_candidate_effect": {mode: {"success_diff": round(float(delta[mode].mean()), 4),
                                              "success_diff_ci": boot_ci(delta[mode]),
                                              "contact_steps_diff": round(float(steps[mode].mean()), 3),
                                              "contact_steps_diff_ci": boot_ci(steps[mode])} for mode in MODES},
              "interaction_vs_hard": {}}
    for mode in MODES[1:]:
        value = delta[mode] - delta["hard"]
        result["interaction_vs_hard"][mode] = {"success": round(float(value.mean()), 4), "success_ci": boot_ci(value),
                                               "contact_steps": round(float((steps[mode] - steps["hard"]).mean()), 3),
                                               "contact_steps_ci": boot_ci(steps[mode] - steps["hard"])}
    return result


def _grouped(ms: dict[str, dict[str, dict]], scenes: dict[str, dict]) -> dict:
    result = {}
    for factor, levels in GROUP_ORDER.items():
        result[factor] = {}
        for level in levels:
            episodes = [e for e in scenes if _groups(scenes[e])[factor] == level]
            result[factor][level] = {"episodes": len(episodes), **{
                name: {"success": sum(ms[name][e]["success"] for e in episodes),
                       "body_contact_steps": sum(ms[name][e]["body_contact_steps"] for e in episodes),
                       "first_lead_median_s": None if not episodes else round(float(np.median(
                           [ms[name][e]["first_lead_censored"] for e in episodes])), 3)}
                for name in STRATEGIES}}
    return result


def _old_20() -> dict:
    """舊 20 組（seed 20261202）的同 9 種策略，直接讀 12/08、12/09、12/28、12/29 的結果，不與新結果合併。"""
    sources = {"relative": ("2026-12-08_decision_period", "relative"),
               "shared_hard": ("2026-12-08_decision_period", "paper"),
               "own_hard": ("2026-12-09_per_candidate_rollout", "paper_own"),
               **{f"shared_h0.3_w{w:g}": ("2026-12-28_staged_responsibility", f"staged_h0.3_w{w:g}") for w in WEIGHTS},
               **{f"own_h0.3_w{w:g}": ("2026-12-29_per_candidate_staged", f"own_staged_h0.3_w{w:g}") for w in WEIGHTS}}
    loaded, ms = {}, {}
    for name, (folder, strategy) in sources.items():
        if folder not in loaded:
            loaded[folder] = dp._load(EXPERIMENTS / folder / "runs")
        items = loaded[folder][(strategy, PERIOD)]
        ms[name] = {e: episode_metrics(item) for e, item in items.items()}
    return {"aggregate": {name: aggregate(m) for name, m in ms.items()}, "key": _key_comparisons(ms)}


def summarize(upto: int | None = None, write_outputs: bool = True) -> dict:
    scenes = {s["episode"]: s for s in scenarios()[:BATCH * (upto or EPISODES // BATCH)]}
    ms, problems, missing = {}, [], []
    for name in STRATEGIES:
        ms[name] = {}
        for episode in scenes:
            path = _path(name, episode)
            if not path.exists():
                missing.append(f"{name} {episode}")
                continue
            item = json.loads(path.read_text(encoding="utf-8"))
            problem = _settings_problem(name, item)
            if problem:
                problems.append(problem)
            ms[name][episode] = episode_metrics(item)
    complete = [e for e in scenes if all(e in ms[name] for name in STRATEGIES)]
    ms = {name: {e: ms[name][e] for e in complete} for name in STRATEGIES}
    summary = {"seed": SEED, "episodes": len(complete), "missing": missing, "settings_problems": problems,
               "main": {name: aggregate(ms[name]) for name in STRATEGIES},
               "key": _key_comparisons(ms), "interaction": _interaction(ms),
               "groups": _grouped(ms, {e: scenes[e] for e in complete})}
    if not write_outputs:
        return summary
    summary["old_20"] = _old_20()
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    keys = ("success", "first_lead_s", "first_alongside_s", "body_contact_steps", "body_contact_events",
            "contact_events_side", "contact_events_longitudinal", "collision_steps",
            "side_switches_before_lead_total", "side_switches_before_lead_all_rejected",
            "side_switches_before_lead_same_speed_rejected", "side_switches_before_lead_same_speed_feasible",
            "side_switches_same_speed_penalized_before_lead", "no_feasible", "target_switches",
            "decisions_before_lead", "gp_used", "wall_seconds", "seconds_per_decision")
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("episode", "strategy", "origin", "initial_gap", "front_speed", "attacker_speed",
                         "origin_curvature", *(f"{f}_group" for f in GROUP_ORDER), *keys))
        for e in complete:
            s, groups = scenes[e], _groups(scenes[e])
            for name in STRATEGIES:
                m = ms[name][e]
                writer.writerow((e, name, round(s["origin"], 3), round(s["initial_gap"], 3), round(s["front_speed"], 3),
                                 round(s["attacker_speed"], 3), s["origin_curvature"],
                                 *(groups[f] for f in GROUP_ORDER), *(m[k] for k in keys)))
    plot(summary)
    print(json.dumps({"episodes": summary["episodes"], "missing": len(missing), "settings_problems": problems,
                      **{n: [r["success"], r["body_contact_steps_total"], r["side_switches_before_lead_total"]]
                         for n, r in summary["main"].items()}}, indent=1))
    return summary


# ---------- 圖 ----------

INK, MUTED, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SHARED, OWN, CONST = "#257de0", "#f47230", "#666666"   # 參考色票第 1、2 槽；定速預測用次要墨色
SEQUENTIAL = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
LABELS = {"relative": "constant-speed", "shared_hard": "shared, hard", "own_hard": "per-cand., hard",
          **{f"shared_h0.3_w{w:g}": f"shared, 0.3 s w{w:g}" for w in WEIGHTS},
          **{f"own_h0.3_w{w:g}": f"per-cand., 0.3 s w{w:g}" for w in WEIGHTS}}
ORDER = ("relative", "shared_hard", "own_hard", *(f"shared_h0.3_w{w:g}" for w in WEIGHTS),
         *(f"own_h0.3_w{w:g}" for w in WEIGHTS))


def _color(name: str) -> str:
    return CONST if name == "relative" else (OWN if name.startswith("own") else SHARED)


def _style(axis) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(BASELINE)
    axis.tick_params(colors=MUTED, labelsize=8)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def plot(summary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    main_rows, n = summary["main"], summary["episodes"]
    y = np.arange(len(ORDER))[::-1]

    # 圖 1：零接觸成功率（Wilson 95% CI）與車身接觸步數
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    for row, name in zip(y, ORDER):
        r = main_rows[name]
        low, high = r["success_ci"]
        left.plot([low * 100, high * 100], [row, row], color=_color(name), linewidth=2, solid_capstyle="round")
        left.plot(r["success_rate"] * 100, row, "o", color=_color(name), markersize=8,
                  markeredgecolor="white", markeredgewidth=1.5)
        left.text(high * 100 + 1.5, row, f"{r['success']}/{n}", va="center", fontsize=8, color=INK)
        right.barh(row, r["body_contact_steps_total"], height=0.6, color=_color(name))
        right.text(r["body_contact_steps_total"], row, f" {r['body_contact_steps_total']}", va="center",
                   fontsize=8, color=INK)
    left.set_yticks(y, [LABELS[name] for name in ORDER], color=INK)
    left.set_xlim(0, 105)
    left.set_xlabel("contact-free overtake success (%), 95% Wilson CI", color=MUTED, fontsize=9)
    right.set_xlabel("body-contact steps (sum over episodes)", color=MUTED, fontsize=9)
    right.set_xlim(0, max(r["body_contact_steps_total"] for r in main_rows.values()) * 1.18 + 1)
    for axis in (left, right):
        _style(axis)
    handles = [Line2D([], [], color=c, marker="o", linewidth=0, markersize=7) for c in (CONST, SHARED, OWN)]
    figure.legend(handles, ["constant-speed prediction", "GP shared rollout", "GP per-candidate rollout"],
                  loc="outside lower center", ncol=3, frameon=False, fontsize=8, labelcolor=INK)
    figure.suptitle(f"{n} new episodes (seed {SEED}), 21 s each, same initial conditions for all strategies",
                    color=MUTED, fontsize=9, x=0.01, ha="left")
    figure.savefig(HERE / "strategies.png", dpi=150, facecolor="white")
    plt.close(figure)

    # 圖 2：逐條推演的效果 Δ_m＝per-candidate − shared（paired bootstrap 95% CI）
    effect = summary["interaction"]["per_candidate_effect"]
    names = {"hard": "hard (whole 1 s)", **{f"h0.3_w{w:g}": f"0.3 s, w{w:g}" for w in WEIGHTS}}
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
    ys = np.arange(len(MODES))[::-1]
    for row, mode in zip(ys, MODES):
        e = effect[mode]
        for axis, value, ci, scale in ((left, e["success_diff"], e["success_diff_ci"], 100),
                                       (right, e["contact_steps_diff"], e["contact_steps_diff_ci"], 1)):
            axis.plot([ci[0] * scale, ci[1] * scale], [row, row], color=OWN, linewidth=2, solid_capstyle="round")
            axis.plot(value * scale, row, "o", color=OWN, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
            axis.annotate(f"{value * scale:+.1f}", (value * scale, row), xytext=(0, 7), textcoords="offset points",
                          ha="center", fontsize=8, color=INK)
    left.set_yticks(ys, [names[m] for m in MODES], color=INK)
    left.set_xlabel("success: per-candidate − shared (percentage points)", color=MUTED, fontsize=9)
    right.set_xlabel("body-contact steps per episode: per-candidate − shared", color=MUTED, fontsize=9)
    for axis in (left, right):
        _style(axis)
        axis.axvline(0, color=BASELINE, linewidth=1)
        axis.set_ylim(-0.6, len(MODES) - 0.4)
    figure.suptitle("Effect of per-candidate rollout under each collision-avoidance setting "
                    "(paired bootstrap 95% CI over episodes)", color=MUTED, fontsize=9, x=0.01, ha="left")
    figure.savefig(HERE / "per_candidate_effect.png", dpi=150, facecolor="white")
    plt.close(figure)

    # 圖 3：分組成功率熱圖（探索用）
    from matplotlib.colors import ListedColormap
    groups = summary["groups"]
    rows = [(factor, level) for factor, levels in GROUP_ORDER.items() for level in levels]
    data = np.array([[groups[f][l][name]["success"] / max(groups[f][l]["episodes"], 1) for name in ORDER]
                     for f, l in rows])
    figure, axis = plt.subplots(figsize=(10, 4.8), layout="constrained")
    image = axis.imshow(data * 100, cmap=ListedColormap(SEQUENTIAL), vmin=0, vmax=100, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(ORDER)):
            value = data[i, j] * 100
            axis.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=8,
                      color="white" if value >= 60 else INK)
    factor_names = {"front_speed": "front speed (m/s)", "speed_diff": "speed diff (m/s)",
                    "initial_gap": "initial gap (m)", "start": "start"}
    axis.set_yticks(range(len(rows)), [f"{factor_names[f]} {l}  (n={groups[f][l]['episodes']})" for f, l in rows],
                    fontsize=8, color=INK)
    axis.set_xticks(range(len(ORDER)), [LABELS[name] for name in ORDER], rotation=30, ha="right", fontsize=8,
                    color=INK)
    for edge in np.cumsum([len(v) for v in GROUP_ORDER.values()])[:-1]:
        axis.axhline(edge - 0.5, color="white", linewidth=3)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    bar = figure.colorbar(image, ax=axis, shrink=0.8)
    bar.set_label("contact-free success (%)", color=MUTED, fontsize=9)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    bar.outline.set_visible(False)
    figure.suptitle("Success by scenario group (exploratory; small groups, no multiple-comparison correction)",
                    color=MUTED, fontsize=9, x=0.01, ha="left")
    figure.savefig(HERE / "groups.png", dpi=150, facecolor="white")
    plt.close(figure)


def selftest() -> None:
    for b, c in ((0, 0), (3, 0), (5, 9), (12, 4), (30, 31)):
        p = exact_binomial_p(b, c)
        ref = None if b + c == 0 else stats.binomtest(min(b, c), b + c, 0.5).pvalue
        assert (p is None and ref is None) or abs(p - ref) < 1e-4, (b, c, p, ref)
    values = np.r_[np.ones(30), np.zeros(70)]
    assert boot_ci(values) == boot_ci(values)
    low, high = boot_ci(values)
    assert low < 0.3 < high, (low, high)
    assert wilson(18, 20)[0] < 0.9 < wilson(18, 20)[1]
    print("selftest ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "drive", "summarize", "selftest"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--upto", type=int)
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "drive":
        drive(args.workers)
    elif args.command == "summarize":
        summarize(args.upto)
    else:
        selftest()
