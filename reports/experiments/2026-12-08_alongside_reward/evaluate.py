"""首次並排獎勵 alongside_weight 的閉迴路評估：main 預設場景掃權重，再跑 12/02 同一批 20 組成對。

沿用 2026-12-02_current_setup/evaluate.py 的初始條件、patch 與車距計算（直接載入該檔）；設定一律讀 main 目前的值，
只覆寫攻方的 alongside_weight。另記錄每次攻方決策哪些目標 d 仍有可行候選，用來區分換邊是否因上一步目標全被剔除。
    python evaluate.py main <paper|relative> --weight w                 main 預設場景一場，寫入 runs_main/<策略>_w<w>.json
    python evaluate.py run <paper|relative> --weight w [--shard i/n]    20 組，寫入 runs/<策略>_w<w>_<i>of<n>.json
    python evaluate.py summarize                                         輸出 summary.json、per_episode.csv
"""

import argparse
from contextlib import redirect_stdout
import csv
from dataclasses import asdict, replace
import importlib.util
import io
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "2026-12-02_current_setup"
_spec = importlib.util.spec_from_file_location("current_setup_evaluate", BASELINE / "evaluate.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)  # 會把專案根目錄加入 sys.path 並載入 main

import numpy as np  # noqa: E402

import main  # noqa: E402

STRATEGIES = ("paper", "relative")
ALONGSIDE = 0.6  # 碰撞框長（兩車相同）；後軸 s 差小於此值即碰撞框縱向重疊，與策略的並排定義相同


def weight_patches(strategy: str, scenario: dict, weight: float) -> dict:
    patches = base.patches_for(strategy, scenario)
    if strategy == "paper":
        paper = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
        patches["PAPER_ROLLOUT_OVERTAKING_CONFIG"] = replace(
            paper, relative=replace(paper.relative, alongside_weight=weight))
    else:
        patches["RELATIVE_OVERTAKING_CONFIG"] = replace(
            patches.get("RELATIVE_OVERTAKING_CONFIG", main.RELATIVE_OVERTAKING_CONFIG), alongside_weight=weight)
    return patches


def attacker_config(strategy: str, patches: dict):
    get = lambda name: patches.get(name, getattr(main, name))  # noqa: E731
    return (get("PAPER_ROLLOUT_OVERTAKING_CONFIG").relative if strategy == "paper"
            else get("RELATIVE_OVERTAKING_CONFIG"))


def _detail_value(details, key: str) -> float | None:
    text = next((item for item in details if item.startswith(key + "=")), None)
    return None if text is None else float(text[len(key) + 1:])


def run_one(strategy: str, scenario: dict, weight: float) -> dict:
    decisions, collision_steps = [], []
    original = main.StrategyManager
    detect = main.find_vehicle_collisions

    class Recording(original):
        def update(self, observations, track, time_seconds):
            result = super().update(observations, track, time_seconds)
            decision = result[base.ATTACKER]
            snapshot = decision.candidate_snapshot
            if snapshot is not None and abs(snapshot.evaluated_at - time_seconds) < 1e-9:
                feasible = [c for c in snapshot.candidates if c.feasible]
                rewards = [dict(c.cost_terms).get("alongside", 0.0) for c in feasible]
                decisions.append({
                    "t": round(time_seconds, 3), "target_d": decision.target_d,
                    "speed_limit": decision.speed_limit, "mode": str(decision.mode),
                    "gp_used": any(text.startswith("paper_gp") for text in decision.details),
                    "feasible_targets": sorted({c.maneuver.target_d for c in feasible}),
                    "feasible_count": len(feasible),
                    "alongside": _detail_value(decision.details, "alongside"),
                    "rewarded_candidates": sum(1 for value in rewards if value < 0.0),
                    # 每個可行候選：[目標 d, 速度要求, J, 首次並排獎勵]；用來看獎勵在候選之間的差距。
                    "candidates": [[c.maneuver.target_d, c.speed_limit,
                                    round(sum(value for _, value in c.cost_terms), 5), round(reward, 5)]
                                   for c, reward in zip(feasible, rewards)],
                })
            return result

    def counting(vehicles):
        pairs = detect(vehicles)
        collision_steps.append(bool(pairs))
        return pairs

    patches = weight_patches(strategy, scenario, weight)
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
    config = attacker_config(strategy, patches)
    return {**scenario, "strategy": strategy, "alongside_weight": weight, "wall_seconds": wall,
            "time_step": main.MODEL_CONFIG.time_step, "relative_gap": [round(g, 5) for g in gaps],
            "collision_steps": int(sum(collision_steps)), "decisions": decisions,
            "settings": {"attacker": asdict(config), "defense": asdict(main.DEFENSE_CONFIG),
                         "paper_model": main.PAPER_GP_MODEL_PATH if strategy == "paper" else None,
                         "paper": (None if strategy != "paper" else {
                             key: value for key, value in asdict(main.PAPER_ROLLOUT_OVERTAKING_CONFIG).items()
                             if key != "relative"})}}


def _write(path: Path, strategy: str, weight: float, results: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({
        "strategy": strategy, "alongside_weight": weight, "episodes": base.EPISODES, "seed": base.SEED,
        "seconds": main.SIMULATION_SECONDS, "lead_margin": base.LEAD_MARGIN,
        "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "results": results}, default=str) + "\n",
        encoding="utf-8")


def run(strategy: str, weight: float, shard: str) -> None:
    index, count = (int(part) for part in shard.split("/"))
    track_len = base.track_length(main.create_demo_track())
    chosen = [item for number, item in enumerate(base.scenarios(track_len)) if number % count == index]
    results = []
    for scenario in chosen:
        results.append(run_one(strategy, scenario, weight))
        print(f"{strategy} w={weight:g} {scenario['episode']} done in {results[-1]['wall_seconds']:.0f} s", flush=True)
    _write(HERE / "runs" / f"{strategy}_w{weight:g}_{index}of{count}.json", strategy, weight, results)


def run_main_scene(strategy: str, weight: float) -> None:
    specs = {spec.vehicle_id: spec for spec in main.VEHICLE_SPECS}
    rear, front = specs[base.ATTACKER], specs[base.DEFENDER]
    scenario = {"episode": "main", "origin": rear.start_s, "initial_gap": front.start_s - rear.start_s,
                "front_speed": front.target_speed, "attacker_speed": rear.target_speed}
    result = run_one(strategy, scenario, weight)
    _write(HERE / "runs_main" / f"{strategy}_w{weight:g}.json", strategy, weight, [result])
    print(f"main {strategy} w={weight:g}: {json.dumps(episode_metrics(result))}", flush=True)


def _side(value: float) -> int:
    return 0 if value == 0.0 else (1 if value > 0.0 else -1)


def reward_changes(decisions: list[dict]) -> dict:
    """單步比對：獎勵生效的決策中，拿掉獎勵後依策略的選擇規則重選，選擇是否改變；不代表閉迴路。

    選擇規則同 RelativeOvertakingStrategy：J 最小，同分先保留上一步目標，再保留上一步速度要求。
    J 記錄時已四捨五入到 1e-5，極接近的同分可能與實際不同。
    """
    active = changed = spread_positive = agrees = 0
    previous = (0.0, None)  # StrategyDecision 的初始值
    for decision in decisions:
        candidates = decision.get("candidates")
        if candidates and any(c[3] < 0.0 for c in candidates):
            active += 1
            rewards = [c[3] for c in candidates]
            spread_positive += max(rewards) - min(rewards) > 0.0

            def pick(use_reward: bool):
                return min(candidates, key=lambda c: (c[2] - (0.0 if use_reward else c[3]),
                                                      c[0] != previous[0], c[1] != previous[1]))
            with_reward, without = pick(True), pick(False)
            changed += (with_reward[0], with_reward[1]) != (without[0], without[1])
            # 不加獎勵時會選的候選，本身就拿到最大的獎勵（獎勵與既有成本同向）。
            agrees += without[3] <= min(rewards) + 1e-9
        previous = (decision["target_d"], decision["speed_limit"])
    return {"reward_active_decisions": active, "reward_spread_decisions": spread_positive,
            "reward_changed_choice": changed, "reward_agrees_with_choice_without_reward": agrees}


SWITCH_CLASSES = ("all_rejected", "same_speed_rejected", "same_speed_feasible")


def switch_class(previous: dict, current: dict) -> str:
    """上一步目標 d 在本次決策的可行性：全被剔除／本次所選速度被剔除、只剩其他速度／同速度仍可行。"""
    old = [c for c in current["candidates"] if c[0] == previous["target_d"]]
    if not old:
        return "all_rejected"
    return "same_speed_feasible" if any(c[1] == current["speed_limit"] for c in old) else "same_speed_rejected"


def episode_metrics(item: dict) -> dict:
    """換目標與換邊只計首次領先之前（攻方仍在後方或並排）的決策；沒有領先就計整場。"""
    dt = item["time_step"]
    gaps = np.array(item["relative_gap"])
    lead = np.flatnonzero(gaps < -base.LEAD_MARGIN)
    alongside = np.flatnonzero(gaps < ALONGSIDE)
    lead_t = None if len(lead) == 0 else float(lead[0] * dt)
    decisions = item["decisions"]
    before = [d for d in decisions if lead_t is None or d["t"] < lead_t]
    # 換邊＝新舊目標分在中心線兩側；voluntary＝上一步目標仍有可行候選（不論速度），forced＝全被剔除。
    switches = {f"{kind}_switches_before_lead_{name}": 0
                for kind in ("target", "side") for name in SWITCH_CLASSES}
    for previous, current in zip(before, before[1:]):
        if current["target_d"] == previous["target_d"]:
            continue
        name = switch_class(previous, current)
        switches[f"target_switches_before_lead_{name}"] += 1
        if _side(previous["target_d"]) * _side(current["target_d"]) < 0:
            switches[f"side_switches_before_lead_{name}"] += 1
    for kind in ("target", "side"):
        switches[f"{kind}_switches_before_lead_forced"] = switches[f"{kind}_switches_before_lead_all_rejected"]
        switches[f"{kind}_switches_before_lead_voluntary"] = (
            switches[f"{kind}_switches_before_lead_same_speed_rejected"]
            + switches[f"{kind}_switches_before_lead_same_speed_feasible"])
    targets = [d["target_d"] for d in decisions]
    return {
        "first_lead_s": None if lead_t is None else round(lead_t, 3),
        "first_alongside_s": None if len(alongside) == 0 else round(float(alongside[0] * dt), 3),
        "final_gap_m": round(float(gaps[-1]), 3), "ahead_at_end": bool(gaps[-1] < -base.LEAD_MARGIN),
        "collision_steps": item["collision_steps"],
        "target_switches": sum(1 for a, b in zip(targets, targets[1:]) if a != b),
        "decisions": len(decisions), "decisions_before_lead": len(before),
        **switches,
        "no_feasible": sum(1 for d in decisions if "no_feasible" in d["mode"]),
        "reward_selected_before_lead": sum(1 for d in before if (d["alongside"] or 0.0) < 0.0),
        "reward_available_before_lead": sum(1 for d in before if d["rewarded_candidates"] > 0),
        "gp_used": sum(1 for d in decisions if d["gp_used"]),
        "wall_seconds": round(item["wall_seconds"], 1),
        **reward_changes(decisions),
    }


def _load(folder: Path) -> dict[tuple[str, float], dict[str, dict]]:
    runs: dict[tuple[str, float], dict[str, dict]] = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data["results"]:
            runs.setdefault((data["strategy"], float(data["alongside_weight"])), {})[item["episode"]] = item
    return runs


def _aggregate(ms: list[dict]) -> dict:
    leads = [m["first_lead_s"] for m in ms if m["first_lead_s"] is not None]
    def total(key: str) -> int | None:
        values = [m[key] for m in ms]
        return None if any(value is None for value in values) else int(sum(values))
    return {
        "episodes": len(ms), "episodes_with_lead": len(leads),
        "first_lead_s_median": None if not leads else float(np.median(leads)),
        "collision_steps_total": total("collision_steps"),
        "episodes_with_collision": sum(m["collision_steps"] > 0 for m in ms),
        "target_switches_total": total("target_switches"),
        **{key: total(key) for key in ms[0] if key.endswith(tuple(SWITCH_CLASSES) + ("voluntary", "forced"))},
        **{key: total(key) for key in (
            "decisions_before_lead", "reward_selected_before_lead", "reward_available_before_lead",
            "no_feasible", "gp_used", "decisions", "reward_active_decisions", "reward_spread_decisions",
            "reward_changed_choice", "reward_agrees_with_choice_without_reward")},
        "wall_seconds_mean": float(np.mean([m["wall_seconds"] for m in ms])),
    }


def _paired(zero: dict[str, dict], other: dict[str, dict]) -> dict:
    """逐場比較：權重 > 0 相對 w=0 較少／相同／較多（首次領先：較早／相同／較晚，未領先視為最晚）。"""
    episodes = sorted(set(zero) & set(other))
    result = {}
    for key in ("side_switches_before_lead_voluntary", "side_switches_before_lead_same_speed_feasible",
                "target_switches_before_lead_voluntary", "collision_steps", "first_lead_s"):
        def value(m):
            return np.inf if m[key] is None else m[key]
        diff = [value(other[e]) - value(zero[e]) for e in episodes]
        result[key] = {"lower": int(sum(d < 0 for d in diff)), "same": int(sum(d == 0 for d in diff)),
                       "higher": int(sum(d > 0 for d in diff))}
    return result


def reward_window(items: dict[str, dict]) -> dict:
    """權重 > 0 的一組結果：獎勵生效（任一可行候選有獎勵）的決策與首次領先前換邊的關係，車距為後軸 s 差。"""
    window_gaps, side_gaps, inside, j_gaps, reward_gaps = [], [], 0, [], []
    for item in items.values():
        dt, gaps = item["time_step"], item["relative_gap"]
        lead = np.flatnonzero(np.array(gaps) < -base.LEAD_MARGIN)
        before = [d for d in item["decisions"] if len(lead) == 0 or d["t"] < lead[0] * dt]
        gap_at = lambda d: gaps[int(round(d["t"] / dt))]  # noqa: E731
        for decision in before:
            candidates = decision["candidates"]
            if decision["rewarded_candidates"] == 0:
                continue
            window_gaps.append(gap_at(decision))
            # 不加獎勵時的最佳候選 b，與其他目標 d 中不加獎勵最佳的候選 o：J 差（o−b）與獎勵差（b−o，負＝b 獎勵較大）。
            best = min(candidates, key=lambda c: c[2] - c[3])
            others = [c for c in candidates if c[0] != best[0]]
            if others:
                other = min(others, key=lambda c: c[2] - c[3])
                j_gaps.append((other[2] - other[3]) - (best[2] - best[3]))
                reward_gaps.append(best[3] - other[3])
        for previous, current in zip(before, before[1:]):
            if (_side(previous["target_d"]) * _side(current["target_d"]) < 0
                    and switch_class(previous, current) != "all_rejected"):
                side_gaps.append(gap_at(current))
                inside += current["rewarded_candidates"] > 0
    percentile = lambda values, q: [round(float(v), 2) for v in np.percentile(values, q)]  # noqa: E731
    return {
        "window_gap_m_p5_25_50_75_95": percentile(window_gaps, [5, 25, 50, 75, 95]),
        "voluntary_side_switches": len(side_gaps), "voluntary_side_switches_in_window": int(inside),
        "voluntary_side_switch_gap_m_p25_50_75": percentile(side_gaps, [25, 50, 75]),
        "best_vs_other_target_cost_gap_median": round(float(np.median(j_gaps)), 3),
        "best_vs_other_target_reward_gap_median": round(float(np.median(reward_gaps)), 3),
        "share_other_target_has_larger_reward": round(float(np.mean(np.array(reward_gaps) > 0.0)), 3),
    }


def summarize() -> None:
    summary: dict = {"main_scene": {}, "paired_20": {}, "paired_vs_w0": {}, "reward_window": {}}
    rows = []
    for scope, folder in (("main_scene", HERE / "runs_main"), ("paired_20", HERE / "runs")):
        runs = _load(folder)
        metrics = {key: {e: episode_metrics(item) for e, item in items.items()} for key, items in runs.items()}
        for (strategy, weight), items in sorted(metrics.items()):
            summary[scope][f"{strategy}_w{weight:g}"] = (
                items["main"] if scope == "main_scene" else _aggregate(list(items.values())))
            for episode, m in sorted(items.items()):
                rows.append({"scope": scope, "strategy": strategy, "alongside_weight": weight,
                             "episode": episode, **m})
            zero = metrics.get((strategy, 0.0))
            if scope == "paired_20" and weight != 0.0 and zero:
                paired = _paired(zero, items)
                # 車距序列逐步相同＝閉迴路完全沒有被獎勵改變。
                paired["identical_closed_loop"] = int(sum(
                    runs[(strategy, weight)][e]["relative_gap"] == runs[(strategy, 0.0)][e]["relative_gap"]
                    for e in items if e in zero))
                summary["paired_vs_w0"][f"{strategy}_w{weight:g}"] = paired
                summary["reward_window"][f"{strategy}_w{weight:g}"] = reward_window(runs[(strategy, weight)])
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if rows:
        with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    plot(summary["paired_20"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def plot(paired: dict) -> None:
    """20 組合計：首次領先前的換邊（中心線兩側）依上一步目標的可行性分類。"""
    import matplotlib.pyplot as plt

    names = [key for key in ("paper_w0", "paper_w4", "relative_w0", "relative_w4") if key in paired]
    if not names:
        return
    surface, ink, muted, grid = "#ffffff", "#191919", "#666666", "#e6e6e6"
    # 參考色票前三個分類槽位（藍、橘、水綠），依固定順序指派。
    classes = (("same_speed_rejected", "old side rejected at the chosen speed (other speeds feasible)", "#257de0"),
               ("same_speed_feasible", "old side still feasible at the chosen speed", "#f47230"),
               ("all_rejected", "old side fully rejected", "#00b894"))
    labels = {"paper_w0": "paper  w=0", "paper_w4": "paper  w=4",
              "relative_w0": "relative  w=0", "relative_w4": "relative  w=4"}
    figure, axis = plt.subplots(figsize=(8.0, 3.4), layout="constrained", facecolor=surface)
    axis.set_facecolor(surface)
    rows = list(range(len(names)))[::-1]
    for row, name in zip(rows, names):
        left = 0.0
        for key, label, color in classes:
            value = paired[name][f"side_switches_before_lead_{key}"]
            if value:
                axis.barh(row, value, left=left, height=0.55, color=color, edgecolor=surface, linewidth=2,
                          label=label if row == rows[0] else None)
            left += value
        axis.text(left + 2, row, f"{int(left)}", va="center", ha="left", fontsize=9, color=ink)
    axis.set_yticks(rows, [labels[name] for name in names], color=ink, fontsize=9)
    axis.set_xlabel("side switches before first lead, 20 episodes total", color=muted, fontsize=9)
    axis.set_title("Why the attacker switched sides (alongside reward w=0 vs 4)", color=ink, fontsize=11,
                   loc="left")
    axis.grid(True, axis="x", color=grid, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=muted, labelsize=8)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.legend(loc="outside lower center", ncol=1, frameon=False, fontsize=8, labelcolor=ink)
    figure.savefig(HERE / "switch_classes.png", dpi=150, facecolor=surface)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "main", "summarize"))
    parser.add_argument("strategy", nargs="?", choices=STRATEGIES)
    parser.add_argument("--weight", type=float, default=0.0)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.command == "run":
        run(args.strategy, args.weight, args.shard)
    elif args.command == "main":
        run_main_scene(args.strategy, args.weight)
    else:
        summarize()
