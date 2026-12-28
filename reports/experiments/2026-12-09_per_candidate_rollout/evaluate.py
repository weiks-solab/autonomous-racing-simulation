"""paper_rollout_overtake 的前車推演：共用（上一步計畫）vs 逐條候選（各候選自己的 1 s 軌跡），閉迴路比較。

逐條版：每次決策把 28 條候選與上一步計畫一起批次推演前車（只用 GP 平均，同 main 的 mean_only），
每條候選用自己那份前車預測做避撞責任、終點間距、安全與並排項；其餘設定與選擇規則都不變。
沿用 2026-12-08_decision_period/evaluate.py 的 run_one、指標與成對比較；批次推演沿用
2026-12-07_counterfactual_conditioning/counterfactual.py 的 batched_rollout。GP 模型以 patch 指定 RBF paper_gp_v1。

    python evaluate.py run --rollout <own|shared> --weight <0|4> --period <0.05|0.2> [--shard i/n]
    python evaluate.py main --rollout <own|shared> --weight <0|4> --period <0.05|0.2>
    python evaluate.py check        own=False（全部候選用第 0 列）重跑 main 場景 0.2，須與 12/08 paper_p0.2 逐項相同
    python evaluate.py summarize    輸出 summary.json、per_episode.csv、per_candidate.png
"""

import argparse
import csv
import importlib.util
import json
from math import comb
from pathlib import Path
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
BASE = EXPERIMENTS / "2026-12-08_decision_period"
REWARD = EXPERIMENTS / "2026-12-08_alongside_reward"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dp = _load_module("decision_period_evaluate", BASE / "evaluate.py")  # 連帶載入 alongside_reward、current_setup 與 main
cf = _load_module("counterfactual_conditioning", EXPERIMENTS / "2026-12-07_counterfactual_conditioning" / "counterfactual.py")

import numpy as np  # noqa: E402

import main  # noqa: E402
import strategy.assignment as assignment  # noqa: E402
from strategy.bicycle_prediction import predict_bicycle_trajectory  # noqa: E402
from strategy.collision_check import PredictedVehicle  # noqa: E402
from strategy.common import lateral_targets  # noqa: E402
from strategy.offset_path import start_or_continue_maneuver  # noqa: E402
from strategy.paper_rollout_overtaking import PaperRollout, PaperRolloutOvertakingStrategy  # noqa: E402

RBF = "models/compact/paper_gp_v1.npz"
PERIODS = dp.PERIODS
CHECK_EVERY = 10   # 每 10 次 GP 決策，用原本的 _rollout 核對批次推演的第 0 列
LEADS = (0.5, 1.0)


def run_name(rollout: str, weight: float) -> str:
    return ("paper_own" if rollout == "own" else "paper") + ("" if weight == 0.0 else f"_w{weight:g}")


class PerCandidatePaper(PaperRolloutOvertakingStrategy):
    """前車推演改為每條候選各自一份；GP 未啟用時（退回定速等 d）與父類別完全相同。"""

    own = True           # False：所有候選都用第 0 列（上一步計畫），閉迴路應與原本的共用推演相同
    records: list = []   # 每場執行前由 run_one 換成新串列

    def _select_target(self, vehicle, others, track):
        self._own, self._keys, self._diag = {}, {}, None
        return super()._select_target(vehicle, others, track)

    def _rollout(self, vehicle, front, track, now, plan):
        """父類別 _predict_other 在 GP 可用時呼叫；回傳第 0 列（上一步計畫），各候選的推演存在 self._own。"""
        started = time.perf_counter()
        gap = self.target_state.gap
        speed_limits = (None, *self._speed_limits(front, gap))
        keys, plans = [], [(plan.prediction, now - plan.time_seconds)]
        for target_d in lateral_targets(self.config.candidate_offsets, track, vehicle.geometry,
                                        self.config.safety_margin, self.config.lateral_target_count):
            maneuver = start_or_continue_maneuver(self.decision.maneuver, vehicle.track_position, target_d,
                                                  self.config.transition_length, track)
            for speed_limit in speed_limits:
                keys.append((target_d, speed_limit))
                plans.append((predict_bicycle_trajectory(vehicle, track, maneuver, self.prediction_config,
                                                         self.config.prediction_horizon, speed_limit=speed_limit),
                               0.0))
        batch, reason = cf.batched_rollout(self, vehicle, front, track, now, plans)
        if batch is None:
            return None, reason
        progress, offsets, exits = batch
        nodes = tuple(float(k * self.model.horizon_seconds) for k in range(progress.shape[1]))

        def row(index: int) -> PaperRollout:
            return PaperRollout(nodes, progress[index:index + 1], offsets[index:index + 1], (int(exits[index]),),
                                ("out_of_range" if exits[index] >= 0 else "",))

        for index, key in enumerate(keys, start=1):
            single = row(index)
            self._own[key] = (self._mean_prediction(front, track, single), single, plans[index][0])
        self.gp_decisions = getattr(self, "gp_decisions", 0) + 1
        check = None
        if self.gp_decisions % CHECK_EVERY == 1:
            reference, _ = PaperRolloutOvertakingStrategy._rollout(self, vehicle, front, track, now, plan)
            check = max(float(np.max(np.abs(reference.mean_d - offsets[0]))),
                        float(np.max(np.abs(reference.mean_progress - progress[0]))))
        self._diag = {"t": round(now, 3), "rollout_ms": round(1000.0 * (time.perf_counter() - started), 1),
                      "candidates": len(keys), "exited": int(np.sum(exits[1:] >= 0)), "check": check,
                      "shared_d": [round(float(np.interp(lead, nodes, offsets[0])), 4) for lead in LEADS]}
        return row(0), ""

    def _evaluate_candidate(self, vehicle, track, target_d, gap, obstacles, others=(), speed_limit=None):
        if not self.own or not self._own:
            return super()._evaluate_candidate(vehicle, track, target_d, gap, obstacles, others,
                                               speed_limit=speed_limit)
        key = (target_d, speed_limit)
        if key not in self._own:
            raise KeyError(f"per-candidate rollout missing candidate {key}")
        prediction, _, ego = self._own[key]
        target_id = self.target_state.vehicle_id
        saved = (self.last_other_predictions[target_id], self.last_target_prediction)
        self.last_other_predictions[target_id] = self.last_target_prediction = prediction
        obstacles = tuple(PredictedVehicle(o.vehicle_id, o.geometry, prediction) if o.vehicle_id == target_id else o
                          for o in obstacles)
        try:
            candidate = super()._evaluate_candidate(vehicle, track, target_d, gap, obstacles, others,
                                                    speed_limit=speed_limit)
        finally:
            self.last_other_predictions[target_id], self.last_target_prediction = saved
        if candidate.prediction.progress[-1] != ego.progress[-1] or candidate.prediction.offsets != ego.offsets:
            raise RuntimeError(f"candidate {key}: own trajectory differs from the one used for the rollout")
        self._keys[id(candidate)] = key
        return candidate

    def _snapshot(self, vehicle, time_seconds, best):
        if self._own and best is not None and self.own:
            prediction, rollout, _ = self._own[self._keys[id(best)]]
            self.last_other_predictions[self.target_state.vehicle_id] = prediction
            self.last_target_prediction, self.last_rollout = prediction, rollout
        if self._diag is not None and best is not None:
            chosen = self.last_rollout
            self._diag["chosen_d"] = [round(float(np.interp(lead, chosen.node_times, chosen.mean_d)), 4)
                                      for lead in LEADS]
            self.records.append(self._diag)
        return super()._snapshot(vehicle, time_seconds, best)


class SharedViaBatch(PerCandidatePaper):
    own = False


def run_one(scenario: dict, period: float, rollout: str, weight: float, strategy_class=None) -> dict:
    records: list = []
    original = dp.ev.weight_patches
    patches = [patch.multiple(main, PAPER_GP_MODEL_PATH=RBF),
               patch.object(dp.ev, "weight_patches", lambda s, sc, _w: original(s, sc, weight))]
    strategy_class = strategy_class or (PerCandidatePaper if rollout == "own" else None)
    if strategy_class is not None:
        strategy_class.records = records
        patches.append(patch.object(assignment, "PaperRolloutOvertakingStrategy", strategy_class))
    for item in patches:
        item.start()
    try:
        result = dp.run_one("paper", scenario, period)
    finally:
        for item in reversed(patches):
            item.stop()
    result["strategy"] = run_name(rollout, weight)
    result["rollout"] = rollout
    result["per_candidate"] = records
    return result


def main_scenario() -> dict:
    specs = {spec.vehicle_id: spec for spec in main.VEHICLE_SPECS}
    rear, front = specs[dp.base.ATTACKER], specs[dp.base.DEFENDER]
    return {"episode": "main", "origin": rear.start_s, "initial_gap": front.start_s - rear.start_s,
            "front_speed": front.target_speed, "attacker_speed": rear.target_speed}


def run(rollout: str, weight: float, period: float, shard: str) -> None:
    index, count = (int(part) for part in shard.split("/"))
    track_len = dp.base.track_length(main.create_demo_track())
    chosen = [item for number, item in enumerate(dp.base.scenarios(track_len)) if number % count == index]
    name, results = run_name(rollout, weight), []
    for scenario in chosen:
        results.append(run_one(scenario, period, rollout, weight))
        print(f"{name} p={period:g} {scenario['episode']} done in {results[-1]['wall_seconds']:.0f} s", flush=True)
    dp._write(HERE / "runs" / f"{name}_p{period:g}_{index}of{count}.json", name, period, results)


def run_main_scene(rollout: str, weight: float, period: float) -> None:
    name = run_name(rollout, weight)
    result = run_one(main_scenario(), period, rollout, weight)
    dp._write(HERE / "runs_main" / f"{name}_p{period:g}.json", name, period, [result])
    print(f"main {name} p={period:g}: {json.dumps(dp.episode_metrics(result))}", flush=True)


def _checks(records: list) -> list[float]:
    return [r["check"] for r in records if r["check"] is not None]


def check() -> None:
    """全部候選用第 0 列：main 場景 0.2 須與 12/08 paper_p0.2 逐項相同；第 0 列須與原本的 _rollout 相同。"""
    new = run_one(main_scenario(), 0.2, "own", 0.0, strategy_class=SharedViaBatch)
    old = json.loads((BASE / "runs_main" / "paper_p0.2.json").read_text(encoding="utf-8"))["results"][0]
    checks = _checks(new["per_candidate"])
    report = {key: new[key] == old[key] for key in ("relative_gap", "collision_steps", "body_contact_steps")}
    report.update({"decisions_identical": [d["target_d"] for d in new["decisions"]]
                   == [d["target_d"] for d in old["decisions"]],
                   "paper_model": new["settings"]["paper_model"],
                   "alongside_weight": new["settings"]["attacker"]["alongside_weight"],
                   "decision_period": new["settings"]["attacker"]["decision_period"],
                   "gp_decisions": len(new["per_candidate"]), "rollout_checks": len(checks),
                   "rollout_check_max_m": max(checks) if checks else None, "wall_seconds": round(new["wall_seconds"], 1)})
    (HERE / "closed_loop_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def _sign_p(lower: int, higher: int) -> float | None:
    n, k = lower + higher, min(lower, higher)
    return None if n == 0 else round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n), 4)


def _paired(first: dict[str, dict], second: dict[str, dict]) -> dict:
    """second 相對 first：逐組較少／相同／較多與符號檢定 p（首次領先未達視為最晚）。"""
    result = dp._paired(first, second)
    episodes = sorted(set(first) & set(second))
    diff = [int(_success(second[e])) - int(_success(first[e])) for e in episodes]
    result["success"] = {"lower": sum(d < 0 for d in diff), "same": sum(d == 0 for d in diff),
                         "higher": sum(d > 0 for d in diff)}
    for value in result.values():
        value["sign_test_p"] = _sign_p(value["lower"], value["higher"])
    return result


def _success(metrics: dict) -> bool:
    return metrics["first_lead_s"] is not None and metrics["body_contact_steps"] == 0


def _extra(items: dict[str, dict], ms: dict[str, dict], period: float) -> dict:
    """主表與本實驗的補充指標（週期 0.05 實際每 0.06 s 決策一次）。"""
    success = [m for m in ms.values() if _success(m)]
    before = [d for e, item in items.items() for d in item["decisions"]
              if ms[e]["first_lead_s"] is None or d["t"] < ms[e]["first_lead_s"]]
    records = [r for item in items.values() for r in item.get("per_candidate", [])]
    result = {
        "success": len(success), "success_rate": round(len(success) / len(ms), 3),
        "success_first_lead_median_s": None if not success else round(float(np.median(
            [m["first_lead_s"] for m in success])), 3),
        "feasible_count_median_before_lead": float(np.median([d["feasible_count"] for d in before])),
        **{key: int(sum(m.get(key, 0) for m in ms.values())) for key in (
            "reward_active_decisions", "reward_spread_decisions", "reward_changed_choice",
            "reward_agrees_with_choice_without_reward")},
    }
    interval = {0.05: 0.06, 0.2: 0.2}[period]
    result["_interval"] = interval
    if records:
        result.update(_same_decision_errors(items))
        ends = np.array([abs(r["chosen_d"][1] - r["shared_d"][1]) for r in records])
        checks = _checks(records)
        result.update({
            "gp_decisions_recorded": len(records),
            "own_vs_shared_end_d_median_m": round(float(np.median(ends)), 4),
            "own_vs_shared_end_d_p90_m": round(float(np.percentile(ends, 90)), 4),
            "own_vs_shared_end_d_over_0.1m": round(float(np.mean(ends > 0.1)), 3),
            "rollout_ms_median": round(float(np.median([r["rollout_ms"] for r in records])), 1),
            "candidates_exited_share": round(sum(r["exited"] for r in records)
                                             / max(sum(r["candidates"] for r in records), 1), 4),
            "rollout_checks": len(checks), "rollout_check_max_m": max(checks) if checks else None,
        })
    return result


def _same_decision_errors(items: dict[str, dict]) -> dict:
    """同一批 GP 決策（攻方仍在後方）上，共用推演（第 0 列）與選中候選自己的推演，對實際前車 d 的誤差。
    另分成兩者 1 s 預測相同（選中的就是延續上一步計畫）與不同的決策。"""
    errors = {lead: {"shared": [], "chosen": []} for lead in LEADS}
    split = {"same": {"shared": [], "chosen": []}, "differ": {"shared": [], "chosen": []}}
    for item in items.values():
        dt, gaps, front = item["time_step"], item["relative_gap"], item["front_d"]
        for record in item.get("per_candidate", []):
            step = int(round(record["t"] / dt))
            if gaps[step] <= 0.0:
                continue
            for index, lead in enumerate(LEADS):
                later = step + int(round(lead / dt))
                if later >= len(front):
                    continue
                shared = abs(record["shared_d"][index] - front[later])
                chosen = abs(record["chosen_d"][index] - front[later])
                errors[lead]["shared"].append(shared)
                errors[lead]["chosen"].append(chosen)
                if lead == 1.0:
                    group = "same" if abs(record["shared_d"][1] - record["chosen_d"][1]) < 1e-6 else "differ"
                    split[group]["shared"].append(shared)
                    split[group]["chosen"].append(chosen)
    result = {}
    for lead in LEADS:
        for name in ("shared", "chosen"):
            values = errors[lead][name]
            result[f"same_decisions_{name}_mae_{lead:g}s"] = None if not values else round(float(np.mean(values)), 4)
        result[f"same_decisions_n_{lead:g}s"] = len(errors[lead]["shared"])
    for group, values in split.items():
        result[f"decisions_{group}_prediction_1s_n"] = len(values["shared"])
        for name in ("shared", "chosen"):
            result[f"decisions_{group}_prediction_{name}_mae_1s"] = (
                None if not values[name] else round(float(np.mean(values[name])), 4))
    return result


def rerun_check() -> dict:
    """共用 w4 重跑 vs 12/08 並排獎勵實驗的 paper_w4：車距與碰撞框步數須逐項相同。"""
    report = {}
    for scope, mine, theirs in (("paired_20", HERE / "runs", REWARD / "runs"),
                                ("main_scene", HERE / "runs_main", REWARD / "runs_main")):
        new, old = dp._load(mine).get(("paper_w4", 0.05), {}), dp.ev._load(theirs).get(("paper", 4.0), {})
        same = [new[e]["relative_gap"] == old[e]["relative_gap"] and new[e]["collision_steps"] == old[e]["collision_steps"]
                for e in new if e in old]
        report[scope] = {"compared": len(same), "identical": int(sum(same))}
    return report


def summarize() -> None:
    sources = {}
    for scope, folder in (("paired_20", "runs"), ("main_scene", "runs_main")):
        loaded = {key: value for key, value in dp._load(BASE / folder).items() if key[0] in ("paper", "relative")}
        loaded.update(dp._load(HERE / folder))
        sources[scope] = loaded
    summary: dict = {"paired_20": {}, "main_scene": {}, "paired": {}, "rerun_check_paper_w4": rerun_check()}
    rows, metrics = [], {}
    for scope, source in sources.items():
        for (strategy, period), items in sorted(source.items()):
            ms = {e: dp.episode_metrics(item) for e, item in items.items()}
            aggregate = dp._aggregate(list(ms.values()))
            extra = _extra(items, ms, period)
            interval = extra.pop("_interval")
            aggregate.update(extra)
            aggregate["side_switches_per_s_before_lead"] = round(
                aggregate["side_switches_before_lead_total"] / max(aggregate["decisions_before_lead"] * interval, 1e-9), 3)
            summary[scope][f"{strategy}_p{period:g}"] = aggregate
            rows += [{"scope": scope, "strategy": strategy, "period": period, "episode": e, "success": _success(m), **m}
                     for e, m in sorted(ms.items())]
            if scope == "paired_20":
                metrics[(strategy, period)] = ms
    comparisons = [(f"own_vs_shared_p{p:g}", ("paper", p), ("paper_own", p)) for p in PERIODS]
    comparisons += [(f"own_vs_relative_p{p:g}", ("relative", p), ("paper_own", p)) for p in PERIODS]
    comparisons += [("own_0.2_vs_0.05", ("paper_own", 0.05), ("paper_own", 0.2)),
                    ("own_w4_vs_own_w0_p0.05", ("paper_own", 0.05), ("paper_own_w4", 0.05)),
                    ("shared_w4_vs_shared_w0_p0.05", ("paper", 0.05), ("paper_w4", 0.05)),
                    ("own_w4_vs_shared_w4_p0.05", ("paper_w4", 0.05), ("paper_own_w4", 0.05))]
    for name, first, second in comparisons:
        if first in metrics and second in metrics:
            summary["paired"][name] = _paired(metrics[first], metrics[second])
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    plot(summary["paired_20"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def plot(paired: dict) -> None:
    """20 組合計：車身接觸步數、首次領先前換邊次數，橫軸決策週期。
    三條線為定速預測、GP 共用推演、GP 逐條推演；0.05 s 另以空心點標出並排獎勵 w=4。"""
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#ffffff", "#191919", "#666666", "#e6e6e6"
    # 參考色票前三個分類槽位，依固定順序指派（與 12/08、12/09 的圖相同的對應）。
    series = (("paper", "GP, shared rollout", "#257de0", "o"),
              ("relative", "constant-velocity prediction", "#f47230", "s"),
              ("paper_own", "GP, per-candidate rollout", "#00b894", "^"))
    rewards = (("paper_w4", "#257de0", "o"), ("paper_own_w4", "#00b894", "^"))
    panels = (("body_contact_steps_total", "body contact steps (0.02 s each)"),
              ("side_switches_before_lead_total", "side switches before first lead"))
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), layout="constrained", facecolor=surface)
    for axis, (key, title) in zip(axes, panels):
        axis.set_facecolor(surface)
        for name, label, color, marker in series:
            points = [(period, paired[f"{name}_p{period:g}"][key]) for period in PERIODS
                      if f"{name}_p{period:g}" in paired]
            if not points:
                continue
            x, y = zip(*points)
            axis.plot(x, y, color=color, linewidth=2, marker=marker, markersize=8,
                      markeredgecolor=surface, markeredgewidth=2, label=label)
            for px, py in points:
                axis.annotate(f"{py}", (px, py), textcoords="offset points", xytext=(8, 0), va="center",
                              fontsize=8, color=ink)
        for name, color, marker in rewards:
            if f"{name}_p0.05" in paired:
                value = paired[f"{name}_p0.05"][key]
                axis.plot([0.05], [value], linestyle="none", marker=marker, markersize=8, markerfacecolor=surface,
                          markeredgecolor=color, markeredgewidth=2,
                          label=f"{'per-candidate' if 'own' in name else 'shared'} + alongside w=4")
                axis.annotate(f"{value}", (0.05, value), textcoords="offset points", xytext=(-8, 0), ha="right",
                              va="center", fontsize=8, color=ink)
        axis.set_title(title, color=ink, fontsize=10, loc="left")
        axis.set_xticks(PERIODS, [f"{p:g} s" for p in PERIODS])
        axis.set_xlim(-0.02, 0.25)
        axis.set_ylim(bottom=0)
        axis.set_xlabel("attacker decision period", color=muted, fontsize=9)
        axis.grid(True, color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, labelsize=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8, labelcolor=ink)
    figure.suptitle("20 episodes total, defender period fixed at 0.05 s; hollow markers: alongside reward w=4 (0.05 s only)",
                    color=muted, fontsize=9, x=0.01, ha="left")
    figure.savefig(HERE / "per_candidate.png", dpi=150, facecolor=surface)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "main", "check", "summarize"))
    parser.add_argument("--rollout", choices=("own", "shared"), default="own")
    parser.add_argument("--weight", type=float, choices=(0.0, 4.0), default=0.0)
    parser.add_argument("--period", type=float, choices=PERIODS)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.command == "run":
        run(args.rollout, args.weight, args.period, args.shard)
    elif args.command == "main":
        run_main_scene(args.rollout, args.weight, args.period)
    elif args.command == "check":
        check()
    else:
        summarize()
