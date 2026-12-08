"""攻方決策週期 0.05 與 0.2 s：relative_overtake 與 paper_rollout_overtake 的閉迴路比較（只改攻方週期）。

沿用 2026-12-08_alongside_reward/evaluate.py（及其載入的 12/02 current_setup）的初始條件、patch、車距與指標；
另記錄車身實際接觸（車身 0.55×0.30 m，同一中心、同樣 SAT，不是 0.6×0.4 碰撞框）與前車 d 的閉迴路預測誤差。
    python evaluate.py run <paper|relative> --period <0.05|0.2> [--shard i/n]   20 組，寫入 runs/
    python evaluate.py main <paper|relative> --period <0.05|0.2>                main 預設場景，寫入 runs_main/
    python evaluate.py check        0.05 的車距與碰撞框步數須與 alongside_reward 的 w=0 逐項相同
    python evaluate.py summarize    輸出 summary.json、per_episode.csv、decision_period.png
"""

import argparse
from contextlib import redirect_stdout
import csv
from dataclasses import asdict, replace
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REWARD = HERE.parent / "2026-12-08_alongside_reward"
_spec = importlib.util.spec_from_file_location("alongside_evaluate", REWARD / "evaluate.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)  # 連帶載入 current_setup 的 base 與 main
base = ev.base

import numpy as np  # noqa: E402

import main  # noqa: E402
from core.track_geometry import world_to_track  # noqa: E402
from core.vehicle_geometry import rectangles_overlap  # noqa: E402

STRATEGIES = ("paper", "relative")
PERIODS = (0.05, 0.2)
LEADS = (0.5, 1.0)  # 前車 d 預測誤差的時間點，s


def period_patches(period: float) -> dict:
    paper = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
    return {"RELATIVE_OVERTAKING_CONFIG": replace(main.RELATIVE_OVERTAKING_CONFIG, decision_period=period),
            "PAPER_ROLLOUT_OVERTAKING_CONFIG": replace(paper, relative=replace(paper.relative, decision_period=period))}


def body_contact(first, second) -> bool:
    """車身矩形是否接觸：與模擬相同的 SAT，但不用碰撞框尺寸。"""
    return rectangles_overlap(first.state, replace(first.geometry, collision=None),
                              second.state, replace(second.geometry, collision=None))


def contact_frame(attacker, defender) -> tuple[float, float]:
    """攻方車身中心減守方車身中心，在守方車頭方向（Δt）與其左法向（Δn）的分量。"""
    def center(vehicle):
        yaw, offset = vehicle.state.yaw, vehicle.geometry.rear_axle_to_center
        return np.array((vehicle.state.x + offset * math.cos(yaw), vehicle.state.y + offset * math.sin(yaw)))
    gap, yaw = center(attacker) - center(defender), defender.state.yaw
    return (float(gap[0] * math.cos(yaw) + gap[1] * math.sin(yaw)),
            float(-gap[0] * math.sin(yaw) + gap[1] * math.cos(yaw)))


def run_one(strategy_name: str, scenario: dict, period: float) -> dict:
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
                rewards = [dict(c.cost_terms).get("alongside", 0.0) for c in feasible]
                prediction = attacker.last_target_prediction
                predicted = (None if prediction is None or not prediction.offsets else
                             [float(np.interp(lead, prediction.times, prediction.offsets)) for lead in LEADS])
                decisions.append({
                    "t": round(time_seconds, 3), "target_d": decision.target_d,
                    "speed_limit": decision.speed_limit, "mode": str(decision.mode),
                    "gp_used": any(text.startswith("paper_gp") for text in decision.details),
                    "feasible_targets": sorted({c.maneuver.target_d for c in feasible}),
                    "feasible_count": len(feasible),
                    "alongside": ev._detail_value(decision.details, "alongside"),
                    "rewarded_candidates": sum(1 for value in rewards if value < 0.0),
                    "candidates": [[c.maneuver.target_d, c.speed_limit,
                                    round(sum(value for _, value in c.cost_terms), 5), round(reward, 5)]
                                   for c, reward in zip(feasible, rewards)],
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
        touching = body_contact(attacker, defender)
        if touching and not (body_steps and body_steps[-1]):
            along, across = contact_frame(attacker, defender)
            onsets.append({"step": len(body_steps), "along_m": round(along, 4), "across_m": round(across, 4)})
        body_steps.append(touching)
        return pairs

    patches = period_patches(period)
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
    return {**scenario, "strategy": strategy_name, "period": period, "wall_seconds": wall,
            "time_step": main.MODEL_CONFIG.time_step, "relative_gap": [round(g, 5) for g in gaps],
            "front_d": front_d, "collision_steps": int(sum(box_steps)), "body_contact_steps": int(sum(body_steps)),
            "body_contact_onsets": onsets, "decisions": decisions,
            "settings": {"attacker": asdict(config), "defense_decision_period": main.DEFENSE_CONFIG.decision_period,
                         "paper_model": main.PAPER_GP_MODEL_PATH if strategy_name == "paper" else None,
                         "paper": (None if strategy_name != "paper" else {
                             key: value for key, value in asdict(patches["PAPER_ROLLOUT_OVERTAKING_CONFIG"]).items()
                             if key != "relative"})}}


def _write(path: Path, strategy: str, period: float, results: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({
        "strategy": strategy, "period": period, "episodes": base.EPISODES, "seed": base.SEED,
        "seconds": main.SIMULATION_SECONDS, "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "results": results}, default=str) + "\n", encoding="utf-8")


def run(strategy: str, period: float, shard: str) -> None:
    index, count = (int(part) for part in shard.split("/"))
    track_len = base.track_length(main.create_demo_track())
    chosen = [item for number, item in enumerate(base.scenarios(track_len)) if number % count == index]
    results = []
    for scenario in chosen:
        results.append(run_one(strategy, scenario, period))
        print(f"{strategy} p={period:g} {scenario['episode']} done in {results[-1]['wall_seconds']:.0f} s", flush=True)
    _write(HERE / "runs" / f"{strategy}_p{period:g}_{index}of{count}.json", strategy, period, results)


def run_main_scene(strategy: str, period: float) -> None:
    specs = {spec.vehicle_id: spec for spec in main.VEHICLE_SPECS}
    rear, front = specs[base.ATTACKER], specs[base.DEFENDER]
    scenario = {"episode": "main", "origin": rear.start_s, "initial_gap": front.start_s - rear.start_s,
                "front_speed": front.target_speed, "attacker_speed": rear.target_speed}
    result = run_one(strategy, scenario, period)
    _write(HERE / "runs_main" / f"{strategy}_p{period:g}.json", strategy, period, [result])
    print(f"main {strategy} p={period:g}: {json.dumps(episode_metrics(result))}", flush=True)


def episode_metrics(item: dict) -> dict:
    metrics = ev.episode_metrics(item)
    dt, gaps, front = item["time_step"], item["relative_gap"], item["front_d"]
    errors = {lead: {"all": [], "gp": []} for lead in LEADS}
    for decision in item["decisions"]:
        step = int(round(decision["t"] / dt))
        if decision["predicted_front_d"] is None or gaps[step] <= 0.0:
            continue  # 只計攻方仍在後方的決策
        for lead, value in zip(LEADS, decision["predicted_front_d"]):
            later = step + int(round(lead / dt))
            if later < len(front):
                error = abs(value - front[later])
                errors[lead]["all"].append(error)
                if decision["gp_used"]:
                    errors[lead]["gp"].append(error)
    onsets = item["body_contact_onsets"]
    width = 0.30  # 車身寬；|Δn| 小於它代表兩車在橫向上重疊，接觸來自前後方向
    metrics.update({
        "body_contact_steps": item["body_contact_steps"],
        "body_contact_events": len(onsets),
        "contact_events_longitudinal": sum(abs(o["across_m"]) < width for o in onsets),
        "contact_events_side": sum(abs(o["across_m"]) >= width for o in onsets),
        "contact_events_attacker_ahead": sum(o["along_m"] > 0.0 for o in onsets),
        "seconds_per_decision": round(item["wall_seconds"] / max(len(item["decisions"]), 1), 4),
    })
    for lead in LEADS:
        for subset in ("all", "gp"):
            values = errors[lead][subset]
            metrics[f"front_d_err_sum_{subset}_{lead:g}s"] = float(np.sum(values))
            metrics[f"front_d_err_n_{subset}_{lead:g}s"] = len(values)
    return metrics


def _load(folder: Path) -> dict[tuple[str, float], dict[str, dict]]:
    runs: dict[tuple[str, float], dict[str, dict]] = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data["results"]:
            runs.setdefault((data["strategy"], float(data["period"])), {})[item["episode"]] = item
    return runs


def check() -> None:
    """0.05 與 alongside_reward 的 w=0（同為 main 設定、週期 0.05）比對：車距與碰撞框步數須逐項相同。"""
    report = {}
    for scope, mine, theirs in (("paired_20", HERE / "runs", REWARD / "runs"),
                                ("main_scene", HERE / "runs_main", REWARD / "runs_main")):
        new, old = _load(mine), ev._load(theirs)
        for strategy in STRATEGIES:
            items, reference = new.get((strategy, 0.05), {}), old.get((strategy, 0.0), {})
            same = [items[e]["relative_gap"] == reference[e]["relative_gap"]
                    and items[e]["collision_steps"] == reference[e]["collision_steps"]
                    for e in items if e in reference]
            report[f"{scope}_{strategy}"] = {"compared": len(same), "identical": int(sum(same))}
    (HERE / "closed_loop_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def _aggregate(ms: list[dict]) -> dict:
    leads = [m["first_lead_s"] for m in ms if m["first_lead_s"] is not None]
    total = lambda key: int(sum(m[key] for m in ms))  # noqa: E731
    result = {
        "episodes": len(ms), "episodes_with_lead": len(leads),
        "first_lead_s_median": None if not leads else round(float(np.median(leads)), 3),
        "body_contact_steps_total": total("body_contact_steps"),
        "episodes_with_body_contact": sum(m["body_contact_steps"] > 0 for m in ms),
        **{key: total(key) for key in (
            "body_contact_events", "contact_events_longitudinal", "contact_events_side",
            "contact_events_attacker_ahead", "collision_steps", "no_feasible", "target_switches",
            "side_switches_before_lead_all_rejected", "side_switches_before_lead_same_speed_rejected",
            "side_switches_before_lead_same_speed_feasible", "target_switches_before_lead_voluntary",
            "decisions", "decisions_before_lead", "gp_used")},
        "episodes_with_box_overlap": sum(m["collision_steps"] > 0 for m in ms),
        "seconds_per_decision_mean": round(float(np.mean([m["seconds_per_decision"] for m in ms])), 4),
        "wall_seconds_mean": round(float(np.mean([m["wall_seconds"] for m in ms])), 1),
    }
    result["side_switches_before_lead_total"] = sum(result[f"side_switches_before_lead_{name}"] for name in
                                                    ("all_rejected", "same_speed_rejected", "same_speed_feasible"))
    for lead in LEADS:
        for subset in ("all", "gp"):
            n = total(f"front_d_err_n_{subset}_{lead:g}s")
            result[f"front_d_mae_{subset}_{lead:g}s"] = (
                None if n == 0 else round(sum(m[f"front_d_err_sum_{subset}_{lead:g}s"] for m in ms) / n, 4))
            result[f"front_d_mae_n_{subset}_{lead:g}s"] = n
    return result


def _paired(first: dict[str, dict], second: dict[str, dict]) -> dict:
    """second 相對 first 逐場：較少／相同／較多（首次領先：較早／相同／較晚，未領先視為最晚）。"""
    episodes = sorted(set(first) & set(second))
    result = {}
    for key in ("body_contact_steps", "collision_steps", "first_lead_s", "side_switches_before_lead_same_speed_rejected",
                "target_switches"):
        value = lambda m: np.inf if m[key] is None else m[key]  # noqa: E731
        diff = [value(second[e]) - value(first[e]) for e in episodes]
        result[key] = {"lower": int(sum(d < 0 for d in diff)), "same": int(sum(d == 0 for d in diff)),
                       "higher": int(sum(d > 0 for d in diff))}
    return result


def summarize() -> None:
    summary: dict = {"paired_20": {}, "main_scene": {}, "period_0.2_vs_0.05": {}, "paper_vs_relative": {}}
    rows = []
    for scope, folder in (("paired_20", HERE / "runs"), ("main_scene", HERE / "runs_main")):
        metrics = {key: {e: episode_metrics(item) for e, item in items.items()}
                   for key, items in _load(folder).items()}
        for (strategy, period), items in sorted(metrics.items()):
            summary[scope][f"{strategy}_p{period:g}"] = _aggregate(list(items.values()))
            rows += [{"scope": scope, "strategy": strategy, "period": period, "episode": e, **m}
                     for e, m in sorted(items.items())]
        if scope == "paired_20":
            for strategy in STRATEGIES:
                if (strategy, 0.05) in metrics and (strategy, 0.2) in metrics:
                    summary["period_0.2_vs_0.05"][strategy] = _paired(metrics[(strategy, 0.05)], metrics[(strategy, 0.2)])
            for period in PERIODS:
                if ("relative", period) in metrics and ("paper", period) in metrics:
                    summary["paper_vs_relative"][f"p{period:g}"] = _paired(
                        metrics[("relative", period)], metrics[("paper", period)])
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if rows:
        with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    plot(summary["paired_20"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def plot(paired: dict) -> None:
    """20 組合計：車身接觸步數、首次領先前換邊次數，橫軸決策週期；兩條線為 paper、relative。"""
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#ffffff", "#191919", "#666666", "#e6e6e6"
    series = (("paper", "paper_rollout_overtake (GP)", "#257de0", "o"),
              ("relative", "relative_overtake (no GP)", "#f47230", "s"))
    panels = (("body_contact_steps_total", "body contact steps (0.02 s each)"),
              ("side_switches_before_lead_total", "side switches before first lead"))
    figure, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), layout="constrained", facecolor=surface)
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
        axis.set_title(title, color=ink, fontsize=10, loc="left")
        axis.set_xticks(PERIODS, [f"{p:g} s" for p in PERIODS])
        axis.set_xlim(0.0, 0.25)
        axis.set_ylim(bottom=0)
        axis.set_xlabel("attacker decision period", color=muted, fontsize=9)
        axis.grid(True, color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, labelsize=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=8, labelcolor=ink)
    figure.suptitle("20 episodes total, defender period fixed at 0.05 s", color=muted, fontsize=9, x=0.01,
                    ha="left")
    figure.savefig(HERE / "decision_period.png", dpi=150, facecolor=surface)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "main", "check", "summarize"))
    parser.add_argument("strategy", nargs="?", choices=STRATEGIES)
    parser.add_argument("--period", type=float, choices=PERIODS)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.command == "run":
        run(args.strategy, args.period, args.shard)
    elif args.command == "main":
        run_main_scene(args.strategy, args.period)
    elif args.command == "check":
        check()
    else:
        summarize()
