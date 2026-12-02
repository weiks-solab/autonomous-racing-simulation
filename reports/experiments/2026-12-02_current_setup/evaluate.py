"""main 目前設定下，paper_rollout_overtake 與不用 GP 的 relative_overtake 的成對閉迴路比較，另加拆因素變體。

由 2026-12-02_paper_vs_relative/evaluate.py 複製，初始條件（seed、範圍）完全相同；設定一律讀 main 目前的值。
    python evaluate.py run <策略> [--shard i/n]   20 組，結果寫入 runs/<策略>_<i>of<n>.json
    python evaluate.py main <策略>                main 預設場景（VEHICLE_SPECS）一場，寫入 runs_main/<策略>.json
    python evaluate.py summarize                  輸出 summary.json、per_episode.csv、paired.png、main_scene.json

paper：main 的 paper_rollout_overtake 與 PAPER_GP_MODEL_PATH。
relative：main 的 RELATIVE_OVERTAKING_CONFIG（換目標成本 0），即原本的 relative_overtake。
relative_switch：同上但換目標成本 0.3，與 paper 的候選與成本完全相同，只差前車預測。
paper_matern：paper 只把 GP 換成 Matérn 精簡檔。
paper_r06：paper 只把避撞半徑 r_col 改回 0.6（攻守雙方都改）。
"""

import argparse
import csv
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import io
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache/matplotlib"))

import numpy as np  # noqa: E402

import main  # noqa: E402
from core.track_geometry import signed_longitudinal_gap, track_length, world_to_track  # noqa: E402
from sim.simulated_vehicle import VehicleSpec  # noqa: E402
from strategy.assignment import StrategyAssignment  # noqa: E402

STRATEGIES = ("paper", "relative", "relative_switch", "paper_matern", "paper_r06")
PAPER_VARIANTS = ("paper", "paper_matern", "paper_r06")
MATERN_MODEL = "models/compact/paper_gp_matern_v1.npz"
OLD_RADIUS = 0.6
ATTACKER, DEFENDER = "vehicle-1", "vehicle-2"
EPISODES, SEED = 20, 20261202
LEAD_MARGIN = 0.6   # 攻方 s 超過前車此距離（碰撞框長）才算領先，m


def scenarios(track_len: float) -> list[dict]:
    """前車 3～6 m/s、攻方快 0.5～1.0 m/s、初始相距 2～5 m、起點隨機；都在論文格式 GP 的訓練範圍內。"""
    rng = np.random.default_rng(SEED)
    result = []
    for number in range(EPISODES):
        origin, gap = rng.uniform(0.0, track_len), rng.uniform(2.0, 5.0)
        front, advantage = rng.uniform(3.0, 6.0), rng.uniform(0.5, 1.0)
        result.append({"episode": f"pv-{number:03d}", "origin": float(origin), "initial_gap": float(gap),
                       "front_speed": float(front), "attacker_speed": float(front + advantage)})
    return result


def patches_for(strategy: str, scenario: dict) -> dict:
    assignments = dict(main.STRATEGY_ASSIGNMENTS)
    patches = {"VEHICLE_SPECS": (
        VehicleSpec(ATTACKER, scenario["origin"], scenario["attacker_speed"]),
        VehicleSpec(DEFENDER, scenario["origin"] + scenario["initial_gap"], scenario["front_speed"]))}
    if strategy in PAPER_VARIANTS:
        assignments[ATTACKER] = StrategyAssignment("paper_rollout_overtake")
        if strategy == "paper_matern":
            patches["PAPER_GP_MODEL_PATH"] = MATERN_MODEL
        if strategy == "paper_r06":
            radius = replace(main.RESPONSIBILITY_CONFIG, collision_radius=OLD_RADIUS)
            paper = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
            patches["PAPER_ROLLOUT_OVERTAKING_CONFIG"] = replace(
                paper, relative=replace(paper.relative, responsibility=radius))
            patches["DEFENSE_CONFIG"] = replace(main.DEFENSE_CONFIG, responsibility=radius)
    else:
        assignments[ATTACKER] = StrategyAssignment("relative_overtake")
        if strategy == "relative_switch":
            patches["RELATIVE_OVERTAKING_CONFIG"] = replace(
                main.RELATIVE_OVERTAKING_CONFIG,
                switch_weight=main.PAPER_ROLLOUT_OVERTAKING_CONFIG.relative.switch_weight)
    patches["STRATEGY_ASSIGNMENTS"] = assignments
    return patches


def run_one(strategy: str, scenario: dict) -> dict:
    decisions, collision_steps = [], []
    original = main.StrategyManager
    detect = main.find_vehicle_collisions

    class Recording(original):
        def update(self, observations, track, time_seconds):
            result = super().update(observations, track, time_seconds)
            decision = result[ATTACKER]
            snapshot = decision.candidate_snapshot
            if snapshot is not None and abs(snapshot.evaluated_at - time_seconds) < 1e-9:
                off = next((text[7:-1] for text in decision.details if text.startswith("gp=off(")), None)
                used = any(text.startswith("paper_gp") for text in decision.details)
                decisions.append({"t": round(time_seconds, 3), "target_d": decision.target_d,
                                  "speed_limit": decision.speed_limit, "mode": str(decision.mode),
                                  "gp_used": used, "gp_off": off})
            return result

    def counting(vehicles):
        pairs = detect(vehicles)
        collision_steps.append(bool(pairs))
        return pairs

    patches = patches_for(strategy, scenario)
    patches.update(StrategyManager=Recording, find_vehicle_collisions=counting)
    started = time.perf_counter()
    with patch.multiple(main, **patches), patch("main.SimulationVisualizer") as visualizer, \
            redirect_stdout(io.StringIO()):
        main.run_simulation()
    wall = time.perf_counter() - started
    track = visualizer.call_args.args[0]
    trajectories = visualizer.return_value.update_vehicles.call_args.kwargs["trajectories"]
    gaps = relative_gaps(trajectories[ATTACKER], trajectories[DEFENDER], track, scenario["initial_gap"])
    return {**scenario, "strategy": strategy, "wall_seconds": wall, "time_step": main.MODEL_CONFIG.time_step,
            "relative_gap": [round(g, 5) for g in gaps], "collision_steps": int(sum(collision_steps)),
            "decisions": decisions, "settings": settings_for(strategy, patches)}


def settings_for(strategy: str, patches: dict) -> dict:
    """實際使用的 GP 檔與攻守雙方的避撞半徑，從 patch 後的值讀取。"""
    get = lambda name: patches.get(name, getattr(main, name))  # noqa: E731
    attacker = (get("PAPER_ROLLOUT_OVERTAKING_CONFIG").relative if strategy in PAPER_VARIANTS
                else get("RELATIVE_OVERTAKING_CONFIG"))
    return {"paper_model": get("PAPER_GP_MODEL_PATH") if strategy in PAPER_VARIANTS else None,
            "attacker_r_col": attacker.responsibility.collision_radius,
            "defender_r_col": get("DEFENSE_CONFIG").responsibility.collision_radius,
            "switch_weight": attacker.switch_weight}


def run_main_scene(strategy: str) -> None:
    specs = {spec.vehicle_id: spec for spec in main.VEHICLE_SPECS}
    rear, front = specs[ATTACKER], specs[DEFENDER]
    scenario = {"episode": "main", "origin": rear.start_s, "initial_gap": front.start_s - rear.start_s,
                "front_speed": front.target_speed, "attacker_speed": rear.target_speed}
    result = run_one(strategy, scenario)
    out = HERE / "runs_main" / f"{strategy}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"strategy": strategy, "seconds": main.SIMULATION_SECONDS, "lead_margin": LEAD_MARGIN,
                               "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "results": [result]},
                              default=str) + "\n", encoding="utf-8")
    print(f"main {strategy}: {json.dumps(episode_metrics(result))}", flush=True)


def relative_gaps(attacker, defender, track, initial_gap: float) -> list[float]:
    """前車 s − 攻方 s，以每步進度累加，跨圈不跳變；負值表示攻方在前。"""
    length = track_length(track)
    rear = [world_to_track(state, track) for state in attacker]
    front = [world_to_track(state, track) for state in defender]
    gaps, value = [initial_gap], initial_gap
    for k in range(1, min(len(rear), len(front))):
        value += (signed_longitudinal_gap(front[k - 1], front[k], length)
                  - signed_longitudinal_gap(rear[k - 1], rear[k], length))
        gaps.append(value)
    return gaps


def run(strategy: str, shard: str) -> None:
    index, count = (int(part) for part in shard.split("/"))
    track_len = track_length(main.create_demo_track())
    chosen = [item for number, item in enumerate(scenarios(track_len)) if number % count == index]
    results = []
    for scenario in chosen:
        results.append(run_one(strategy, scenario))
        print(f"{strategy} {scenario['episode']} done in {results[-1]['wall_seconds']:.0f} s", flush=True)
    out = HERE / "runs" / f"{strategy}_{index}of{count}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "strategy": strategy, "episodes": EPISODES, "seed": SEED, "seconds": main.SIMULATION_SECONDS,
        "lead_margin": LEAD_MARGIN, "paper_model": main.PAPER_GP_MODEL_PATH,
        "paper_config": asdict(main.PAPER_ROLLOUT_OVERTAKING_CONFIG),
        "relative_config": asdict(main.RELATIVE_OVERTAKING_CONFIG),
        "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "results": results}, default=str) + "\n", encoding="utf-8")


def episode_metrics(item: dict) -> dict:
    dt = item["time_step"]
    gaps = np.array(item["relative_gap"])
    lead = np.flatnonzero(gaps < -LEAD_MARGIN)
    targets = [d["target_d"] for d in item["decisions"]]
    decisions = item["decisions"]
    return {"first_lead_s": None if len(lead) == 0 else round(float(lead[0] * dt), 3),
            "final_gap_m": round(float(gaps[-1]), 3), "ahead_at_end": bool(gaps[-1] < -LEAD_MARGIN),
            "collision_steps": item["collision_steps"],
            "target_switches": sum(1 for a, b in zip(targets, targets[1:]) if a != b),
            "decisions": len(decisions),
            "no_feasible": sum(1 for d in decisions if "no_feasible" in d["mode"]),
            "gp_used": sum(1 for d in decisions if d["gp_used"]),
            "wall_seconds": round(item["wall_seconds"], 1)}


def summarize() -> None:
    runs: dict[str, dict[str, dict]] = {name: {} for name in STRATEGIES}
    meta = {}
    for path in sorted((HERE / "runs").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        meta[data["strategy"]] = {"seconds": data["seconds"], "blas_threads": data["blas_threads"],
                                  "settings": data["results"][0]["settings"]}
        for item in data["results"]:
            runs[data["strategy"]][item["episode"]] = item
    episodes = sorted(set.intersection(*(set(v) for v in runs.values() if v)))
    rows, metrics = [], {name: {} for name in STRATEGIES}
    for name in STRATEGIES:
        for episode in episodes:
            if episode not in runs[name]:
                continue
            item = runs[name][episode]
            m = metrics[name][episode] = episode_metrics(item)
            off = {}
            for d in item["decisions"]:
                if d["gp_off"]:
                    off[d["gp_off"]] = off.get(d["gp_off"], 0) + 1
            rows.append({"strategy": name, "episode": episode, "front_speed": round(item["front_speed"], 3),
                         "attacker_speed": round(item["attacker_speed"], 3),
                         "initial_gap": round(item["initial_gap"], 3), **m, "gp_off": json.dumps(off)})
    summary = {"episodes": len(episodes), "meta": meta}
    for name in STRATEGIES:
        ms = [metrics[name][e] for e in episodes if e in metrics[name]]
        if not ms:
            continue
        leads = [m["first_lead_s"] for m in ms if m["first_lead_s"] is not None]
        summary[name] = {
            "episodes_with_lead": len(leads), "episodes_ahead_at_end": sum(m["ahead_at_end"] for m in ms),
            "first_lead_s_median": None if not leads else float(np.median(leads)),
            "final_gap_m_median": float(np.median([m["final_gap_m"] for m in ms])),
            "collision_steps_total": sum(m["collision_steps"] for m in ms),
            "episodes_with_collision": sum(m["collision_steps"] > 0 for m in ms),
            "target_switches_mean": float(np.mean([m["target_switches"] for m in ms])),
            "no_feasible_total": sum(m["no_feasible"] for m in ms),
            "gp_used_share": float(sum(m["gp_used"] for m in ms) / max(sum(m["decisions"] for m in ms), 1)),
            "wall_seconds_mean": float(np.mean([m["wall_seconds"] for m in ms])),
        }
    # 成對：兩者都超車時的時間差；只有一方超車的場數
    for variant, other in [(v, o) for v in PAPER_VARIANTS for o in ("relative", "relative_switch")]:
        if not metrics[variant] or not metrics[other]:
            continue
        both, only_paper, only_other, faster = [], 0, 0, 0
        for e in episodes:
            if e not in metrics[variant] or e not in metrics[other]:
                continue
            a, b = metrics[variant][e]["first_lead_s"], metrics[other][e]["first_lead_s"]
            if a is not None and b is not None:
                both.append(a - b)
                faster += a < b
            only_paper += a is not None and b is None
            only_other += a is None and b is not None
        summary[f"{variant}_vs_{other}"] = {
            "both_led": len(both), "paper_earlier": faster,
            "lead_time_diff_median_s": None if not both else float(np.median(both)),
            "only_paper_led": only_paper, "only_other_led": only_other,
            "collision_steps_diff_per_episode": [metrics[variant][e]["collision_steps"] - metrics[other][e]["collision_steps"]
                                                 for e in episodes if e in metrics[variant] and e in metrics[other]]}
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    plot(episodes, metrics)
    main_scene = {}
    for path in sorted((HERE / "runs_main").glob("*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))["results"][0]
        main_scene[item["strategy"]] = {**{k: item[k] for k in ("front_speed", "attacker_speed", "initial_gap")},
                                        "settings": item["settings"], **episode_metrics(item)}
    (HERE / "main_scene.json").write_text(json.dumps(main_scene, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(main_scene, ensure_ascii=False, indent=2))


def plot(episodes: list[str], metrics: dict) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    surface, ink, muted, grid = "#fcfcfb", "#1f1f1d", "#6b6a63", "#e4e3de"
    shown = ("paper", "relative", "relative_switch")
    colors = {"paper": "#1baf7a", "relative": "#2a78d6", "relative_switch": "#eb6834"}
    labels = {"paper": "paper_rollout (GP)", "relative": "relative (no GP)",
              "relative_switch": "relative + switch cost (no GP)"}
    markers = {"paper": "^", "relative": "o", "relative_switch": "s"}
    figure = Figure(figsize=(12, 4.2), layout="constrained", facecolor=surface)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    x = np.arange(len(episodes))
    panels = (("first_lead_s", "First lead > 0.6 m (s); top row = never"),
              ("final_gap_m", "Final gap: front s − attacker s (m)"),
              ("collision_steps", "Collision-box overlap steps"))
    for axis, (key, title) in zip(axes, panels):
        axis.set_facecolor(surface)
        for name in shown:
            if not metrics[name]:
                continue
            values = []
            for e in episodes:
                value = metrics[name][e][key]
                values.append(np.nan if value is None else value)
            values = np.array(values, dtype=float)
            if key == "first_lead_s":
                never = np.isnan(values)
                top = max(np.nanmax(np.concatenate([np.array([metrics[n][e][key] or np.nan for e in episodes], float)
                                                    for n in shown if metrics[n]])), 1.0) * 1.08
                values = np.where(never, top, values)
            axis.scatter(x, values, s=26, marker=markers[name], color=colors[name], label=labels[name],
                         edgecolors=surface, linewidths=0.6, zorder=3)
        axis.set_title(title, color=ink, fontsize=10, loc="left")
        axis.set_xlabel("Episode (same initial conditions)", color=muted, fontsize=9)
        axis.set_xticks(x[::2])
        axis.grid(True, color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, labelsize=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
        if key == "final_gap_m":
            axis.axhline(0.0, color=muted, linewidth=1.0)
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncol=3, frameon=False, fontsize=9, labelcolor=ink)
    figure.savefig(HERE / "paired.png", dpi=150, facecolor=surface)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "main", "summarize"))
    parser.add_argument("strategy", nargs="?", choices=STRATEGIES)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.command == "run":
        run(args.strategy, args.shard)
    elif args.command == "main":
        run_main_scene(args.strategy)
    else:
        summarize()
