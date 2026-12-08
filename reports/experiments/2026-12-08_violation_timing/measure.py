"""原側同速度候選被避撞責任剔除時，違反發生的時間與侵入深度（量測，不改策略）。

閉迴路與 2026-12-08_alongside_reward 的 w=0 相同（main 目前設定）；每次攻方決策後讀取策略的候選，
對「上一步目標 d、本次所選速度」的候選若不可行，重算整段避撞責任的橢圓值：
    g_k = b²·ρ_k² − b²，ρ_k = √((Δt/a)² + (Δn/b)²)，ρ<1 即違反（overlap_rule 下 ℓ=0）
記錄第一次違反時間、最小 ρ（最深）與其時間、違反持續時間。另記錄實際選中候選的最小 ρ 作對照。
    python measure.py run <paper|relative> [--shard i/n]   20 組，寫入 runs/<策略>_<i>of<n>.json
    python measure.py main <paper|relative>                main 預設場景，寫入 runs_main/<策略>.json
    python measure.py check                                核對閉迴路與 alongside_reward 的 w=0 逐項相同
    python measure.py summarize                            輸出 summary.json、violation_timing.png
"""

import argparse
from contextlib import redirect_stdout
import importlib.util
import io
import json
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
from core.track_geometry import track_length  # noqa: E402
from strategy.collision_check import states_at_times  # noqa: E402
from strategy.responsibility import PairPrediction, responsibility_constraint  # noqa: E402

STRATEGIES = ("paper", "relative")


def rho_profile(strategy, vehicle, others, candidate, track) -> np.ndarray:
    """候選對比較對象的 ρ_k（含 k=0）；與策略的 _responsibility_result 相同的組法。"""
    config = strategy.config.responsibility
    target_id = strategy.target_state.vehicle_id
    other = next(item for item in others if item.vehicle_id == target_id)
    prediction = candidate.prediction
    pair = PairPrediction(
        target_id, other.geometry,
        states_at_times(strategy.last_other_predictions[target_id], prediction.times),
        strategy._relative_progress(vehicle, other, prediction, track_length(track)),
        strategy._pair_uncertainty(target_id, prediction.times),
    )
    values = responsibility_constraint(prediction.states, vehicle.geometry, pair, config, use_bound=False)
    scale = config.ellipse_lateral
    return np.sqrt(np.maximum(values / scale**2 + 1.0, 0.0))


def summarize_profile(rho: np.ndarray, times: tuple[float, ...]) -> dict:
    future = rho[1:]
    inside = np.flatnonzero(future < 1.0)
    deepest = int(np.argmin(future)) + 1
    dt = times[1] - times[0]
    return {"first_violation_s": None if inside.size == 0 else round(float(times[inside[0] + 1]), 3),
            "min_rho": round(float(rho[deepest]), 4), "min_rho_s": round(float(times[deepest]), 3),
            "violation_duration_s": round(float(inside.size * dt), 3), "rho_now": round(float(rho[0]), 4)}


def run_one(strategy_name: str, scenario: dict) -> dict:
    records, collision_steps = [], []
    original = main.StrategyManager
    detect = main.find_vehicle_collisions

    class Recording(original):
        def update(self, observations, track, time_seconds):
            attacker = self.strategies[base.ATTACKER]
            previous = (attacker.decision.target_d, attacker.decision.speed_limit)
            result = super().update(observations, track, time_seconds)
            decision = result[base.ATTACKER]
            snapshot = decision.candidate_snapshot
            if (snapshot is None or abs(snapshot.evaluated_at - time_seconds) > 1e-9
                    or attacker.target_state is None or attacker.config.responsibility is None):
                return result
            vehicle = observations[base.ATTACKER]
            others = [item for key, item in observations.items() if key != base.ATTACKER]
            candidates = attacker.last_candidates
            chosen = next(c for c in candidates
                          if c.maneuver.target_d == decision.target_d and c.speed_limit == decision.speed_limit)
            old = [c for c in candidates if c.maneuver.target_d == previous[0]]
            same_speed = next((c for c in old if c.speed_limit == decision.speed_limit), None)
            record = {
                "t": round(time_seconds, 3), "previous_target_d": previous[0], "previous_speed": previous[1],
                "target_d": decision.target_d, "speed_limit": decision.speed_limit, "mode": str(decision.mode),
                "old_feasible_speeds": [c.speed_limit for c in old if c.feasible],
                "chosen_min_rho": (round(float(np.min(rho_profile(attacker, vehicle, others, chosen, track)[1:])), 4)
                                   if chosen.feasible else None),
            }
            if same_speed is not None and not same_speed.feasible:
                rho = rho_profile(attacker, vehicle, others, same_speed, track)
                profile = summarize_profile(rho, same_speed.prediction.times)
                # 核對：重算的第一次違反時間須等於策略記錄的剔除時間。
                profile["strategy_violation_s"] = round(same_speed.collision.time_seconds, 3)
                profile["violation_vehicle"] = same_speed.collision.vehicle_id
                record["old_same_speed"] = profile
            records.append(record)
            return result

    def counting(vehicles):
        pairs = detect(vehicles)
        collision_steps.append(bool(pairs))
        return pairs

    patches = ev.weight_patches(strategy_name, scenario, 0.0)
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
    config = ev.attacker_config(strategy_name, patches)
    return {**scenario, "strategy": strategy_name, "wall_seconds": wall, "time_step": main.MODEL_CONFIG.time_step,
            "relative_gap": [round(g, 5) for g in gaps], "collision_steps": int(sum(collision_steps)),
            "records": records, "horizon": config.prediction_horizon,
            "ellipse_axes": [config.responsibility.ellipse_longitudinal, config.responsibility.ellipse_lateral]}


def _write(path: Path, strategy: str, results: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"strategy": strategy, "seed": base.SEED, "seconds": main.SIMULATION_SECONDS,
                                "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "results": results},
                               default=str) + "\n", encoding="utf-8")


def run(strategy: str, shard: str) -> None:
    index, count = (int(part) for part in shard.split("/"))
    track_len = base.track_length(main.create_demo_track())
    chosen = [item for number, item in enumerate(base.scenarios(track_len)) if number % count == index]
    results = []
    for scenario in chosen:
        results.append(run_one(strategy, scenario))
        print(f"{strategy} {scenario['episode']} done in {results[-1]['wall_seconds']:.0f} s", flush=True)
    _write(HERE / "runs" / f"{strategy}_{index}of{count}.json", strategy, results)


def run_main_scene(strategy: str) -> None:
    specs = {spec.vehicle_id: spec for spec in main.VEHICLE_SPECS}
    rear, front = specs[base.ATTACKER], specs[base.DEFENDER]
    scenario = {"episode": "main", "origin": rear.start_s, "initial_gap": front.start_s - rear.start_s,
                "front_speed": front.target_speed, "attacker_speed": rear.target_speed}
    _write(HERE / "runs_main" / f"{strategy}.json", strategy, [run_one(strategy, scenario)])


def _load(folder: Path) -> dict[str, dict[str, dict]]:
    runs: dict[str, dict[str, dict]] = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data["results"]:
            runs.setdefault(data["strategy"], {})[item["episode"]] = item
    return runs


def check() -> None:
    """量測掛鉤不得改變閉迴路：車距與碰撞須與 alongside_reward 的 w=0 逐項相同。"""
    report = {}
    for scope, mine, theirs in (("paired_20", HERE / "runs", REWARD / "runs"),
                                ("main_scene", HERE / "runs_main", REWARD / "runs_main")):
        new, old = _load(mine), ev._load(theirs)
        for strategy, items in new.items():
            reference = old[(strategy, 0.0)]
            same = [items[e]["relative_gap"] == reference[e]["relative_gap"]
                    and items[e]["collision_steps"] == reference[e]["collision_steps"] for e in items]
            report[f"{scope}_{strategy}"] = {"episodes": len(same), "identical": int(sum(same))}
    (HERE / "closed_loop_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def _side(value: float) -> int:
    return 0 if value == 0.0 else (1 if value > 0.0 else -1)


def _rows(items: dict[str, dict]) -> list[dict]:
    """首次領先前、原側同速度候選被剔除的決策；附上這次決策的結果類別。"""
    rows = []
    for episode, item in items.items():
        gaps, dt = np.array(item["relative_gap"]), item["time_step"]
        lead = np.flatnonzero(gaps < -base.LEAD_MARGIN)
        for record in item["records"]:
            if (len(lead) and record["t"] >= lead[0] * dt) or "old_same_speed" not in record:
                continue
            if record["target_d"] == record["previous_target_d"]:
                outcome = "stay_slower"  # 留在原目標，換成其他速度
            elif _side(record["target_d"]) * _side(record["previous_target_d"]) < 0:
                outcome = "side_switch"
            else:
                outcome = "target_switch_same_side_or_center"
            rows.append({"episode": episode, "gap_m": float(gaps[int(round(record["t"] / dt))]),
                         "outcome": outcome, "old_target_any_feasible": bool(record["old_feasible_speeds"]),
                         "chosen_min_rho": record["chosen_min_rho"], **record["old_same_speed"]})
    return rows


def summarize() -> None:
    summary = {}
    percent = lambda values, q: [round(float(v), 3) for v in np.percentile(values, q)] if len(values) else None  # noqa: E731
    for scope, folder in (("paired_20", HERE / "runs"), ("main_scene", HERE / "runs_main")):
        for strategy, items in _load(folder).items():
            rows = _rows(items)
            mismatch = sum(row["first_violation_s"] != row["strategy_violation_s"] for row in rows)
            groups = {"all": rows}
            for outcome in ("side_switch", "stay_slower", "target_switch_same_side_or_center"):
                groups[outcome] = [row for row in rows if row["outcome"] == outcome]
            groups["side_switch_old_target_still_feasible"] = [
                row for row in groups["side_switch"] if row["old_target_any_feasible"]]
            result = {"rejections_before_lead": len(rows), "recheck_mismatch": mismatch}
            for name, group in groups.items():
                first = np.array([row["first_violation_s"] for row in group], dtype=float)
                depth = np.array([1.0 - row["min_rho"] for row in group], dtype=float)
                result[name] = {
                    "count": len(group),
                    "first_violation_s_p10_25_50_75_90": percent(first, [10, 25, 50, 75, 90]),
                    "share_first_violation_after_0_5s": None if not len(first) else round(float(np.mean(first > 0.5)), 3),
                    "share_first_violation_le_0_3s": None if not len(first) else round(float(np.mean(first <= 0.3)), 3),
                    "depth_1_minus_min_rho_p25_50_75_90": percent(depth, [25, 50, 75, 90]),
                    "share_depth_lt_0_1": None if not len(depth) else round(float(np.mean(depth < 0.1)), 3),
                    "violation_duration_s_p25_50_75": percent([row["violation_duration_s"] for row in group], [25, 50, 75]),
                    "gap_m_p25_50_75": percent([row["gap_m"] for row in group], [25, 50, 75]),
                    "chosen_min_rho_p10_50": percent([row["chosen_min_rho"] for row in group
                                                      if row["chosen_min_rho"] is not None], [10, 50]),
                }
            summary[f"{scope}_{strategy}"] = result
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot()
    print(json.dumps(summary, indent=2))


def plot() -> None:
    """20 組 paper：原側同速度候選第一次違反的時間 × 最深侵入，依這次決策的結果分色。"""
    import matplotlib.pyplot as plt

    items = _load(HERE / "runs").get("paper")
    if not items:
        return
    rows = _rows(items)
    surface, ink, muted, grid = "#ffffff", "#191919", "#666666", "#e6e6e6"
    # 參考色票前三個分類槽位，依固定順序指派。
    series = (("side_switch", "switched to the other side", "#257de0", "o"),
              ("stay_slower", "stayed on the old target at a lower speed", "#f47230", "s"),
              ("target_switch_same_side_or_center", "changed target on the same side / to centre", "#00b894", "^"))
    figure, axis = plt.subplots(figsize=(7.5, 4.6), layout="constrained", facecolor=surface)
    axis.set_facecolor(surface)
    rng = np.random.default_rng(0)
    for key, label, color, marker in series:
        group = [row for row in rows if row["outcome"] == key]
        if not group:
            continue
        x = np.array([row["first_violation_s"] for row in group]) + rng.uniform(-0.008, 0.008, len(group))
        y = np.array([1.0 - row["min_rho"] for row in group])
        axis.scatter(x, y, s=22, color=color, marker=marker, edgecolors=surface, linewidths=0.8, alpha=0.85,
                     label=f"{label} (n={len(group)})")
    axis.set_xlabel("first predicted violation of the old-side, same-speed candidate (s into the 1 s horizon)",
                    color=muted, fontsize=9)
    axis.set_ylabel("deepest intrusion 1 − min ρ (0 = ellipse edge)", color=muted, fontsize=9)
    axis.set_title("paper, 20 episodes: how early and how deep the rejected old-side candidate violates",
                   color=ink, fontsize=10, loc="left")
    axis.grid(True, color=grid, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=muted, labelsize=8)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.legend(loc="outside lower center", ncol=1, frameon=False, fontsize=8, labelcolor=ink)
    figure.savefig(HERE / "violation_timing.png", dpi=150, facecolor=surface)


def reclassify_counterfactual() -> None:
    """12/07 反事實的 290 次換邊（攻方在後、上一步目標不在中心線），依共用推演下原側目標的可行性重新分類。"""
    folder = HERE.parent / "2026-12-07_counterfactual_conditioning" / "runs"
    counts = {"flips": 0, "all_rejected": 0, "same_speed_rejected": 0, "same_speed_feasible": 0,
              "same_speed_rejected_chosen_cruise": 0, "same_speed_rejected_old_only_slower": 0}
    cost_gap = []
    rank = lambda speed: np.inf if speed is None else speed  # noqa: E731
    for path in sorted(folder.glob("*.json")):
        for item in json.loads(path.read_text(encoding="utf-8"))["results"]:
            for record in item["counterfactual"]:
                if "skip" in record or record["gap"] <= 0 or _side(record["prev_target"]) == 0:
                    continue
                chosen = record["candidates"][record["chosen"]]
                if _side(chosen["target_d"]) * _side(record["prev_target"]) >= 0:
                    continue
                counts["flips"] += 1
                old = [c for c in record["candidates"]
                       if c["target_d"] == record["prev_target"] and c["shared_cost"] is not None]
                if not old:
                    counts["all_rejected"] += 1
                elif any(c["speed"] == chosen["speed"] for c in old):
                    counts["same_speed_feasible"] += 1
                else:
                    counts["same_speed_rejected"] += 1
                    counts["same_speed_rejected_chosen_cruise"] += chosen["speed"] is None
                    counts["same_speed_rejected_old_only_slower"] += all(
                        rank(c["speed"]) < rank(chosen["speed"]) for c in old)
                    cost_gap.append(min(c["shared_cost"] for c in old) - chosen["shared_cost"])
    counts["same_speed_rejected_cost_gap_m_p25_50_75"] = [round(float(v), 2) for v in np.percentile(cost_gap, [25, 50, 75])]
    (HERE / "counterfactual_reclassified.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "main", "check", "summarize", "reclassify"))
    parser.add_argument("strategy", nargs="?", choices=STRATEGIES)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.command == "run":
        run(args.strategy, args.shard)
    elif args.command == "main":
        run_main_scene(args.strategy)
    elif args.command == "reclassify":
        reclassify_counterfactual()
    elif args.command == "check":
        check()
    else:
        summarize()
