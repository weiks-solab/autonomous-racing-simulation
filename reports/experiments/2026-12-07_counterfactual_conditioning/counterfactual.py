"""反事實：paper_rollout_overtake 的前車推演若改用「各候選自己的軌跡」，可行性與選擇會怎麼變。

閉迴路照常執行（前車推演沿上一步計畫、所有候選共用，與 main 相同）。每次攻方決策、候選評估完成後，
另外做一次不影響行為的比對：
  - 上一步計畫與 28 個候選各自當作自車未來，一次批次推演前車（只用 GP 平均，同 main 的 mean_only）；
  - 每個候選換上「自己那條」前車預測，用策略原本的 _evaluate_candidate 重算避撞責任與成本；
  - 依原本的選擇規則找出反事實選擇。
第 0 條（上一步計畫）的批次推演須與策略實際推演一致，作為重寫推演的核對。

    python counterfactual.py run [--shard i/n]   20 組（同 2026-12-02 的初始條件），寫入 runs/paper_<i>of<n>.json
    python counterfactual.py main                main 預設場景，寫入 runs_main/paper.json
    python counterfactual.py plain               main 預設場景、不掛反事實，寫入 runs_main/plain.json（核對不影響閉迴路）
    python counterfactual.py summarize           輸出 summary.json、per_episode.csv、bias.png
"""

import argparse
import csv
from contextlib import nullcontext
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "2026-12-02_current_setup"
_spec = importlib.util.spec_from_file_location("current_setup_evaluate", BASELINE / "evaluate.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)  # 會把專案根目錄加入 sys.path 並載入 main

import numpy as np  # noqa: E402

import main  # noqa: E402
import strategy.assignment as assignment  # noqa: E402
from core.track_geometry import track_length  # noqa: E402
from strategy.collision_check import PredictedVehicle  # noqa: E402
from strategy.interaction_features import heading_error, paper_feature_rows  # noqa: E402
from strategy.observations import create_vehicle_observation  # noqa: E402
from strategy.paper_rollout_overtaking import PaperRollout, PaperRolloutOvertakingStrategy  # noqa: E402
from strategy.rollout_overtaking import plan_d_at, plan_state_at  # noqa: E402

RECHECK_EVERY = 10   # 每 10 次決策，用共用預測重算一次所有候選，須與原結果相同


def gp_mean(model, rows):
    """只算 GP 平均：y_std·(k(x, X_train)·α)＋y_mean。sklearn 的 predict 不要 σ 時仍會做 n×n 三角求解，
    這裡省掉；與策略實際推演（model.predict）的一致性由每次決策的 check_d、check_s 核對。"""
    columns = []
    for pipeline in model.predictors:
        scaled = pipeline.named_steps["scaler"].transform(rows)
        gp = pipeline.named_steps["gp"]
        value = gp.kernel_(scaled, gp.X_train_) @ gp.alpha_
        columns.append(np.asarray(gp._y_train_std * value + gp._y_train_mean, dtype=float).reshape(-1))
    return np.column_stack(columns)


def batched_rollout(strategy, vehicle, front, track, now, plans):
    """同 PaperRolloutOvertakingStrategy._rollout（mean_only），但一次推演多條自車未來。

    plans：[(自車預測軌跡, 該軌跡上對應「現在」的時間)]。回傳 (progress, offsets, exit_steps) 或 (None, 原因)。
    """
    model = strategy.model
    step = model.horizon_seconds
    segment_steps = round(model.segment_seconds / step)
    count = round(strategy.config.prediction_horizon / step)
    recorded = {}
    for back in range(1, 2 * segment_steps + 1):
        for key in (vehicle.vehicle_id, front.vehicle_id):
            value = strategy.history.d_at(key, now - back * step)
            if value is None:
                return None, "no_history"
            recorded[key, -back] = value
    length = track_length(track)
    n = len(plans)
    s = np.full(n, front.track_position.s)
    d = np.full(n, front.track_position.d)
    psi = np.full(n, heading_error(front, track))
    speed = np.full(n, max(0.0, front.state.velocity))
    travelled = np.zeros(n)
    progress, offsets = np.zeros((n, count + 1)), np.zeros((n, count + 1))
    offsets[:, 0] = d
    active = np.ones(n, dtype=bool)
    exit_steps = np.full(n, -1)
    for k in range(count):
        rows = np.empty((n, 14))
        for i, (prediction, lag) in enumerate(plans):
            ego = vehicle if k == 0 else create_vehicle_observation(
                vehicle.vehicle_id, plan_state_at(prediction, lag + k * step, track), vehicle.geometry, track)
            ego_past, front_past = [], np.empty((1, 2))
            for column, back in enumerate((2 * segment_steps, segment_steps)):
                node = k - back
                if node < 0:
                    ego_past.append(recorded[vehicle.vehicle_id, node])
                    front_past[0, column] = recorded[front.vehicle_id, node]
                else:
                    ego_past.append(vehicle.track_position.d if node == 0
                                    else plan_d_at(prediction, lag + node * step))
                    front_past[0, column] = offsets[i, node]
            rows[i] = paper_feature_rows(ego, (ego_past[0], ego_past[1]), s[i:i + 1], d[i:i + 1],
                                         psi[i:i + 1], speed[i:i + 1], front_past, track,
                                         model.curvature_lookahead)[0]
        reasons = model.check_rows(rows)
        if k == 0 and reasons[0] is not None:
            return None, f"out_of_range:{reasons[0]}"
        for i in np.flatnonzero(active):
            if reasons[i] is not None:
                active[i], exit_steps[i] = False, k
        delta = np.zeros((n, 4))
        delta[:, 0] = speed * step
        if active.any():
            delta[active] = gp_mean(model, rows[active])
        travelled = travelled + delta[:, 0]
        s = (s + delta[:, 0]) % length
        d = d + delta[:, 1]
        psi = np.remainder(psi + delta[:, 2] + math.pi, 2.0 * math.pi) - math.pi
        speed = np.maximum(speed + delta[:, 3], 0.0)
        progress[:, k + 1], offsets[:, k + 1] = travelled, d
    return (progress, offsets, exit_steps), ""


def _cost(candidate):
    return None if not candidate.feasible else round(candidate.total_cost, 6)


def _collision_time(candidate):
    return None if candidate.collision is None else round(candidate.collision.time_seconds, 3)


class CounterfactualPaper(PaperRolloutOvertakingStrategy):
    """行為與父類別相同；只在 _snapshot 前加一段不改狀態的比對，結果寫入 records。"""

    records: list = []   # 每場執行前由 run_one 換成新串列

    def update(self, vehicle, others, track, time_seconds):
        self._cf_context = (others, track)
        try:
            return super().update(vehicle, others, track, time_seconds)
        finally:
            self._cf_context = None

    def _snapshot(self, vehicle, time_seconds, best):
        if best is not None and self.target_state is not None:
            self.records.append(self._counterfactual(vehicle, time_seconds, best))
        return super()._snapshot(vehicle, time_seconds, best)

    def _evaluate_all(self, vehicle, track, others, prediction, candidates):
        """把目標前車的預測換成 prediction（每個候選可不同），用原本的 _evaluate_candidate 重算。"""
        target_id = self.target_state.vehicle_id
        saved = (dict(self.last_other_predictions), self.last_target_prediction)
        results = []
        try:
            for index, candidate in enumerate(candidates):
                own = prediction(index)
                self.last_other_predictions[target_id] = own
                self.last_target_prediction = own
                obstacles = tuple(PredictedVehicle(o.vehicle_id, o.geometry, self.last_other_predictions[o.vehicle_id])
                                  for o in others)
                results.append(self._evaluate_candidate(
                    vehicle, track, candidate.maneuver.target_d, self.target_state.gap, obstacles, others,
                    speed_limit=candidate.speed_limit))
        finally:
            self.last_other_predictions, self.last_target_prediction = saved
        return results

    def _choose(self, evaluated):
        """同 RelativeOvertakingStrategy.update 的選擇規則；self.decision 此時仍是上一次決策。"""
        feasible = [c for c in evaluated if c.feasible]
        if not feasible:
            fallback = self._latest_collision(evaluated)
            return next(i for i, c in enumerate(evaluated) if c is fallback)
        best = min(feasible, key=lambda c: (c.total_cost, c.maneuver.target_d != self.decision.target_d,
                                             c.speed_limit != self.decision.speed_limit))
        return next(i for i, c in enumerate(evaluated) if c is best)

    def _counterfactual(self, vehicle, now, best) -> dict:
        others, track = self._cf_context
        target = self.target_state
        front = next(o for o in others if o.vehicle_id == target.vehicle_id)
        candidates = list(self.last_candidates)
        record = {"t": round(now, 3), "gap": round(target.gap, 4),
                  "rear_d": round(vehicle.track_position.d, 4), "front_d": round(front.track_position.d, 4),
                  "rear_v": round(vehicle.state.velocity, 3), "front_v": round(front.state.velocity, 3),
                  "prev_target": self.decision.target_d, "prev_speed": self.decision.speed_limit,
                  "chosen": next(i for i, c in enumerate(candidates) if c is best)}
        rollout, plan = self.last_rollout, self.last_plan
        if rollout is None:
            record["skip"] = self.last_reason or "no_rollout"
            return record
        plans = [(plan.prediction, now - plan.time_seconds)] + [(c.prediction, 0.0) for c in candidates]
        batch, reason = batched_rollout(self, vehicle, front, track, now, plans)
        if batch is None:
            record["skip"] = f"batch_{reason}"
            return record
        progress, offsets, exits = batch
        record["check_d"] = float(np.max(np.abs(offsets[0] - rollout.mean_d)))
        record["check_s"] = float(np.max(np.abs(progress[0] - rollout.mean_progress)))
        record["plan_target"] = plan.target_d

        def own_prediction(index):
            row = index + 1
            single = PaperRollout(rollout.node_times, progress[row:row + 1], offsets[row:row + 1],
                                  (int(exits[row]),), ("",))
            return self._mean_prediction(front, track, single)

        own = self._evaluate_all(vehicle, track, others, own_prediction, candidates)
        if len(self.records) % RECHECK_EVERY == 0:
            shared = self.last_other_predictions[target.vehicle_id]
            again = self._evaluate_all(vehicle, track, others, lambda index: shared, candidates)
            record["recheck_mismatch"] = sum(
                (a.feasible, _cost(a)) != (b.feasible, _cost(b)) for a, b in zip(again, candidates))
        record["cf_chosen"] = self._choose(own)
        record["shared_end_d"] = round(float(rollout.mean_d[-1]), 4)
        record["shared_mid_d"] = round(float(np.interp(0.5, rollout.node_times, rollout.mean_d)), 4)
        record["candidates"] = [{
            "target_d": c.maneuver.target_d, "speed": c.speed_limit,
            "shared_cost": _cost(c), "shared_hit": _collision_time(c),
            "own_cost": _cost(o), "own_hit": _collision_time(o),
            "own_end_d": round(float(offsets[i + 1, -1]), 4),
            "own_mid_d": round(float(np.interp(0.5, rollout.node_times, offsets[i + 1])), 4),
            "own_exit": int(exits[i + 1]),
        } for i, (c, o) in enumerate(zip(candidates, own))]
        return record


def run_one(scenario: dict, counterfactual: bool = True) -> dict:
    records: list = []
    CounterfactualPaper.records = records
    context = (patch.object(assignment, "PaperRolloutOvertakingStrategy", CounterfactualPaper)
               if counterfactual else nullcontext())
    with context:
        result = base.run_one("paper", scenario)
    result["counterfactual"] = records
    result["config"] = {"mean_only": main.PAPER_ROLLOUT_OVERTAKING_CONFIG.mean_only,
                        "ellipse_sigma": main.PAPER_ROLLOUT_OVERTAKING_CONFIG.ellipse_sigma,
                        "switch_weight": main.PAPER_ROLLOUT_OVERTAKING_CONFIG.relative.switch_weight,
                        "progress_weight": main.PAPER_ROLLOUT_OVERTAKING_CONFIG.relative.progress_weight,
                        "safety_weight": main.PAPER_ROLLOUT_OVERTAKING_CONFIG.relative.safety_weight,
                        "prediction_horizon": main.PAPER_ROLLOUT_OVERTAKING_CONFIG.relative.prediction_horizon,
                        "responsibility": str(main.PAPER_ROLLOUT_OVERTAKING_CONFIG.relative.responsibility),
                        "track": main.TRACK_NAME, "model": main.PAPER_GP_MODEL_PATH}
    return result


def check_config() -> None:
    config = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
    if not config.mean_only or config.ellipse_sigma != 0.0:
        raise SystemExit("counterfactual rollout assumes mean_only=True and ellipse_sigma=0 (main 目前設定)")


def write(path: Path, results: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"episodes": base.EPISODES, "seed": base.SEED, "seconds": main.SIMULATION_SECONDS,
                                "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                                "results": results}, default=str) + "\n", encoding="utf-8")


def main_scenario() -> dict:
    specs = {spec.vehicle_id: spec for spec in main.VEHICLE_SPECS}
    rear, front = specs[base.ATTACKER], specs[base.DEFENDER]
    return {"episode": "main", "origin": rear.start_s, "initial_gap": front.start_s - rear.start_s,
            "front_speed": front.target_speed, "attacker_speed": rear.target_speed}


# ---------- 分析 ----------

def side(value: float) -> int:
    return 0 if abs(value) < 1e-9 else (1 if value > 0 else -1)


def analyse(items: list[dict]) -> dict:
    """items：每場的 result。只看 GP 推演有啟用、攻方仍在後方（gap>0）、上一步目標不在中心線的決策。"""
    groups = {"same_side": [], "center": [], "opposite_side": []}
    flips = {key: {"own_infeasible_given_shared_feasible": 0, "shared_feasible": 0,
                   "own_feasible_given_shared_infeasible": 0, "shared_infeasible": 0} for key in groups}
    decisions = 0
    actual_switch = cf_switch = actual_flip = cf_flip = 0
    flip_detail = {"count": 0, "chosen_infeasible_under_own": 0, "cf_keeps_previous_target": 0,
                   "cf_on_previous_side": 0, "previous_target_all_rejected_shared": 0,
                   "previous_target_all_rejected_own": 0, "previous_side_all_rejected_shared": 0}
    check_d = check_s = 0.0
    recheck_mismatch = rechecks = 0
    skipped: dict[str, int] = {}
    toward_previous = 0
    accuracy = {"shared": [], "own_chosen": [], "constant_d": []}
    follow_x, follow_y, actual_x, actual_y = [], [], [], []
    feasible_shared, feasible_own = [], []
    cf_only = {"count": 0, "actual_choice_infeasible_under_own": 0}
    for item in items:
        records = item["counterfactual"]
        times = np.array([r["t"] for r in records])

        def record_near(t: float):
            # 決策時間是模擬步 0.02 s 的整數倍（週期 0.05 s 實際為 0.06 s），取最接近 t 且差距不超過 0.03 s 者。
            index = int(np.argmin(np.abs(times - t)))
            return records[index] if abs(times[index] - t) <= 0.03 + 1e-9 else None
        for record in records:
            if "skip" in record:
                skipped[record["skip"]] = skipped.get(record["skip"], 0) + 1
                continue
            check_d, check_s = max(check_d, record["check_d"]), max(check_s, record["check_s"])
            if "recheck_mismatch" in record:
                rechecks += 1
                recheck_mismatch += record["recheck_mismatch"]
            later = record_near(record["t"] + 1.0)
            candidates = record["candidates"]
            if later is not None and record["gap"] > 0:
                actual = later["front_d"]
                accuracy["shared"].append(abs(record["shared_end_d"] - actual))
                accuracy["own_chosen"].append(abs(candidates[record["chosen"]]["own_end_d"] - actual))
                accuracy["constant_d"].append(abs(record["front_d"] - actual))
                # 實際的跟隨：前車 1 s 橫移 對 （攻方 1 s 後的 d − 前車現在的 d）
                actual_x.append(later["rear_d"] - record["front_d"])
                actual_y.append(actual - record["front_d"])
            if record["gap"] > 0:
                feasible_shared.append(sum(c["shared_cost"] is not None for c in candidates))
                feasible_own.append(sum(c["own_cost"] is not None for c in candidates))
                # GP 的跟隨：各巡航候選自己的推演，前車 1 s 橫移 對 （候選目標 d − 前車現在的 d）
                for c in candidates:
                    if c["speed"] is None:
                        follow_x.append(c["target_d"] - record["front_d"])
                        follow_y.append(c["own_end_d"] - record["front_d"])
            previous = side(record["prev_target"])
            if record["gap"] <= 0 or previous == 0:
                continue
            decisions += 1
            toward_previous += (record["shared_end_d"] - record["front_d"]) * previous > 0
            for c in candidates:
                relation = side(c["target_d"]) * previous
                key = "same_side" if relation > 0 else "center" if relation == 0 else "opposite_side"
                groups[key].append((c["own_end_d"] - record["shared_end_d"]) * previous)
                stats = flips[key]
                if c["shared_cost"] is not None:
                    stats["shared_feasible"] += 1
                    stats["own_infeasible_given_shared_feasible"] += c["own_cost"] is None
                else:
                    stats["shared_infeasible"] += 1
                    stats["own_feasible_given_shared_infeasible"] += c["own_cost"] is not None
            chosen, cf = candidates[record["chosen"]], candidates[record["cf_chosen"]]
            actual_switch += chosen["target_d"] != record["prev_target"]
            cf_switch += cf["target_d"] != record["prev_target"]
            actual_flip += side(chosen["target_d"]) * previous < 0
            cf_flip += side(cf["target_d"]) * previous < 0
            if side(cf["target_d"]) * previous < 0 and not side(chosen["target_d"]) * previous < 0:
                cf_only["count"] += 1
                cf_only["actual_choice_infeasible_under_own"] += chosen["own_cost"] is None
            if side(chosen["target_d"]) * previous < 0:
                kept = [c for c in candidates if c["target_d"] == record["prev_target"]]
                same = [c for c in candidates if side(c["target_d"]) * previous > 0]
                flip_detail["count"] += 1
                flip_detail["chosen_infeasible_under_own"] += chosen["own_cost"] is None
                flip_detail["cf_keeps_previous_target"] += cf["target_d"] == record["prev_target"]
                flip_detail["cf_on_previous_side"] += side(cf["target_d"]) * previous > 0
                flip_detail["previous_target_all_rejected_shared"] += all(c["shared_cost"] is None for c in kept)
                flip_detail["previous_target_all_rejected_own"] += all(c["own_cost"] is None for c in kept)
                flip_detail["previous_side_all_rejected_shared"] += all(c["shared_cost"] is None for c in same)

    def rate(a, b):
        return None if b == 0 else round(a / b, 4)

    def slope(x, y):
        return None if len(x) < 2 else round(float(np.polyfit(x, y, 1)[0]), 4)

    return {
        "follow_gain": {"gp_own_rollout_slope": slope(follow_x, follow_y), "gp_n": len(follow_x),
                        "actual_slope": slope(actual_x, actual_y), "actual_n": len(actual_x)},
        "feasible_candidates_per_decision_behind": {
            "decisions": len(feasible_shared),
            "median_shared": None if not feasible_shared else float(np.median(feasible_shared)),
            "median_own": None if not feasible_own else float(np.median(feasible_own)),
            "all_infeasible_shared": sum(v == 0 for v in feasible_shared),
            "all_infeasible_own": sum(v == 0 for v in feasible_own)},
        "cf_only_side_flips": cf_only,
        "check": {"max_abs_d_m": check_d, "max_abs_progress_m": check_s,
                  "rechecks": rechecks, "recheck_mismatched_candidates": recheck_mismatch, "skipped": skipped},
        "decisions_behind_with_side": decisions,
        "shared_predicts_front_toward_previous_side": rate(toward_previous, decisions),
        "front_end_d_shift_own_minus_shared_toward_previous_side_m": {
            key: {"n": len(v), "median": None if not v else round(float(np.median(v)), 4),
                  "p10": None if not v else round(float(np.percentile(v, 10)), 4),
                  "p90": None if not v else round(float(np.percentile(v, 90)), 4)} for key, v in groups.items()},
        "feasibility_change": {key: {**stats,
                                     "rate_lost": rate(stats["own_infeasible_given_shared_feasible"], stats["shared_feasible"]),
                                     "rate_gained": rate(stats["own_feasible_given_shared_infeasible"], stats["shared_infeasible"])}
                               for key, stats in flips.items()},
        "switch_rate": {"actual_target_change": rate(actual_switch, decisions), "cf_target_change": rate(cf_switch, decisions),
                        "actual_side_flip": rate(actual_flip, decisions), "cf_side_flip": rate(cf_flip, decisions)},
        "side_flip_decisions": {**flip_detail, **{f"{k}_rate": rate(v, flip_detail["count"])
                                                  for k, v in flip_detail.items() if k != "count"}},
        "front_d_error_at_1s_m": {key: {"n": len(v), "mae": None if not v else round(float(np.mean(v)), 4)}
                                  for key, v in accuracy.items()},
    }


def summarize() -> None:
    items = []
    for path in sorted((HERE / "runs").glob("paper_*.json")):
        items.extend(json.loads(path.read_text(encoding="utf-8"))["results"])
    items.sort(key=lambda item: item["episode"])
    main_path = HERE / "runs_main" / "paper.json"
    main_item = json.loads(main_path.read_text(encoding="utf-8"))["results"][0] if main_path.exists() else None
    summary = {"episodes": len(items), "config": items[0]["config"] if items else None,
               "paired_20": analyse(items), "main_scene": None if main_item is None else analyse([main_item])}
    rows = []
    for item in items + ([main_item] if main_item else []):
        metrics = base.episode_metrics(item)
        one = analyse([item])
        rows.append({"episode": item["episode"], "front_speed": round(item["front_speed"], 3),
                     "attacker_speed": round(item["attacker_speed"], 3), **metrics,
                     "decisions_behind_with_side": one["decisions_behind_with_side"],
                     "actual_side_flip": one["switch_rate"]["actual_side_flip"],
                     "cf_side_flip": one["switch_rate"]["cf_side_flip"],
                     "flip_chosen_infeasible_under_own": one["side_flip_decisions"]["chosen_infeasible_under_own_rate"],
                     "flip_cf_on_previous_side": one["side_flip_decisions"]["cf_on_previous_side_rate"]})
    summary["per_episode_metrics"] = {r["episode"]: {k: r[k] for k in ("first_lead_s", "collision_steps", "target_switches")}
                                      for r in rows}
    if main_item is not None:
        plain = HERE / "runs_main" / "plain.json"
        if plain.exists():
            other = json.loads(plain.read_text(encoding="utf-8"))["results"][0]
            summary["closed_loop_unchanged"] = {key: other[key] == main_item[key]
                                                for key in ("decisions", "relative_gap", "collision_steps")}
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode_metrics"}, ensure_ascii=False, indent=2))
    plot(items)


def plot(items: list[dict]) -> None:
    """左：各候選換成自己的推演後，前車 1 s 終點 d 的移動（朝上一步那側為正）；右：可行性改變比例。"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    result = analyse(items)
    surface, ink, muted, grid = "#fcfcfb", "#1f1f1d", "#6b6a63", "#e4e3de"
    colors = {"same_side": "#2a78d6", "center": "#8a8983", "opposite_side": "#eb6834"}
    labels = {"same_side": "Same side as previous target", "center": "Centerline",
              "opposite_side": "Opposite side"}
    shifts = {key: [] for key in colors}
    for item in items:
        for record in item["counterfactual"]:
            if "skip" in record or record["gap"] <= 0 or side(record["prev_target"]) == 0:
                continue
            previous = side(record["prev_target"])
            for c in record["candidates"]:
                relation = side(c["target_d"]) * previous
                key = "same_side" if relation > 0 else "center" if relation == 0 else "opposite_side"
                shifts[key].append((c["own_end_d"] - record["shared_end_d"]) * previous)
    figure = Figure(figsize=(11, 4.0), layout="constrained", facecolor=surface)
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2)
    for axis in (left, right):
        axis.set_facecolor(surface)
        axis.grid(True, color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, labelsize=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
    bins = np.linspace(-0.8, 0.4, 49)
    for key in colors:
        if shifts[key]:
            left.hist(np.clip(shifts[key], bins[0], bins[-1]), bins=bins, color=colors[key], alpha=0.55,
                      label=labels[key], density=True)
    left.axvline(0.0, color=muted, linewidth=1.0)
    left.set_title("Front d at +1 s: own-path rollout − shared rollout\n(positive = toward previous target side, m)",
                   color=ink, fontsize=10, loc="left")
    left.legend(frameon=False, fontsize=8, labelcolor=ink)
    keys = list(colors)
    lost = [result["feasibility_change"][k]["rate_lost"] or 0.0 for k in keys]
    gained = [result["feasibility_change"][k]["rate_gained"] or 0.0 for k in keys]
    x = np.arange(len(keys))
    right.bar(x - 0.18, lost, width=0.36, color="#eb6834", label="Feasible → rejected")
    right.bar(x + 0.18, gained, width=0.36, color="#1baf7a", label="Rejected → feasible")
    right.set_xticks(x, [labels[k] for k in keys], fontsize=8, color=muted)
    right.set_title("Feasibility change when each candidate uses its own rollout", color=ink, fontsize=10, loc="left")
    right.legend(frameon=False, fontsize=8, labelcolor=ink)
    figure.savefig(HERE / "bias.png", dpi=150, facecolor=surface)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "main", "plain", "summarize"))
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.command in ("run", "main", "plain"):
        check_config()
    if args.command == "run":
        index, count = (int(part) for part in args.shard.split("/"))
        track_len = track_length(main.create_demo_track())
        chosen = [s for number, s in enumerate(base.scenarios(track_len)) if number % count == index]
        results = []
        for scenario in chosen:
            results.append(run_one(scenario))
            print(f"{scenario['episode']} done in {results[-1]['wall_seconds']:.0f} s", flush=True)
        write(HERE / "runs" / f"paper_{index}of{count}.json", results)
    elif args.command == "main":
        result = run_one(main_scenario())
        write(HERE / "runs_main" / "paper.json", [result])
        print(f"main: {json.dumps(base.episode_metrics(result))}", flush=True)
    elif args.command == "plain":
        result = run_one(main_scenario(), counterfactual=False)
        write(HERE / "runs_main" / "plain.json", [result])
        print(f"plain: {json.dumps(base.episode_metrics(result))}", flush=True)
    else:
        summarize()
