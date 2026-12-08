"""計時：paper_rollout_overtake 目前（共用一次推演）vs 每條候選各自推演；28 條與 5 條。只讀取專案程式，不修改。

main 預設場景、攻方 paper_rollout_overtake、決策週期固定 0.05 s；在 3～12 s 每秒取一個 GP 啟用的決策，各重複 3 次取中位數。
    python time_per_candidate.py
"""

import copy
from contextlib import redirect_stdout
from dataclasses import replace
import importlib.util
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

spec = importlib.util.spec_from_file_location(
    "cf", ROOT / "reports/experiments/2026-12-07_counterfactual_conditioning/counterfactual.py")
cf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cf)

import main  # noqa: E402
from strategy.assignment import StrategyAssignment  # noqa: E402
from strategy.rollout_overtaking import PreviousPlan  # noqa: E402

ATTACKER = "vehicle-1"
TARGET_TIMES = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
snapshots = []          # (strategy copy before the decision, observations, track, t)
pending = {}

Original = main.StrategyManager


class Capture(Original):
    def update(self, observations, track, time_seconds):
        strategy = self.strategies[ATTACKER]
        want = any(target <= time_seconds < target + 0.2 for target in TARGET_TIMES) and \
            not any(target <= s[3] < target + 0.2 and target <= time_seconds < target + 0.2
                    for s in snapshots for target in TARGET_TIMES)
        if want:
            model, strategy.model = strategy.model, None
            pending["copy"] = copy.deepcopy(strategy)
            strategy.model = model
            pending["model"] = model
        result = super().update(observations, track, time_seconds)
        snap = result[ATTACKER].candidate_snapshot
        if want and snap is not None and abs(snap.evaluated_at - time_seconds) < 1e-9:
            snapshots.append((pending["copy"], observations, track, time_seconds))
        return result


assignments = dict(main.STRATEGY_ASSIGNMENTS)
assignments[ATTACKER] = StrategyAssignment("paper_rollout_overtake")
paper = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
paper = replace(paper, relative=replace(paper.relative, decision_period=0.05))
with patch.multiple(main, StrategyManager=Capture, STRATEGY_ASSIGNMENTS=assignments, SIMULATION_SECONDS=12.5,
                    PAPER_ROLLOUT_OVERTAKING_CONFIG=paper), \
        patch("main.SimulationVisualizer"), redirect_stdout(io.StringIO()):
    main.run_simulation()
model = pending["model"]


def fresh(snapshot, **config_changes):
    strategy = copy.deepcopy(snapshot[0])
    strategy.model = model
    if config_changes:
        strategy.config = replace(strategy.config, **config_changes)
    return strategy


def timed_decision(snapshot, **config_changes):
    """回傳 (總耗時, 推演耗時, 候選評估耗時, 候選數, 策略)。"""
    strategy = fresh(snapshot, **config_changes)
    clock = {"rollout": 0.0, "evaluate": 0.0}
    rollout, evaluate = strategy._rollout, strategy._evaluate_candidate

    def rollout_timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            return rollout(*args, **kwargs)
        finally:
            clock["rollout"] += time.perf_counter() - start

    def evaluate_timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            return evaluate(*args, **kwargs)
        finally:
            clock["evaluate"] += time.perf_counter() - start

    strategy._rollout, strategy._evaluate_candidate = rollout_timed, evaluate_timed
    _, observations, track, t = snapshot
    others = [o for k, o in observations.items() if k != ATTACKER]
    start = time.perf_counter()
    strategy.update(observations[ATTACKER], others, track, t)
    total = time.perf_counter() - start
    strategy._rollout, strategy._evaluate_candidate = rollout, evaluate
    return total, clock["rollout"], clock["evaluate"], len(strategy.last_candidates), strategy


def per_candidate(strategy, snapshot, count):
    """前 count 條候選各自推演（逐條呼叫 _rollout，model.predict 含 σ）與各自的平均軌跡；另計批次版（只算平均）。"""
    _, observations, track, t = snapshot
    vehicle = observations[ATTACKER]
    front = observations[strategy.target_state.vehicle_id]
    candidates = strategy.last_candidates[:count]
    start = time.perf_counter()
    rollouts = []
    for c in candidates:
        rollout, reason = strategy._rollout(vehicle, front, track, t, PreviousPlan(t, c.prediction, c.maneuver.target_d))
        rollouts.append(rollout)
    loop = time.perf_counter() - start
    start = time.perf_counter()
    for rollout in rollouts:
        if rollout is not None:
            strategy._mean_prediction(front, track, rollout)
    mean_traj = time.perf_counter() - start
    start = time.perf_counter()
    result, reason = cf.batched_rollout(strategy, vehicle, front, track, t, [(c.prediction, 0.0) for c in candidates])
    batched = time.perf_counter() - start
    return loop, mean_traj, batched, sum(r is None for r in rollouts)


rows = []
for snapshot in snapshots:
    for repeat in range(3):
        total, roll, evaluate, n, strategy = timed_decision(snapshot)
        if strategy.last_rollout is None:
            break  # GP 未啟用（退回定速），不計
        total5, roll5, eval5, n5, s5 = timed_decision(snapshot, lateral_target_count=5, speed_candidates_enabled=False)
        loop28, mean28, batch28, fail28 = per_candidate(strategy, snapshot, n)
        loop5, mean5, batch5, _ = per_candidate(s5, snapshot, n5)
        _, _, batch1, _ = per_candidate(strategy, snapshot, 1)
        rows.append({"t": snapshot[3], "n": n, "n5": n5, "total": total, "rollout": roll, "evaluate": evaluate,
                     "total5": total5, "rollout5": roll5, "evaluate5": eval5,
                     "loop28": loop28, "mean28": mean28, "batch28": batch28, "batch1": batch1,
                     "loop5": loop5, "mean5": mean5, "batch5": batch5, "fail28": fail28})

med = {key: statistics.median(r[key] for r in rows) * (1000 if key not in ("t", "n", "n5", "fail28") else 1)
       for key in rows[0]}
print(json.dumps({"decisions_timed": len(rows), "distinct_times": sorted({r["t"] for r in rows}),
                  "median_ms": {k: round(v, 1) for k, v in med.items()}}, indent=1))
