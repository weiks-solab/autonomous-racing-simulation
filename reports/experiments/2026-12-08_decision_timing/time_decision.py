"""量測 main 預設場景中，各車策略每次「實際做決策」的 update 耗時（不含不需決策的步）。只讀取專案程式。

    python time_decision.py <relative_overtake|paper_rollout_overtake> <攻方決策週期 s>
"""

from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
STRATEGY = sys.argv[1]          # relative_overtake 或 paper_rollout_overtake
PERIOD = float(sys.argv[2])
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import main  # noqa: E402
from strategy.assignment import StrategyAssignment  # noqa: E402

times = {"vehicle-1": [], "vehicle-2": []}
breakdown = {"evaluate": [], "predict_other": []}
Original = main.StrategyManager


class Timing(Original):
    def update(self, observations, track, time_seconds):
        if not hasattr(self, "_wrapped"):
            self._wrapped = True
            for vehicle_id, strategy in self.strategies.items():
                inner = strategy.update

                def timed(*args, _inner=inner, _id=vehicle_id, _strategy=strategy, **kwargs):
                    source = getattr(_strategy, "algorithm", _strategy)
                    before = getattr(source, "last_evaluation_time", None)
                    start = time.perf_counter()
                    result = _inner(*args, **kwargs)
                    elapsed = time.perf_counter() - start
                    after = getattr(source, "last_evaluation_time", None)
                    if after != before:     # 這一步真的做了決策
                        times[_id].append(elapsed)
                    return result
                strategy.update = timed
            attacker = self.strategies["vehicle-1"]
            for name, key in (("_evaluate_candidate", "evaluate"), ("_predict_other", "predict_other")):
                inner = getattr(attacker, name)

                def timed_part(*args, _inner=inner, _key=key, **kwargs):
                    start = time.perf_counter()
                    try:
                        return _inner(*args, **kwargs)
                    finally:
                        breakdown[_key].append(time.perf_counter() - start)
                setattr(attacker, name, timed_part)
        return super().update(observations, track, time_seconds)


assignments = dict(main.STRATEGY_ASSIGNMENTS)
assignments["vehicle-1"] = StrategyAssignment(STRATEGY)
paper = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
started = time.perf_counter()
with patch.multiple(main, StrategyManager=Timing, STRATEGY_ASSIGNMENTS=assignments,
                    RELATIVE_OVERTAKING_CONFIG=replace(main.RELATIVE_OVERTAKING_CONFIG, decision_period=PERIOD),
                    PAPER_ROLLOUT_OVERTAKING_CONFIG=replace(paper, relative=replace(paper.relative, decision_period=PERIOD))), \
        patch("main.SimulationVisualizer"), redirect_stdout(io.StringIO()):
    main.run_simulation()
wall = time.perf_counter() - started


def stats(values):
    values = [v * 1000 for v in values]
    return {"n": len(values), "mean_ms": round(statistics.mean(values), 1), "median_ms": round(statistics.median(values), 1),
            "p90_ms": round(sorted(values)[int(0.9 * (len(values) - 1))], 1), "max_ms": round(max(values), 1)}


decisions = len(times["vehicle-1"])
print(json.dumps({
    "strategy": STRATEGY, "period": PERIOD, "wall_s": round(wall, 1),
    "attacker_decision": stats(times["vehicle-1"]),
    "defender_decision": stats(times["vehicle-2"]),
    "attacker_candidate_eval_total_per_decision_ms": round(sum(breakdown["evaluate"]) * 1000 / decisions, 1),
    "attacker_candidates_per_decision": round(len(breakdown["evaluate"]) / decisions, 1),
    "attacker_predict_other_per_decision_ms": round(sum(breakdown["predict_other"]) * 1000 / decisions, 1),
}, indent=1))
