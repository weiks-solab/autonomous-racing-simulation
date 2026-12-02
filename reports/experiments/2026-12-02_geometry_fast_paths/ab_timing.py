"""A/B：同一場景、同一台機器，量各部分的實際耗時（6 s 場景）。

用法：python ab_timing.py <專案根目錄> <paper|relative> <標籤>
修改前的專案根目錄：把專案複製一份，將 core/track.py、core/track_geometry.py、strategy/offset_path.py 換成修改前版本。
"""
import io, os, sys, time, json
from collections import defaultdict
from contextlib import redirect_stdout
from unittest.mock import patch
ROOT, KIND = sys.argv[1], sys.argv[2]
sys.path.insert(0, ROOT); os.chdir(ROOT); os.environ.setdefault("MPLBACKEND", "Agg")
import main
from strategy import relative_overtaking as ro, defending as de, bicycle_prediction as bp
from strategy.assignment import StrategyAssignment
acc, cnt = defaultdict(float), defaultdict(int)
def wrap(owner, name, key):
    f = getattr(owner, name)
    def w(*a, **k):
        t = time.perf_counter()
        try: return f(*a, **k)
        finally: acc[key] += time.perf_counter() - t; cnt[key] += 1
    return patch.object(owner, name, w)
patches = {"SIMULATION_SECONDS": 6.0}
if KIND == "relative":
    a = dict(main.STRATEGY_ASSIGNMENTS); a["vehicle-1"] = StrategyAssignment("relative_overtake"); patches["STRATEGY_ASSIGNMENTS"] = a
ps = [wrap(ro.RelativeOvertakingStrategy, "update", "attacker"), wrap(ro.RelativeOvertakingStrategy, "_evaluate_candidate", "candidates"),
      wrap(ro, "predict_bicycle_trajectory", "candidate_rollouts"), wrap(de.CostBasedDefenseStrategy, "update", "defender")]
if KIND == "paper":
    from strategy import paper_rollout_overtaking as pro
    ps.append(wrap(pro.PaperRolloutOvertakingStrategy, "_rollout", "gp_rollout"))
for p in ps: p.start()
with patch.multiple(main, **patches), patch("main.SimulationVisualizer"), redirect_stdout(io.StringIO()):
    t = time.perf_counter(); main.run_simulation(); wall = time.perf_counter() - t
out = {"root": sys.argv[3], "kind": KIND, "wall_s": round(wall, 1)}
for k in acc: out[k + "_total_s"] = round(acc[k], 2)
out["candidate_calls"] = cnt["candidates"]; out["candidate_ms_each"] = round(1000 * acc["candidates"] / cnt["candidates"], 2)
out["rollout_ms_each"] = round(1000 * acc["candidate_rollouts"] / max(cnt["candidate_rollouts"], 1), 2)
print(json.dumps(out))
