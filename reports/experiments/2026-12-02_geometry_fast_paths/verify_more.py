"""在 2026-11-24 等價驗證的 11 個場景外，加上候選推演較重的 3 個場景，再做逐位元比對。

用法（專案根目錄）：
    python reports/experiments/2026-12-02_geometry_fast_paths/verify_more.py run <輸出.json> [場景 ...]
    python reports/experiments/2026-12-02_geometry_fast_paths/verify_more.py compare <a.json> <b.json>
"""
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-24_refactor_equivalence"))
import verify_equivalence as ve  # noqa: E402
import main  # noqa: E402
from strategy.assignment import StrategyAssignment  # noqa: E402

relative = dict(main.STRATEGY_ASSIGNMENTS)
relative["vehicle-1"] = StrategyAssignment("relative_overtake")
ve.SCENARIOS.update({
    "relative_default_21s": lambda: ve.run_main({"STRATEGY_ASSIGNMENTS": relative}),
    "interaction_demo_6s": lambda: ve.run_main({"SIMULATION_SECONDS": 6.0}, interaction_demo=True),
    "paper_sampled_4s": lambda: ve.run_main({
        "SIMULATION_SECONDS": 4.0,
        "PAPER_ROLLOUT_OVERTAKING_CONFIG": replace(main.PAPER_ROLLOUT_OVERTAKING_CONFIG, mean_only=False)}),
})

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        ve.run(Path(sys.argv[2]), sys.argv[3:])
    elif len(sys.argv) == 4 and sys.argv[1] == "compare":
        raise SystemExit(ve.compare(Path(sys.argv[2]), Path(sys.argv[3])))
    else:
        raise SystemExit(__doc__)
