"""paper_rollout_overtake 閉迴路：RBF／Matérn 只用平均，以及同成本設定、不用 GP 的 relative_overtake。

沿用 2026-11-25_paper_switch_cost/why_switch.py 的 run（假畫面、記錄每次決策），只把輸出改到本目錄的 runs/。
  python run.py <matern|rbf|relative> <main|demo>
換目標成本 0.3、進度權重 2 與 main 相同；matern／rbf 固定 mean_only。
"""

import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "2026-11-25_paper_switch_cost"))
import why_switch  # noqa: E402
import main  # noqa: E402
from strategy.assignment import StrategyAssignment  # noqa: E402

MODELS = {"matern": "models/compact/paper_gp_matern_v1.npz", "rbf": "models/compact/paper_gp_v1.npz"}


def run(kind: str, scene: str) -> None:
    out = HERE / "runs" / kind
    out.mkdir(parents=True, exist_ok=True)
    why_switch.HERE = out
    if kind == "relative":
        assignments = dict(main.STRATEGY_ASSIGNMENTS)
        assignments["vehicle-1"] = StrategyAssignment("relative_overtake")
        relative = replace(main.RELATIVE_OVERTAKING_CONFIG, switch_weight=0.3)
        with patch.multiple(main, STRATEGY_ASSIGNMENTS=assignments, RELATIVE_OVERTAKING_CONFIG=relative):
            print(f"relative_overtake switch={relative.switch_weight} progress={relative.progress_weight}", flush=True)
            why_switch.run(scene, 0.3, {})
        return
    with patch.object(main, "PAPER_GP_MODEL_PATH", MODELS[kind]):
        print(f"model: {main.PAPER_GP_MODEL_PATH}", flush=True)
        why_switch.run(scene, 0.3, {"mean_only": 1.0})


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
