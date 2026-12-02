"""kmdkl 賽道（論文形狀，放大 3 倍）：形狀圖、與圓角矩形的計算耗時比較、閉迴路冒煙測試。

    python run.py plot                         輸出 track.png（中心線、邊界、起點與方向）
    python run.py timing <賽道> <relative|paper>   6 s 場景的各部分耗時，附加到 timing.jsonl
    python run.py smoke <relative|paper> [標籤]  kmdkl 上 main 預設場景 21 s，寫入 smoke_<策略>[_標籤].json

timing 沿用 2026-12-02_geometry_fast_paths/ab_timing.py 的計時方式；smoke 沿用 2026-12-02_current_setup/evaluate.py 的單場執行與指標。
"""

from collections import defaultdict
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402

import main  # noqa: E402
from core.track_geometry import track_length  # noqa: E402
from strategy.assignment import StrategyAssignment  # noqa: E402

TRACK = "kmdkl"


def plot() -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    surface, ink, muted = "#fcfcfb", "#1f1f1d", "#6b6a63"
    with patch.object(main, "TRACK_NAME", TRACK):
        track = main.create_demo_track()
    points = track.centerline
    closed = np.vstack((points, points[:1]))
    tangents = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    figure = Figure(figsize=(7.5, 5.2), layout="constrained", facecolor=surface)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for side in (-1.0, 1.0):
        edge = points + side * track.width / 2.0 * normals
        edge = np.vstack((edge, edge[:1]))
        axis.plot(edge[:, 0], edge[:, 1], color=ink, linewidth=1.6)
    axis.plot(closed[:, 0], closed[:, 1], color=muted, linewidth=0.8, linestyle="--")
    axis.annotate("", xy=points[25], xytext=points[0],
                  arrowprops={"arrowstyle": "->", "color": "#1baf7a", "linewidth": 1.8})
    axis.scatter(*points[0], color="#1baf7a", s=20, zorder=3)
    axis.set_aspect("equal")
    axis.set_title(f"kmdkl x{main.TRACK_KMDKL_SCALE:g}: length {track_length(track):.1f} m, "
                   f"width {track.width:g} m, {len(points)} points", color=ink, fontsize=10, loc="left")
    axis.set_facecolor(surface)
    axis.tick_params(colors=muted, labelsize=8)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.savefig(HERE / "track.png", dpi=150, facecolor=surface)


def timing(track_name: str, kind: str) -> None:
    from strategy import defending as de
    from strategy import relative_overtaking as ro
    acc, cnt = defaultdict(float), defaultdict(int)

    def wrap(owner, name, key):
        original = getattr(owner, name)

        def timed(*args, **kwargs):
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                acc[key] += time.perf_counter() - started
                cnt[key] += 1
        return patch.object(owner, name, timed)

    patches = {"SIMULATION_SECONDS": 6.0, "TRACK_NAME": track_name}
    assignments = dict(main.STRATEGY_ASSIGNMENTS)
    assignments["vehicle-1"] = StrategyAssignment("relative_overtake" if kind == "relative" else "paper_rollout_overtake")
    patches["STRATEGY_ASSIGNMENTS"] = assignments
    timers = [wrap(ro.RelativeOvertakingStrategy, "update", "attacker"),
              wrap(ro.RelativeOvertakingStrategy, "_evaluate_candidate", "candidates"),
              wrap(ro, "predict_bicycle_trajectory", "candidate_rollouts"),
              wrap(de.CostBasedDefenseStrategy, "update", "defender")]
    if kind == "paper":
        from strategy import paper_rollout_overtaking as pro
        timers.append(wrap(pro.PaperRolloutOvertakingStrategy, "_rollout", "gp_rollout"))
    for timer in timers:
        timer.start()
    try:
        with patch.multiple(main, **patches), patch("main.SimulationVisualizer"), redirect_stdout(io.StringIO()):
            started = time.perf_counter()
            main.run_simulation()
            wall = time.perf_counter() - started
    finally:
        for timer in timers:
            timer.stop()
    with patch.object(main, "TRACK_NAME", track_name):
        track = main.create_demo_track()
    result = {"track": track_name, "kind": kind, "centerline_points": len(track.centerline),
              "track_length_m": round(track_length(track), 2), "wall_s": round(wall, 1),
              "candidate_calls": cnt["candidates"],
              "candidate_ms_each": round(1000 * acc["candidates"] / max(cnt["candidates"], 1), 2),
              "rollout_ms_each": round(1000 * acc["candidate_rollouts"] / max(cnt["candidate_rollouts"], 1), 2),
              "attacker_ms_per_update": round(1000 * acc["attacker"] / max(cnt["attacker"], 1), 2),
              "defender_total_s": round(acc["defender"], 2)}
    if kind == "paper":
        result["gp_rollout_ms_each"] = round(1000 * acc["gp_rollout"] / max(cnt["gp_rollout"], 1), 1)
    print(json.dumps(result), flush=True)
    with (HERE / "timing.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(result) + "\n")


def smoke(strategy: str, tag: str = "") -> None:
    spec = importlib.util.spec_from_file_location(
        "current_setup_evaluate", HERE.parent / "2026-12-02_current_setup" / "evaluate.py")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    specs = {item.vehicle_id: item for item in main.VEHICLE_SPECS}
    rear, front = specs[base.ATTACKER], specs[base.DEFENDER]
    scenario = {"episode": "main", "origin": rear.start_s, "initial_gap": front.start_s - rear.start_s,
                "front_speed": front.target_speed, "attacker_speed": rear.target_speed}
    with patch.object(main, "TRACK_NAME", TRACK):
        result = base.run_one(strategy, scenario)
    off: dict[str, int] = {}
    for decision in result["decisions"]:
        if decision["gp_off"]:
            off[decision["gp_off"]] = off.get(decision["gp_off"], 0) + 1
    summary = {"track": TRACK, "scale": main.TRACK_KMDKL_SCALE, "width": main.TRACK_WIDTH, "strategy": strategy,
               **scenario,
               "settings": result["settings"], **base.episode_metrics(result), "gp_off": off}
    name = f"smoke_{strategy}_{tag}" if tag else f"smoke_{strategy}"
    (HERE / f"{name}.json").write_text(
        json.dumps({"summary": summary, "result": result}, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "plot":
        plot()
    elif command == "timing":
        timing(sys.argv[2], sys.argv[3])
    elif command == "smoke":
        smoke(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
    else:
        raise SystemExit(__doc__)
