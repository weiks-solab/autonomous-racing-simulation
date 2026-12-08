"""曲率涵蓋賽道（coverage）：形狀與曲率剖面圖、各賽道與現有 GP 訓練樣本的曲率涵蓋率、閉迴路冒煙測試。

    python run.py plot                          輸出 track.png（正向、鏡像）與 curvature.png（κ(s) 剖面）
    python run.py coverage                      輸出 coverage.json、coverage.png
    python run.py smoke <relative|paper>        coverage 上 main 預設場景 21 s，寫入 smoke_<策略>.json

曲率三元組與 paper GP 的 front_curvature_0／1／2 同定義（training_data/curvature_coverage.py）。
smoke 沿用 2026-12-02_current_setup/evaluate.py 的單場執行與指標，同 2026-12-02_kmdkl_track/run.py。
"""

from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402

import main  # noqa: E402
from core.track_factory import TrackConfig, create_track  # noqa: E402
from core.track_geometry import track_length  # noqa: E402
from training_data.curvature_coverage import (  # noqa: E402
    box_fraction, classify, coverage_table, curvature_profile, summary_table, support_fraction,
)

TRACK = "coverage"
PAPER_MODEL = ROOT / "models" / "compact" / "paper_gp_v1.npz"
CURVATURE_COLUMNS = slice(7, 10)   # PAPER_FEATURES 中 front_curvature_0／1／2 的欄位
SUPPORT_RADIUS = 0.05              # 1/m；三元組與最近參考點的歐氏距離門檻
PROFILE_STEP = 0.1                 # m

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1d", "#6b6a63", "#e4e3dd"
COLORS = {"straight": "#a3a29b", "left": "#2a6fdb", "right": "#e07b25", "reversal": "#8b4fc9"}


def build(name: str, mirror: bool = False):
    """與 main 相同的尺寸參數；下載圖用其 CSV 路寬。"""
    with patch.multiple(main, TRACK_NAME=name, TRACK_MIRROR=mirror):
        return main.create_demo_track()


def side_of(label: str) -> str:
    return label if label in ("straight", "reversal") else label.split("_")[1]


def training_triples() -> np.ndarray:
    saved = np.load(PAPER_MODEL, allow_pickle=False)
    prefix = "front_delta_d__"
    inputs = saved[prefix + "x_train"] * saved[prefix + "scaler_scale"] + saved[prefix + "scaler_mean"]
    return inputs[:, CURVATURE_COLUMNS]


def _style(axis) -> None:
    axis.set_facecolor(SURFACE)
    axis.tick_params(colors=MUTED, labelsize=8)
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot() -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    figure = Figure(figsize=(10.5, 5.8), layout="constrained", facecolor=SURFACE)
    FigureCanvasAgg(figure)
    for axis, mirror in zip(figure.subplots(1, 2), (False, True)):
        track = build(TRACK, mirror)
        points = track.centerline
        tangents = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
        normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
        for side in (-1.0, 1.0):
            edge = points + side * track.width / 2.0 * normals
            edge = np.vstack((edge, edge[:1]))
            axis.plot(edge[:, 0], edge[:, 1], color=INK, linewidth=1.2)
        # 中心線依各點的曲率三元組分類上色。
        spacing = track_length(track) / len(points)
        _, triples = curvature_profile(track, step=spacing)
        labels = [side_of(label) for label in classify(triples[:len(points)])]
        for index in range(len(points)):
            following = points[(index + 1) % len(points)]
            axis.plot((points[index, 0], following[0]), (points[index, 1], following[1]),
                      color=COLORS[labels[index]], linewidth=2.6, solid_capstyle="butt")
        axis.annotate("", xy=points[30], xytext=points[0],
                      arrowprops={"arrowstyle": "->", "color": INK, "linewidth": 1.6})
        axis.scatter(*points[0], color=INK, s=18, zorder=3)
        axis.set_aspect("equal")
        axis.set_title(f"{'mirrored (clockwise)' if mirror else 'forward (counterclockwise)'}: "
                       f"{track_length(track):.1f} m, width {track.width:g} m", color=INK, fontsize=10, loc="left")
        _style(axis)
    handles = [Line2D([], [], color=color, linewidth=3, label=name) for name, color in COLORS.items()]
    figure.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=9,
                  labelcolor=INK)
    figure.savefig(HERE / "track.png", dpi=150, facecolor=SURFACE)

    figure = Figure(figsize=(10.5, 3.4), layout="constrained", facecolor=SURFACE)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    track = build(TRACK)
    s, triples = curvature_profile(track, step=PROFILE_STEP)
    for radius in (2.0, 3.0, 5.0, 8.0):
        for sign in (1.0, -1.0):
            axis.axhline(sign / radius, color=GRID, linewidth=0.8, zorder=0)
        axis.text(s[-1] + 0.8, 1.0 / radius, f"R{radius:g}", color=MUTED, fontsize=7, va="center")
    axis.axhline(0.0, color=MUTED, linewidth=0.6, zorder=0)
    axis.plot(s, triples[:, 0], color=COLORS["left"], linewidth=1.4)
    axis.set_xlabel("s (m)", color=MUTED, fontsize=8)
    axis.set_ylabel("centerline curvature (1/m), left +", color=MUTED, fontsize=8)
    axis.set_title("coverage track: curvature along the forward lap (front_curvature_0)",
                   color=INK, fontsize=10, loc="left")
    _style(axis)
    figure.savefig(HERE / "curvature.png", dpi=150, facecolor=SURFACE)


def coverage() -> None:
    sources = {
        "rounded_rectangle": ("rounded_rectangle", False),
        "kmdkl": ("kmdkl", False),
        "coverage": (TRACK, False),
        "coverage_mirror": (TRACK, True),
        "Oschersleben": ("Oschersleben", False),
    }
    profiles, tracks = {}, {}
    for key, (name, mirror) in sources.items():
        track = build(name, mirror)
        profiles[key] = curvature_profile(track, step=PROFILE_STEP)[1]
        tracks[key] = {"length_m": round(track_length(track), 2), "width_m": track.width,
                       "points": len(track.centerline), "mirror": mirror}
    profiles["coverage+mirror"] = np.vstack((profiles["coverage"], profiles["coverage_mirror"]))
    samples = training_triples()

    tables = {key: {"summary": summary_table(classify(values)), "classes": coverage_table(classify(values))}
              for key, values in profiles.items()}
    tables["paper_gp_v1_training_samples"] = {
        "summary": summary_table(classify(samples)), "classes": coverage_table(classify(samples))}
    references = {
        "paper_gp_v1_training_samples": samples,
        "rounded_rectangle_profile": profiles["rounded_rectangle"],
        "coverage+mirror_profile": profiles["coverage+mirror"],
    }
    support = {
        query: {reference: {"support": round(support_fraction(values, profiles[query], SUPPORT_RADIUS), 4),
                            "box": round(box_fraction(values, profiles[query]), 4)}
                for reference, values in references.items()}
        for query in ("kmdkl", "Oschersleben", "rounded_rectangle")
    }
    extremes = {key: {"min": round(float(values.min()), 3), "max": round(float(values.max()), 3),
                      "p1": round(float(np.percentile(values[:, 0], 1)), 3),
                      "p99": round(float(np.percentile(values[:, 0], 99)), 3)}
                for key, values in {**profiles, "paper_gp_v1_training_samples": samples}.items()}
    result = {"profile_step_m": PROFILE_STEP, "support_radius_per_m": SUPPORT_RADIUS,
              "main": {"TRACK_WIDTH": main.TRACK_WIDTH, "TRACK_POINT_COUNT": main.TRACK_POINT_COUNT,
                       "TRACK_KMDKL_SCALE": main.TRACK_KMDKL_SCALE,
                       "TRACK_SAMPLE_SPACING": main.TRACK_SAMPLE_SPACING},
              "tracks": tracks, "tables": tables, "support": support, "curvature_extremes": extremes}
    (HERE / "coverage.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": {k: v["summary"] for k, v in tables.items()}, "support": support},
                     indent=1), flush=True)
    _plot_coverage(tables)


def _plot_coverage(tables: dict) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    order = ["paper_gp_v1_training_samples", "rounded_rectangle", "kmdkl", "Oschersleben",
             "coverage", "coverage+mirror"]
    names = ["paper GP v1 training samples", "rounded_rectangle", "kmdkl x3", "Oschersleben",
             "coverage (forward)", "coverage + mirror"]
    figure = Figure(figsize=(8.5, 3.6), layout="constrained", facecolor=SURFACE)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for row, key in enumerate(order):
        left = 0.0
        for group in ("straight", "left", "right", "reversal"):
            share = tables[key]["summary"][group]
            axis.barh(row, share, left=left, color=COLORS[group], height=0.62,
                      edgecolor=SURFACE, linewidth=1.5, label=group if row == 0 else None)
            if share >= 0.06:
                axis.text(left + share / 2, row, f"{share:.0%}", ha="center", va="center",
                          color="white", fontsize=8)
            left += share
    axis.set_yticks(range(len(order)), names, color=INK, fontsize=9)
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xticks([])
    axis.set_title("share of (κ0, κ1, κ2) triples by class; |κ| < 0.05 1/m counts as straight",
                   color=INK, fontsize=10, loc="left")
    figure.legend(loc="outside lower center", ncols=4, frameon=False, fontsize=9, labelcolor=INK)
    _style(axis)
    figure.savefig(HERE / "coverage.png", dpi=150, facecolor=SURFACE)


def smoke(strategy: str) -> None:
    spec = importlib.util.spec_from_file_location(
        "current_setup_evaluate", HERE.parent / "2026-12-02_current_setup" / "evaluate.py")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    specs = {item.vehicle_id: item for item in main.VEHICLE_SPECS}
    rear, front = specs[base.ATTACKER], specs[base.DEFENDER]
    scenario = {"episode": "main", "origin": rear.start_s, "initial_gap": front.start_s - rear.start_s,
                "front_speed": front.target_speed, "attacker_speed": rear.target_speed}
    with patch.multiple(main, TRACK_NAME=TRACK, TRACK_MIRROR=False), redirect_stdout(io.StringIO()):
        result = base.run_one(strategy, scenario)
    off: dict[str, int] = {}
    for decision in result["decisions"]:
        if decision["gp_off"]:
            off[decision["gp_off"]] = off.get(decision["gp_off"], 0) + 1
    summary = {"track": TRACK, "width": main.TRACK_WIDTH, "strategy": strategy, **scenario,
               "settings": result["settings"], **base.episode_metrics(result), "gp_off": off}
    (HERE / f"smoke_{strategy}.json").write_text(
        json.dumps({"summary": summary, "result": result}, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "plot":
        plot()
    elif command == "coverage":
        coverage()
    elif command == "smoke":
        smoke(sys.argv[2])
    else:
        raise SystemExit(__doc__)
