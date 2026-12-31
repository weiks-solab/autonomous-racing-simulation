"""圖：由 summary.json 與 errors.csv 重畫。python plots.py"""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LABEL = {"1～2 m": "gap 1 to 2 m", "0.8～1 m": "0.8 to 1 m", "0.6～0.8 m": "0.6 to 0.8 m", "0～0.6 m": "0 to 0.6 m",
         "−0.6～0 m": "−0.6 to 0 m"}
SERIES = (("current_20261229", "constant", BLUE, "constant speed and d, current runs"),
          ("current_20261229", "gp", ORANGE, "GP mean rollout, current runs"),
          ("offline_20261125", "gp", AQUA, "GP mean rollout, 11/25 offline test"))
ROWS = (("d", "Lateral d (m)"), ("s", "Along-track s (m)"), ("heading", "Heading (rad)"), ("speed", "Speed (m/s)"))


def _figure(rows, columns, size, **share):
    figure = Figure(figsize=size, layout="constrained", facecolor=SURFACE)
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False, **share)
    for axis in axes.flat:
        axis.set_facecolor(SURFACE)
        axis.grid(True, axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, labelsize=8)
        for side, spine in axis.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color(GRID)
    return figure, axes


def _legend(figure, axis, columns):
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=columns, frameon=False, fontsize=9, labelcolor=INK)


def horizon(statistic, name):
    rows = list(csv.DictReader((HERE / "errors.csv").open(encoding="utf-8")))
    figure, axes = _figure(len(ROWS), len(LABEL), (14, 10), sharex=True, sharey="row")
    for column, (group, title) in enumerate(LABEL.items()):
        for line, (output, ylabel) in enumerate(ROWS):
            axis = axes[line, column]
            counts = {}
            for dataset, method, color, label in SERIES:
                pick = [r for r in rows if (r["set"], r["gap_group"], r["output"], r["method"])
                        == (dataset, group, output, method) and int(r["n"]) >= 20]
                if pick:
                    counts[dataset] = int(pick[0]["n"])
                    axis.plot([float(r["horizon_s"]) for r in pick], [float(r[statistic]) for r in pick], color=color,
                              linewidth=2, marker="o", markersize=4, label=label)
            if line == 0:
                note = f"n={counts.get('current_20261229', 0)}"
                note += f"; 11/25 n={counts['offline_20261125']}" if "offline_20261125" in counts else "; 11/25 no data"
                axis.set_title(f"{title}\n{note}", color=INK, fontsize=10)
            if column == 0:
                axis.set_ylabel(ylabel, color=INK)
            if line == len(ROWS) - 1:
                axis.set_xlabel("Prediction time (s)", color=INK)
    for line in range(len(ROWS)):   # 同列共用 y 軸，全部畫完再定範圍
        top = max(max(item.get_ydata()) for axis in axes[line] for item in axis.get_lines())
        axes[line, 0].set_ylim(0, top * 1.06)
    _legend(figure, axes[0, 0], 3)
    word = "Mean absolute error" if statistic == "mae" else "90th percentile of absolute error"
    figure.suptitle(f"{word} of the front car, by gap at the start of the prediction", color=INK, fontsize=12)
    figure.savefig(HERE / name, dpi=130, facecolor=SURFACE)


def defense_effect(summary):
    figure, axes = _figure(1, 2, (11, 4), sharey=True)
    names, x = list(LABEL), np.arange(len(LABEL))
    for axis, h in zip(axes[0], ("0.5s", "1s")):
        for offset, key, color, label in ((-0.2, "gp_mae_current", ORANGE, "vs the defender as it runs now"),
                                          (0.2, "gp_mae_training_defense", BLUE,
                                           "vs the same defender with the settings used for training data")):
            values = [summary["defense_effect"][n][h][key] for n in names]
            axis.bar(x + offset, values, 0.37, color=color, label=label)
            for a, v in zip(x + offset, values):
                axis.text(a, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK)
        axis.set_xticks(x, [LABEL[n] for n in names])
        axis.set_title(f"{h[:-1]} s ahead", color=INK, fontsize=10)
    axes[0, 0].set_ylabel("GP lateral error, MAE (m)", color=INK)
    _legend(figure, axes[0, 0], 2)
    figure.suptitle("Same GP prediction scored against two defender settings (same start, same rear-car path)",
                    color=INK, fontsize=11)
    figure.savefig(HERE / "defense_effect.png", dpi=130, facecolor=SURFACE)


def nf_blocking(summary):
    nf = summary["no_feasible"]
    figure, axes = _figure(1, 2, (10, 4), sharey=True)
    hs = ("0.1s", "0.3s", "0.5s", "1s")
    for axis, key, title in ((axes[0, 0], "before_nf", "Within 1 s before the first no_feasible"),
                             (axes[0, 1], "other_moments", "Other moments")):
        for field, color, label in (("actual_mean", AQUA, "actual"), ("predicted_mean", ORANGE, "GP prediction")):
            values = [nf[key][h]["rear_at_h"][field] for h in hs]
            axis.plot([float(h[:-1]) for h in hs], values, color=color, linewidth=2, marker="o", markersize=5, label=label)
        axis.set_title(f"{title} (n={nf[key]['n']})", color=INK, fontsize=10)
        axis.set_xlabel("Prediction time (s)", color=INK)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Front car's mean move toward the rear car (m)", color=INK, fontsize=9)
    _legend(figure, axes[0, 0], 2)
    figure.savefig(HERE / "nf_blocking.png", dpi=130, facecolor=SURFACE)


def draw(summary=None):
    summary = summary or json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    horizon("mae", "horizon_mae.png")
    horizon("p90", "horizon_p90.png")
    defense_effect(summary)
    nf_blocking(summary)


if __name__ == "__main__":
    draw()
