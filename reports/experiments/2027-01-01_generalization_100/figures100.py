"""由 summary.json、per_episode.csv、paired_comparisons.csv 與 runs/ 畫圖。

comparison.png 13 組主要指標；effects.png 成功率的成對差值；interactions.png 推演方式與預測模型、軟懲罰的交互作用；
no_feasible.png 成因分布；cases.png 代表性場次的時間序列（挑選規則見 pick_cases）。
"""

import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import campaign as ca  # noqa: E402
import aggregate100 as ag  # noqa: E402
from campaign import GROUPS, HERE, NAMES, gen  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COST_COLOR = {"base": "#257de0", "time": "#f47230", "fixed": "#00b894"}
COST_LABEL = {"base": "w = 300", "time": "time-weighted, r = 8", "fixed": "fixed, w = 1020"}
MODEL_COLOR, MODEL_LABEL = {"gp": "#257de0", "oracle": "#f47230"}, {"gp": "GP", "oracle": "Oracle"}
ROLLOUT_LABEL = {"shared": "shared", "per_candidate": "per candidate"}
BASELINE = "#8a8a8a"
BLOCKS = (("A", "GP, shared"), ("B", "GP, per candidate"), ("C", "Oracle, shared"), ("D", "Oracle, per candidate"))
CAUSE_LABEL = {"accepted": "intrusion accepted ≥ 0.3 s, clean option existed", "accepted_stuck": "intrusion accepted ≥ 0.3 s, no clean option",
               "short_warning": "warning < 0.3 s", "sudden": "no predicted intrusion before", "repeat": "repeat within 0.5 s"}
CAUSE_COLOR = dict(zip(CAUSE_LABEL, ("#257de0", "#f47230", "#00b894", "#f2a600", "#c4c4c4")))


def _axis(axis, title: str = "") -> None:
    axis.set_title(title, loc="left", fontsize=10, color=INK)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(length=0, labelsize=8.5, colors=MUTED)
    axis.set_axisbelow(True)


def load_episodes() -> dict[str, list[dict]]:
    result = {n: [] for n in NAMES}
    with (HERE / "per_episode.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            result[row["group"]].append(row)
    return result


def _rows() -> dict[str, float]:
    """13 組的 y 位置：四個區塊各三列，baseline 在最下方。"""
    place, y = {}, 0.0
    for letter, _ in BLOCKS:
        for i in (1, 2, 3):
            place[f"{letter}{i}"] = y
            y += 1.0
        y += 0.7
    place["E1"] = y
    return place


def comparison(summary: dict, episodes: dict) -> None:
    column = lambda n, key: np.array([float(r[key]) for r in episodes[n]])  # noqa: E731
    panels = (("success", "Contact-free overtakes (% of 100)", 100, "{:.0f}"), ("contact", "Episodes with body contact (%)", 100, "{:.0f}"),
              ("first_lead_censored", "First lead, mean (s; no lead = 21)", 1, "{:.1f}"), ("switches_per_s", "Side switches per s before lead, mean", 1, "{:.2f}"),
              ("no_feasible_decisions", "no_feasible decisions per episode, mean", 1, "{:.1f}"), ("slow_share", "Slow-down requests (% of decisions), mean", 100, "{:.0f}"))
    place = _rows()
    figure, axes = plt.subplots(2, 3, figsize=(12.0, 9.2), layout="constrained", facecolor="white", sharey=True)
    for axis, (key, title, scale, form) in zip(axes.flat, panels):
        for n in NAMES:
            values = column(n, key) * scale
            low, high = (np.array(gen.wilson(int(values.sum() / scale), len(values))) * scale if key in ("success", "contact") else gen.boot_ci(values))
            color = BASELINE if n == "E1" else COST_COLOR[GROUPS[n].cost]
            axis.plot([low, high], [place[n]] * 2, color=color, linewidth=2, solid_capstyle="round", zorder=2)
            axis.plot(values.mean(), place[n], "o", color=color, markersize=8, markeredgecolor="white", zorder=3)
            axis.annotate(form.format(values.mean()), (high, place[n]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
        _axis(axis, title)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_xlim(left=0)
        axis.set_yticks(list(place.values()), list(place))
        axis.margins(x=0.1)
    axes[0, 0].set_ylim(place["E1"] + 0.7, -1.1)
    for row in axes:
        for letter, label in BLOCKS:
            row[0].text(0.02, place[f"{letter}1"] - 0.62, label, transform=row[0].get_yaxis_transform(), fontsize=8.5, color=MUTED, va="center")
        row[0].text(0.02, place["E1"] - 0.62, "Constant prediction", transform=row[0].get_yaxis_transform(), fontsize=8.5, color=MUTED, va="center")
    handles = [plt.Line2D([], [], color=c, marker="o", markeredgecolor="white", markersize=8, linewidth=2, label=COST_LABEL[k]) for k, c in COST_COLOR.items()]
    handles.append(plt.Line2D([], [], color=BASELINE, marker="o", markeredgecolor="white", markersize=8, linewidth=2, label="baseline, w = 300"))
    figure.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False, fontsize=9)
    figure.supxlabel("Dot: mean over 100 scenarios.  Line: 95% CI (Wilson for the two percentages of episodes, bootstrap otherwise)", fontsize=8.5, color=MUTED)
    figure.savefig(HERE / "comparison.png", dpi=150)
    plt.close(figure)


def effects() -> None:
    with (HERE / "paired_comparisons.csv").open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["endpoint"] == "success"]
    titles = {"model": "Oracle − GP", "rollout": "per candidate − shared", "cost": "soft-penalty weight", "baseline": "each strategy − constant prediction"}
    figure, axes = plt.subplots(1, 4, figsize=(13.0, 4.6), layout="constrained", facecolor="white", sharex=True)
    for axis, (family, title) in zip(axes, titles.items()):
        block = [r for r in rows if r["family"] == family]
        for y, r in enumerate(block):
            low, mean, high = (100 * float(r[k]) for k in ("ci_low", "mean_diff", "ci_high"))
            strong = float(r["p_holm_family"]) < 0.05
            color = "#257de0" if strong else BASELINE
            axis.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round")
            axis.plot(mean, y, "o", color=color, markersize=8, markeredgecolor="white")
            axis.annotate(f"{mean:+.0f}", (mean, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=INK)
        axis.axvline(0.0, color=INK, linewidth=1, zorder=0)
        axis.set_yticks(range(len(block)), [f"{r['second']} − {r['first']}" for r in block])
        axis.set_ylim(len(block) - 0.5, -0.7)
        _axis(axis, title)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
    figure.supxlabel("Paired difference in success rate (percentage points, 95% bootstrap CI).  Blue: exact McNemar, Holm-adjusted p < 0.05 within the panel",
                     fontsize=8.5, color=MUTED)
    figure.savefig(HERE / "effects.png", dpi=150)
    plt.close(figure)


def interactions(episodes: dict) -> None:
    panels = (("success", "Success (%)", 100), ("first_lead_censored", "First lead, mean (s)", 1),
              ("no_feasible_decisions", "no_feasible decisions per episode", 1), ("contact_steps", "Contact steps per episode", 1))
    figure, axes = plt.subplots(len(panels), 3, figsize=(9.6, 10.6), layout="constrained", facecolor="white", sharex=True, sharey="row")
    for index, (row, (key, title, scale)) in enumerate(zip(axes, panels)):
        for axis, cost in zip(row, ca.COSTS):
            for shift, model in ((-0.03, "gp"), (0.03, "oracle")):
                names = [next(n for n, g in GROUPS.items() if (g.model, g.rollout, g.cost) == (model, r, cost)) for r in ROLLOUT_LABEL]
                values = [np.array([float(r[key]) for r in episodes[n]]) * scale for n in names]
                mean, ci = [v.mean() for v in values], np.array([gen.boot_ci(v) for v in values])
                x = np.arange(2) + shift
                for i in range(2):
                    axis.plot([x[i]] * 2, ci[i], color=MODEL_COLOR[model], linewidth=1.5, alpha=0.6)
                axis.plot(x, mean, color=MODEL_COLOR[model], linewidth=2, marker="o", markersize=8, markeredgecolor="white", label=MODEL_LABEL[model])
                for i, v in enumerate(mean):
                    axis.annotate(f"{v:.0f}" if scale == 100 else f"{v:.1f}", (x[i], v), xytext=(-8 if i == 0 else 8, 0), textcoords="offset points",
                                  ha="right" if i == 0 else "left", va="center", fontsize=8.5, color=INK)
            _axis(axis, COST_LABEL[cost] if index == 0 else "")
            axis.grid(axis="y", color=GRID, linewidth=0.8)
            axis.set_xlim(-0.4, 1.4)
            axis.set_xticks((0, 1), ROLLOUT_LABEL.values())
        row[0].set_ylabel(title, fontsize=9, color=MUTED)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False, fontsize=9)
    figure.supxlabel("Means over 100 scenarios, 95% bootstrap CI.  Parallel lines mean no interaction", fontsize=8.5, color=MUTED)
    figure.savefig(HERE / "interactions.png", dpi=150)
    plt.close(figure)


def no_feasible(summary: dict) -> None:
    place = _rows()
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), layout="constrained", facecolor="white", sharey=True)
    for axis, share in zip(axes, (False, True)):
        for n in NAMES:
            counts, left = summary["no_feasible"][n]["causes"], 0.0
            total = sum(counts.values())
            for cause in CAUSE_LABEL:
                width = counts[cause] / max(total, 1) * 100 if share else counts[cause]
                axis.barh(place[n], width, left=left, height=0.72, color=CAUSE_COLOR[cause], edgecolor="white", linewidth=1.5,
                          label=CAUSE_LABEL[cause] if n == "A1" else None)
                if (share and width >= 9) or (not share and width >= 14):
                    axis.text(left + width / 2, place[n], f"{width:.0f}", ha="center", va="center", fontsize=8,
                              color="white" if cause == "accepted" else INK)
                left += width
            if not share:
                axis.annotate(f"{total}", (left, place[n]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
        _axis(axis, "Share of runs (%)" if share else "no_feasible runs in 100 scenarios")
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_yticks(list(place.values()), list(place))
    axes[0].invert_yaxis()
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False, fontsize=9)
    figure.savefig(HERE / "no_feasible.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    data, table = json.loads((HERE / "summary.json").read_text(encoding="utf-8")), load_episodes()
    comparison(data, table)
    effects()
    interactions(table)
    no_feasible(data)
    if "--no-cases" not in sys.argv:
        from cases100 import main as draw_cases
        draw_cases()
