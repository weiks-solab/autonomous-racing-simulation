"""V1 的圖：逐組對照（paired.png）、預計減速的後續（follow_through.png）、連續往後推的案例（case_*.png）。"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402

import evaluate as ev  # noqa: E402

HERE = ev.HERE
SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # 參考色票前三槽，依固定順序；原版藍、V1 橘
SECONDS = 21.0


def _style(axis, title: str) -> None:
    axis.set_facecolor(SURFACE)
    axis.set_title(title, color=INK, fontsize=10, loc="left")
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, labelsize=8, length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)


def paired(metrics: dict) -> None:
    """每列一場：原版（空心藍）與 V1（實心橘）；相同時兩點重疊。"""
    episodes = sorted(metrics["original"])
    panels = (("first_lead_s", "first lead (s)"), ("body_contact_steps", "body contact steps (0.02 s each)"),
              ("side_switches_before_lead_total", "side switches before first lead"), ("no_feasible", "no_feasible decisions"))
    figure, axes = plt.subplots(1, 4, figsize=(12.5, 5.4), sharey=True, layout="constrained", facecolor=SURFACE)
    y = np.arange(len(episodes))
    for axis, (key, title) in zip(axes, panels):
        _style(axis, title)
        values = {name: [SECONDS if metrics[name][e][key] is None else metrics[name][e][key] for e in episodes]
                  for name in ("original", "v1")}
        axis.hlines(y, values["original"], values["v1"], color="#b8b8b8", linewidth=2, zorder=2)
        axis.plot(values["original"], y, "o", markersize=9, markerfacecolor=SURFACE, markeredgecolor=BLUE,
                  markeredgewidth=2, linestyle="none", label="original (A only)", zorder=3)
        axis.plot(values["v1"], y, "o", markersize=6, color=ORANGE, linestyle="none", label="V1 (A or decelerate after 0.3 s)", zorder=4)
        axis.set_xlim(left=0 if key == "first_lead_s" else -0.6)
        if key != "first_lead_s":
            axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    axes[0].set_yticks(y, episodes)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    figure.savefig(HERE / "paired.png", dpi=150, facecolor=SURFACE)
    plt.close(figure)


def follow_through(summary: dict, runs: list[dict]) -> None:
    branch = summary["branch"]["paired_20_before_lead"]
    labels = {"executed": "slowed to planned level", "partial": "slowed, less than planned", "deferred": "still plans to slow later",
              "dropped": "not slowing, no such plan", "no_feasible": "no feasible candidate"}
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained", facecolor=SURFACE)
    _style(left, f"what was sent at the planned time (+0.3 s), {branch['outcome_known']} plans")
    counts = [branch["outcome_at_0.3s"][name] for name in labels]
    bars = left.barh(list(labels.values()), counts, height=0.62, color=BLUE)
    for bar, value in zip(bars, counts):
        left.annotate(f"{value} ({value / max(branch['outcome_known'], 1):.0%})", (value, bar.get_y() + bar.get_height() / 2),
                      xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    left.invert_yaxis()
    left.grid(False, axis="y")
    left.set_xlim(0, max(counts) * 1.25)
    left.set_xlabel("decisions that selected the decelerate branch", color=MUTED, fontsize=9)
    left.tick_params(axis="y", labelcolor=INK, labelsize=9)
    spans = [run["span_s"] for run in runs if run["episode"] != "main" and run["before_lead"]]
    _style(right, f"how long the plan was repeated without slowing, {len(spans)} streaks")
    edges = np.arange(-0.03, max(spans) + 0.06 + 1e-9, 0.06)
    right.hist(spans, bins=edges, color=BLUE, rwidth=0.85)
    right.axvline(0.27, color=INK, linewidth=1.2, linestyle="--")
    right.annotate("planned slow-down time\nof the first plan has passed", (0.27, right.get_ylim()[1] * 0.92), xytext=(-6, 0),
                   textcoords="offset points", va="top", ha="right", fontsize=9, color=INK)
    right.set_xticks(np.arange(0.0, max(spans) + 1e-9, 0.06))
    right.grid(False, axis="x")
    right.set_xlabel("time from first to last consecutive selection (s)", color=MUTED, fontsize=9)
    right.yaxis.set_major_locator(MaxNLocator(integer=True))
    figure.savefig(HERE / "follow_through.png", dpi=150, facecolor=SURFACE)
    plt.close(figure)


def case(item: dict, run: dict, name: str) -> None:
    """一段連續選 B：實際車速、每次決策送出的速度要求與「0.3 s 後」計畫的速度要求。"""
    records = item["branch_records"]
    t0, t1 = run["t"] - 0.6, run["t"] + run["span_s"] + 1.2
    window = [r for r in records if t0 <= r["t"] <= t1]
    steps = np.arange(len(item["steps"]["att_v"]))
    times = (steps + 1) * 0.02
    keep = (times >= t0) & (times <= t1)
    cruise = item["attacker_speed"]
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(9.5, 5.2), sharex=True, height_ratios=(2.2, 1), layout="constrained",
                                         facecolor=SURFACE)
    _style(top, f"{item['episode']}: speed (m/s)")
    top.plot(times[keep], np.array(item["steps"]["att_v"])[keep], color=BLUE, linewidth=2, label="attacker speed")
    top.plot(times[keep], np.array(item["steps"]["front_v"])[keep], color=MUTED, linewidth=1.5, linestyle="--", label="front car speed")
    sent = [(r["t"], cruise if r["chosen"][1] is None else r["chosen"][1]) for r in window]
    top.step(*zip(*sent), where="post", color=ORANGE, linewidth=2, label="speed request sent")
    plans = [(r["t"] + 0.3, r["v_b"]) for r in window if r["gp"] and r["feasible"] and r["branch"] == "B"]
    if plans:
        top.plot(*zip(*plans), "v", color=AQUA, markersize=7, linestyle="none", markeredgecolor=SURFACE,
                 label="planned request, drawn at its planned time")
    top.legend(frameon=False, fontsize=8, labelcolor=INK, loc="best")
    _style(bottom, "gap to front car (m, rear axle)")
    gaps = np.array(item["relative_gap"])
    at = np.arange(len(gaps)) * 0.02
    keep = (at >= t0) & (at <= t1)
    bottom.plot(at[keep], gaps[keep], color=BLUE, linewidth=2)
    touching = times[np.array(item["steps"]["body"], dtype=bool) & (times >= t0) & (times <= t1)]
    if len(touching):
        for axis in (top, bottom):
            axis.axvspan(touching[0] - 0.02, touching[-1], color="#d0d0d0", alpha=0.6, linewidth=0, zorder=0)
        bottom.annotate("body contact", (touching[-1], bottom.get_ylim()[1]), xytext=(5, -4), textcoords="offset points",
                        va="top", fontsize=9, color=INK)
    bottom.set_xlabel("time (s)", color=MUTED, fontsize=9)
    figure.savefig(HERE / name, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def plot_all(summary, metrics, items, rows, runs) -> None:
    paired(metrics)
    follow_through(summary, runs)
    longest = max((run for run in runs if run["before_lead"] and run["episode"] != "main"), key=lambda run: run["span_s"])
    case(items["v1"][longest["episode"]], longest, "case_longest_streak.png")
