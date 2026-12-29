"""no_feasible／接觸分析的圖：靜態 PNG；共用＝藍、逐條＝橘、定速＝灰（dataviz 參考色票）。"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#257de0", "#f47230", "#666666", "#1a1a1a", "#666666", "#e6e6e6"
COLORS = {"relative": GRAY, "shared": BLUE, "per_candidate": ORANGE}
LABELS = {"relative": "constant-speed", "shared": "GP shared rollout", "per_candidate": "GP per-candidate rollout"}
INTERVAL = 0.06


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax, grid="y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def aligned_contact(runs, plt) -> None:
    """各場第一次車身接觸前後，決策為 no_feasible 的比例（0.06 s 一格）。"""
    edges = np.arange(-2.0, 1.0 + 1e-9, INTERVAL)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, side in zip(axes, (True, False)):
        for family in COLORS:
            hits, totals, n = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1), 0
            for run in runs.values():
                if run.family != family or not run.events or run.events[0]["side"] != side:
                    continue
                n += 1
                rel = run.t - run.events[0]["onset"]
                index = np.digitize(rel, edges) - 1
                ok = (index >= 0) & (index < len(edges) - 1)
                np.add.at(totals, index[ok], 1)
                np.add.at(hits, index[ok], run.nf[ok].astype(float))
            share = np.where(totals > 0, hits / np.maximum(totals, 1), np.nan)
            ax.plot(edges[:-1] + INTERVAL / 2, share * 100, color=COLORS[family], linewidth=2,
                    label=f"{LABELS[family]} (n={n})")
        ax.axvline(0.0, color=GRAY, linewidth=1, linestyle="--")
        ax.text(0.0, 1.0, " first contact", transform=ax.get_xaxis_transform(), color=MUTED, fontsize=8,
                va="bottom")
        _style(ax)
        ax.set_title("side contact" if side else "front/rear contact", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("time relative to the episode's first body contact (s)", color=MUTED)
    axes[0].set_ylabel("decisions that are no_feasible (%)", color=MUTED)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("no_feasible decisions around the first body contact (100 episodes x 9 strategies)", x=0.01,
                 ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(HERE / "aligned_contact.png", dpi=150)
    plt.close(fig)


def hazard(summary, plt) -> None:
    table = summary["hazard_before_first_contact"]
    bins = list(table["shared"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, w in zip(axes, ("0.3", "1")):
        width = 0.26
        for j, family in enumerate(COLORS):
            values = [(table[family][b][f"contact_within_{w}s"] or 0.0) * 100 for b in bins]
            pos = np.arange(len(bins)) + (j - 1) * width
            ax.bar(pos, values, width * 0.92, color=COLORS[family], label=LABELS[family])
            for p, v, b in zip(pos, values, bins):
                ax.text(p, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(np.arange(len(bins)), [f"{b}\nfeasible" for b in bins])
        _style(ax)
        ax.set_title(f"body contact starts within {w} s", loc="left", fontsize=10, color=INK)
    axes[0].set_ylabel("decisions followed by a contact onset (%)", color=MUTED)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Contact onset after a decision, by the number of feasible candidates "
                 "(decisions before the episode's first contact)", x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(HERE / "hazard.png", dpi=150)
    plt.close(fig)


def formation(first_rows, plt) -> None:
    """首次 no_feasible（首次接觸前）前 1 s：中位數與四分位帶。"""
    keys = (("feasible", "feasible candidates"), ("abs_lateral", "|lateral offset| to front car (m)"),
            ("gap", "longitudinal gap, front s - rear s (m)"), ("rho", "ellipse distance rho (<1: inside)"),
            ("speed_diff", "speed difference, rear - front (m/s)"))
    fig, axes = plt.subplots(1, 5, figsize=(19, 3.9))
    for ax, (key, label) in zip(axes, keys):
        for family in COLORS:
            rows = [r for r in first_rows if r["family"] == family and r["pre_contact"] and r[key] is not None]
            offsets = sorted({r["offset_s"] for r in rows})
            if not offsets:
                continue
            q = np.array([np.percentile([r[key] for r in rows if r["offset_s"] == o], [25, 50, 75]) for o in offsets])
            n = len({(r["strategy"], r["episode"]) for r in rows})
            ax.fill_between(offsets, q[:, 0], q[:, 2], color=COLORS[family], alpha=0.15, linewidth=0)
            ax.plot(offsets, q[:, 1], color=COLORS[family], linewidth=2, label=f"{LABELS[family]} (n={n})")
        _style(ax)
        ax.set_title(label, loc="left", fontsize=9, color=INK)
        ax.set_xlabel("time before first no_feasible (s)", color=MUTED, fontsize=9)
    axes[2].axhline(0.6, color=GRAY, linewidth=1, linestyle=":")
    axes[2].text(-1.0, 0.6, "alongside (<0.6 m)", color=MUTED, fontsize=7, va="bottom")
    axes[3].axhline(1.0, color=GRAY, linewidth=1, linestyle=":")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("The second before the first no_feasible (first no_feasible before any contact; "
                 "median and interquartile band)", x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(HERE / "formation.png", dpi=150)
    plt.close(fig)


def case(runs, row, plt) -> str:
    setting, episode = row["setting"], row["episode"]
    pair = (("shared", runs[(f"shared_{setting}", episode)]), ("per_candidate", runs[(f"own_{setting}", episode)]))
    div = row["divergence_t"]
    contacts = [r.first_contact for _, r in pair if r.first_contact is not None]
    start = max(0.0, (div or 0.0) - 1.5)
    end = min(21.0, max([start + 6.0, *(c + 2.5 for c in contacts)]))
    fig, axes = plt.subplots(4, 1, figsize=(11, 8.6), sharex=True)
    for family, run in pair:
        color = COLORS[family]
        j = np.arange(len(run.gaps))
        time = j * 0.02
        mask = (time >= start) & (time <= end)
        axes[0].plot(time[mask], run.gaps[mask], color=color, linewidth=1.8,
                     label=f"{LABELS[family]} ({'success' if row[f'{family}_success'] else 'fail'}, "
                           f"{run.body_steps} contact steps)")
        if run.detail is not None:
            att = np.concatenate([[run.detail["att_d"][0]], run.detail["att_d"]])
            lateral = att - run.front_d[: len(att)]
            axes[1].plot(time[mask], lateral[mask], color=color, linewidth=1.8)
        m = (run.t >= start) & (run.t <= end)
        axes[2].step(run.t[m], run.count[m], where="post", color=color, linewidth=1.6)
        axes[3].step(run.t[m], [d["target_d"] for d, k in zip(run.decisions, m) if k], where="post", color=color,
                     linewidth=1.6)
        nf_t = run.t[m & run.nf]
        axes[2].scatter(nf_t, np.zeros(len(nf_t)) - (0.6 if family == "shared" else 1.6), marker="|", s=60,
                        color=color)
        for event in run.events:
            if event["onset"] <= end and event["end"] >= start:
                for ax in axes:
                    ax.axvspan(event["onset"], event["end"] + 0.02, color=color, alpha=0.18, linewidth=0)
    state = row.get("state_divergence_t")
    for ax in axes:
        if div is not None:
            ax.axvline(div, color=GRAY, linewidth=1, linestyle="--")
        if state is not None:
            ax.axvline(state, color=GRAY, linewidth=1.2, linestyle=":")
        _style(ax, grid="both")
    axes[0].axhline(0.6, color=GRAY, linewidth=0.8, linestyle=":")
    axes[0].axhline(-0.6, color=GRAY, linewidth=0.8, linestyle=":")
    axes[1].axhline(0.0, color=GRAY, linewidth=0.8, linestyle=":")
    axes[0].set_ylabel("gap (m)\nfront s - rear s", color=MUTED, fontsize=9)
    axes[1].set_ylabel("lateral (m)\nrear d - front d", color=MUTED, fontsize=9)
    axes[2].set_ylabel("feasible\ncandidates", color=MUTED, fontsize=9)
    axes[3].set_ylabel("chosen\ntarget d (m)", color=MUTED, fontsize=9)
    axes[3].set_xlabel("time (s)", color=MUTED)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    if div is not None:
        axes[0].text(div, 1.0, " first different decision (dashed)", transform=axes[0].get_xaxis_transform(),
                     color=MUTED, fontsize=8, va="bottom")
    if state is not None:
        axes[1].text(state, 1.0, " states differ by >0.1 m (dotted)", transform=axes[1].get_xaxis_transform(),
                     color=MUTED, fontsize=8, va="bottom")
    axes[2].text(0.005, 0.04, "ticks below 0: no_feasible decisions; shaded spans: body contact",
                 transform=axes[2].transAxes, color=MUTED, fontsize=7.5)
    fig.suptitle(f"{episode}, staged avoidance {setting.replace('h0.3_', '0.3 s ')}: shared vs per-candidate rollout",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    name = f"case_{setting}_{episode}.png"
    fig.savefig(HERE / name, dpi=130)
    plt.close(fig)
    return name


def make_all(runs, summary, events, first_rows, cases) -> None:
    plt = _plt()
    aligned_contact(runs, plt)
    hazard(summary, plt)
    formation(first_rows, plt)
    for row in cases:
        case(runs, row, plt)
