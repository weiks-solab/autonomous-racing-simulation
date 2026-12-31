"""2×2（GP／Oracle × 共用／逐條）的彙整，寫入 summary.json、per_episode.csv、contacts.json、switches.json、comparison.png（成因診斷見 mechanism.py）。

單場指標、成對比較與接觸分析沿用 2026-12-31_ellipse_size/summarize.py；未領先一律以 21 s 計。
交互作用為逐場的 (Oracle 逐條 − Oracle 共用) − (GP 逐條 − GP 共用)。
"""

import csv
import json

import numpy as np

import compare
from compare import GROUPS, HERE, MODELS, ROLLOUTS, SIZE, ev, sweep

import summarize as ell  # noqa: E402  （ellipse_size/summarize.py）

report = ell.report
AXES = sweep.SIZES[SIZE]
PAIRS = (("gp_shared", "gp_per_candidate"), ("oracle_shared", "oracle_per_candidate"),     # 逐條 − 共用
         ("gp_shared", "oracle_shared"), ("gp_per_candidate", "oracle_per_candidate"))     # Oracle − GP
KEYS = ("success", "body_contact_steps", "body_contact_events", "first_lead_censored", "side_switches_before_lead_total",
        "side_switches_per_s", "no_feasible", "no_feasible_before_lead", "slow_share", "slow_share_feasible")
QUICK = 0.5            # 換邊後在這段時間內又換回，視為快速來回，s


def common_lead(first: dict, second: dict) -> dict:
    """雙方皆成功的場次：首次領先中位數與逐場差值（second − first）。"""
    both = sorted(e for e in first if first[e]["success"] and second[e]["success"])
    a, b = (np.array([ms[e]["first_lead_s"] for e in both]) for ms in (first, second))
    diff = np.round(b - a, 9)
    earlier, later = int(np.sum(diff < 0)), int(np.sum(diff > 0))
    return {"episodes": len(both), "medians": [round(float(np.median(v)), 2) for v in (a, b)],
            "lower": earlier, "same": len(both) - earlier - later, "higher": later,
            "sign_test_p": ev.pc._sign_p(earlier, later), "median_diff": round(float(np.median(diff)), 3),
            "mean_diff": round(float(diff.mean()), 3), "mean_diff_ci": ev.gen.boot_ci(diff)}


def interaction(ms: dict) -> dict:
    result = {}
    for key in KEYS:
        value = {g: np.array([float(ms[g][e][key]) for e in sorted(ms[g])]) for g in GROUPS}
        gain = {m: value[f"{m}_per_candidate"] - value[f"{m}_shared"] for m in MODELS}
        diff = np.round(gain["oracle"] - gain["gp"], 9)
        lower, higher = int(np.sum(diff < 0)), int(np.sum(diff > 0))
        result[key] = {"gp_effect_mean": round(float(gain["gp"].mean()), 3),
                       "oracle_effect_mean": round(float(gain["oracle"].mean()), 3),
                       "lower": lower, "same": len(diff) - lower - higher, "higher": higher,
                       "sign_test_p": ev.pc._sign_p(lower, higher), "median_diff": round(float(np.median(diff)), 3),
                       "mean_diff": round(float(diff.mean()), 3), "mean_diff_ci": ev.gen.boot_ci(diff)}
    return result


# ---------- 換邊分析 ----------

def _key(target_d: float, speed_limit: float | None) -> tuple:
    """候選表只存到小數 5 位，查找時用相同精度。"""
    return round(target_d, 5), None if speed_limit is None else round(speed_limit, 5)


def _rows(decision: dict) -> dict[tuple, dict]:
    """候選 → 成本組成；既有共用推演結果沒有前車進度欄，成本差只含自車進度與軟懲罰。"""
    if "all_candidates" in decision:
        return {_key(r[0], r[1]): {"total": r[3], "soft": r[4], "front": r[6], "violation": r[2]}
                for r in decision["all_candidates"]}
    return {_key(c[0], c[1]): {"total": c[2], "soft": c[4], "front": 0.0, "violation": None} for c in decision["candidates"]}


def switches(item: dict, lead: float | None) -> list[dict]:
    """首次領先前每次換邊：原因，以及原側同速度候選比選中候選多出的成本（正值為選中較好）。"""
    before = [d for d in item["decisions"] if lead is None or d["t"] < lead]
    weight, events = item["settings"]["attacker"]["progress_weight"], []
    side = ev.gen.ev._side
    for previous, current in zip(before, before[1:]):
        a, b = previous["target_d"], current["target_d"]
        if a == b or side(a) * side(b) >= 0:
            continue
        rows = _rows(current)
        new, old = rows.get(_key(b, current["speed_limit"])), rows.get(_key(a, current["speed_limit"]))
        event = {"t": current["t"], "from": a, "to": b, "speed_limit": current["speed_limit"],
                 "center_gap": current.get("center_gap"), "front_d": current.get("front_d")}
        if new is None or new["total"] is None:
            event["kind"] = "all_rejected"
        elif old is None or old["total"] is None:
            event["kind"] = "old_rejected"
        else:
            total = old["total"] - new["total"]
            front, soft = weight * (old["front"] - new["front"]), old["soft"] - new["soft"]
            event.update(kind="cost", cost_gap=round(total, 4), front_term=round(front, 4), soft_term=round(soft, 4),
                         own_term=round(total - front - soft, 4))
        events.append(event)
    for first, second in zip(events, events[1:]):
        first["reversed_after_s"] = round(second["t"] - first["t"], 2)
    return events


def switch_summary(events: dict[str, list[dict]]) -> dict:
    every = [e for items in events.values() for e in items]
    cost = [e for e in every if e["kind"] == "cost"]
    middle = lambda key: None if not cost else round(float(np.median([e[key] for e in cost])), 3)  # noqa: E731
    return {"switches": len(every), **{k: sum(e["kind"] == k for e in every) for k in ("all_rejected", "old_rejected", "cost")},
            "reversed_within_0.5s": sum(e.get("reversed_after_s", 99.0) <= QUICK for e in every),
            "cost_gap_median": middle("cost_gap"),
            "cost_gap_below_0.5": sum(e["cost_gap"] < 0.5 for e in cost),
            # 去掉該項後原側候選不再較差 → 這次換邊由該項決定。
            "decided_by_front_term": sum(e["cost_gap"] - e["front_term"] <= 0.0 for e in cost),
            "decided_by_soft_term": sum(e["cost_gap"] - e["soft_term"] <= 0.0 for e in cost)}


# ---------- 輸出 ----------

def timing() -> dict:
    result = {}
    for group in GROUPS:
        path = compare.TIMING / f"{group}.json"
        if path.exists():
            used = [d["ms"] for d in json.loads(path.read_text(encoding="utf-8"))["decisions"] if d["model_used"]]
            result[group] = {"decisions": len(used), "median_ms": round(float(np.median(used)), 1),
                             "p90_ms": round(float(np.percentile(used, 90)), 1), "max_ms": max(used)}
    return result


def plot(totals: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    panels = (("success", "Contact-free overtakes (of 20)", 1, "{:.0f}"), ("contact_steps", "Body contact steps", 1, "{:.0f}"),
              ("first_lead_censored_median_s", "First lead, median (s; no lead = 21)", 1, "{:.2f}"),
              ("side_switches_per_s", "Side switches per s before first lead", 1, "{:.2f}"),
              ("no_feasible", "no_feasible decisions", 1, "{:.0f}"),
              ("slow_request_share_before_lead", "Slow-down requests (% of decisions)", 100, "{:.1f}"))
    figure, axes = plt.subplots(2, 3, figsize=(11.0, 6.0), layout="constrained", facecolor="white")
    for axis, (key, title, scale, form) in zip(axes.flat, panels):
        values = {m: [totals[f"{m}_{r}"][key] * scale for r in ROLLOUTS] for m in MODELS}
        top = max(max(v) for v in values.values()) or 1
        for model, other in (MODELS, MODELS[::-1]):
            axis.plot((0, 1), values[model], color=report.COLORS[model], linewidth=2, marker="o", markersize=8,
                      markeredgecolor="white", label=ell.LABELS[model], zorder=3)
            for i, value in enumerate(values[model]):
                above = value > values[other][i] or (value == values[other][i] and model == "gp")
                axis.annotate(form.format(value), (i, value), xytext=(0, 8 if above else -16),
                              textcoords="offset points", ha="center", fontsize=8, color=ink)
        axis.set_ylim(-0.2 * top, 1.18 * top)
        axis.set_yticks([t for t in axis.get_yticks() if 0 <= t <= 1.18 * top])
        axis.set_xlim(-0.35, 1.35)
        axis.set_xticks((0, 1), ("shared", "per candidate"), fontsize=9, color=ink)
        axis.set_title(title, loc="left", fontsize=10, color=ink)
        axis.grid(axis="y", color=grid, linewidth=0.8)
        axis.tick_params(axis="y", colors=muted, labelsize=8)
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower left")
    figure.supxlabel("Opponent rollout", fontsize=9, color=muted)
    figure.savefig(HERE / "comparison.png", dpi=150)


def analyze() -> None:
    runs = {group: compare.load(group) for group in GROUPS}
    everything = {g: {e: ell.metrics(item) for e, item in items.items()} for g, items in runs.items()}
    twenty = {g: {e: m for e, m in ms.items() if e != "main"} for g, ms in everything.items()}
    if any(len(ms) != 20 for ms in twenty.values()):
        raise RuntimeError({g: len(ms) for g, ms in twenty.items()})
    totals = {g: ell.aggregate(ms) for g, ms in twenty.items()}
    events = {g: {e: switches(item, everything[g][e]["first_lead_s"]) for e, item in runs[g].items()} for g in GROUPS}
    for g in GROUPS:                                       # 換邊數須與既有指標一致
        for e in runs[g]:
            if len(events[g][e]) != everything[g][e]["side_switches_before_lead_total"]:
                raise RuntimeError(f"{g}/{e}: side switch counts differ")
    every_win = sorted(e for e in twenty["gp_shared"] if all(twenty[g][e]["success"] for g in GROUPS))
    summary = {"groups_20": totals, "comparisons": {f"{b}_vs_{a}": ell.paired(twenty[a], twenty[b]) for a, b in PAIRS},
               "first_lead_both_success": {f"{b}_vs_{a}": common_lead(twenty[a], twenty[b]) for a, b in PAIRS},
               "first_lead_all_success": {"episodes": every_win, "medians": {
                   g: round(float(np.median([twenty[g][e]["first_lead_s"] for e in every_win])), 2) for g in GROUPS}},
               "interaction": interaction(twenty),
               "switches_20": {g: switch_summary({e: v for e, v in events[g].items() if e != "main"}) for g in GROUPS},
               "main_scene": {g: ell.aggregate({"main": ms["main"]}) for g, ms in everything.items()},
               "timing_main_12s": timing()}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (HERE / "switches.json").write_text(json.dumps(events, indent=0) + "\n", encoding="utf-8")
    contacts = {g: [c for item in items.values() for c in ell.contact_events(item, AXES)] for g, items in runs.items()}
    (HERE / "contacts.json").write_text(json.dumps(contacts, indent=1) + "\n", encoding="utf-8")
    keys = ("success", "first_lead_s", "body_contact_steps", "body_contact_events", "side_switches_before_lead_total",
            "side_switches_per_s", *(f"side_switches_before_lead_{name}" for name in report.SWITCHES),
            "side_switches_same_speed_penalized_before_lead", "no_feasible", "no_feasible_before_lead",
            "decisions_before_lead", "slow_requests_before_lead", "slow_feasible")
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("episode", "model", "rollout", *keys))
        for episode in sorted(runs["gp_shared"]):
            for g in GROUPS:
                writer.writerow((episode, *compare.split(g), *(
                    round(v, 4) if isinstance(v, float) else v for v in (everything[g][episode][k] for k in keys))))
    plot(totals)


if __name__ == "__main__":
    analyze()
