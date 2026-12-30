"""分支時間實驗的彙整與圖；由 evaluate.py analyze 呼叫。閉迴路指標、區段與結果分類沿用 V1 的 analysis.py。"""

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

import evaluate as ev

HERE = ev.HERE
_current = sys.modules["evaluate"]
sys.modules["evaluate"] = ev.v1            # V1 的 analysis.py 以 evaluate 為名匯入自己的腳本
try:
    an = ev._load_module("two_stage_analysis", ev.V1 / "analysis.py")
finally:
    sys.modules["evaluate"] = _current

DT, INTERVAL, T_HARD = 0.02, 0.06, 0.3
NAMES = ("original", "t0.1", "t0.2", "t0.3")
OUTCOMES = ("executed", "partial", "deferred", "dropped", "no_feasible")
median, share, is_b = an._median, an._share, an.is_b


def due_count(t_branch: float) -> int:
    """計畫開始減速後的第一次決策：0.1→0.12 s、0.2→0.24 s、0.3→0.30 s。"""
    return math.ceil(t_branch / INTERVAL - 1e-9)


def rows_of(item: dict, lead: float | None, t_branch: float) -> tuple[list[dict], list[dict]]:
    records, att, front = item["branch_records"], item["steps"]["att_v"], item["steps"]["front_v"]
    body, due, rows = item["steps"]["body"], due_count(t_branch), []
    for i, r in enumerate(records):
        if not r["gp"]:
            continue
        step, before = round(r["t"] / DT), lead is None or r["t"] < lead
        if step > 0 and abs(att[step - 1] - r["v"]) > 1e-4:
            raise RuntimeError(f"{item['episode']} t={r['t']}: step log and decision log disagree")
        pairs = list(zip(r["cands"], r["violations"]))
        late = [(c, v) for c, v in pairs if v[0] is not None and v[0] > t_branch + 1e-9]   # A 在 T_branch～T_hard 違反
        rescued = [c for c, v in late if v[2] and v[1] is None]
        a_ok = sum(v[0] is None for _, v in pairs)
        row = {"episode": item["episode"], "t": r["t"], "before_lead": before, "gap": r["gap"], "feasible": r["feasible"],
               "branch": r["branch"], "b_available": r["level_b"] is not None, "target_d": r["chosen"][0],
               "speed_limit": r["chosen"][1], "level": r["level"], "v_b": r["v_b"], "level_b": r["level_b"], "v": r["v"],
               "front_v": r["front_v"], "only_a": None if r["only_a"] is None else tuple(r["only_a"]),
               "change": ("no_feasible" if not r["feasible"] else "rescued_decision") if r["only_a"] is None else an.change_kind(r),
               "a_feasible_count": a_ok, "feasible_count": a_ok + len(rescued), "late_violations": len(late),
               "late_with_b": sum(v[2] for _, v in late), "rescued_candidates": len(rescued), "rescued_chosen": r["rescued"],
               "latest_violation_a": max((v[0] for _, v in pairs), default=None) if a_ok == 0 else None}
        if is_b(r):
            cand = next(c for c in r["cands"] if c[:2] == r["chosen"])
            later = records[i + due] if i + due < len(records) else None
            following = [an.sent_level(x) > r["level"] for x in records[i + 1:i + 17]]
            at = lambda seconds: att[step - 1 + round(seconds / DT)] if step - 1 + round(seconds / DT) < len(att) else None  # noqa: E731,B023
            row.update(cost_a=cand[3], cost_b=cand[4], soft_a=cand[5], soft_b=cand[6], outcome=an.outcome(r, later),
                       slowed_by_due=any(following[:due]), slowed_within_1s=any(following),
                       v_a_1s=r["speeds_a"][2], v_b_1s=r["speeds_b"][2], v_actual_1s=at(1.0), v_actual_05s=at(0.5),
                       no_feasible_within_03s=any(not x["feasible"] for x in records[i + 1:i + 6]),
                       # 第 k 筆逐步紀錄對應 t=(k+1)·dt：決策後的第一步是 body[step]
                       contact_now=bool(step > 0 and body[step - 1]), contact_within_05s=any(body[step:step + 25]))
        rows.append(row)
    runs = an.streaks(records)
    for run in runs:
        t = records[run["start"]]["t"]
        run.update(episode=item["episode"], t=t, before_lead=lead is None or t < lead)
    return rows, runs


def branch_summary(rows: list[dict], runs: list[dict], t_branch: float) -> dict:
    feasible = [r for r in rows if r["feasible"]]
    chosen = [r for r in feasible if r["branch"] == "B"]
    rescued = [r for r in chosen if r["rescued_chosen"]]
    due = [r for r in chosen if r["outcome"] in OUTCOMES]
    both = [r for r in chosen if not r["rescued_chosen"]]
    changed = [r for r in feasible if r["change"] != "same"]
    total = lambda key: int(sum(r[key] for r in rows))  # noqa: E731

    def outcomes(items):
        return {name: sum(r["outcome"] == name for r in items) for name in OUTCOMES}

    def speeds(items):
        items = [r for r in items if r["v_actual_1s"] is not None and r["v_a_1s"] - r["v_b_1s"] > 0.1]
        return {"n": len(items),
                "planned_drop_median": median([r["v_a_1s"] - r["v_b_1s"] for r in items]),
                "actual_drop_vs_a_median": median([r["v_a_1s"] - r["v_actual_1s"] for r in items]),
                "realized_share_median": median([(r["v_a_1s"] - r["v_actual_1s"]) / (r["v_a_1s"] - r["v_b_1s"]) for r in items]),
                "speed_change_0.5s_median": median([r["v_actual_05s"] - r["v"] for r in items]),
                "speed_change_1s_median": median([r["v_actual_1s"] - r["v"] for r in items])}

    kinds = ("other_side", "other_target_same_side", "faster_speed", "slower_speed", "rescued_decision")
    known, executed = len(due), sum(r["outcome"] == "executed" for r in due)
    return {
        "gp_decisions": len(rows), "chosen_b": len(chosen), "chosen_b_share_of_gp": share(len(chosen), len(rows)),
        "b_available": sum(r["b_available"] for r in feasible),
        "chosen_b_share_of_available": share(len(chosen), sum(r["b_available"] for r in feasible)),
        "changed": len(changed), "changed_share_of_gp": share(len(changed), len(rows)),
        "changed_kinds": {kind: sum(r["change"] == kind for r in changed) for kind in kinds},
        "rescue": {
            "late_violating_candidates": total("late_violations"), "late_with_b": total("late_with_b"),
            "rescued_candidates": total("rescued_candidates"),
            "rescued_share_of_late_with_b": share(total("rescued_candidates"), total("late_with_b")),
            "decisions_with_rescue": sum(r["rescued_candidates"] > 0 for r in rows),
            "rescued_chosen": len(rescued),
            "no_feasible_only_a": sum(r["a_feasible_count"] == 0 for r in rows),
            "no_feasible_avoided": sum(r["change"] == "rescued_decision" for r in rows),
            "no_feasible_remaining": sum(not r["feasible"] for r in rows),
            # 全部剔除的決策：A 最晚的違反時間；以及其中有 B 可嘗試、但 B 也全部違反者
            "no_feasible_latest_violation_median_s": median([r["latest_violation_a"] for r in rows if not r["feasible"]]),
            "no_feasible_with_b_tried": sum(not r["feasible"] and r["late_with_b"] > 0 for r in rows),
            "rescued_chosen_outcome": outcomes(rescued),
            "rescued_chosen_then_no_feasible_0.3s": sum(r["no_feasible_within_03s"] for r in rescued),
            "rescued_chosen_then_contact_0.5s": sum(r["contact_within_05s"] and not r["contact_now"] for r in rescued),
            "other_b_n": len(both),
            "other_b_then_no_feasible_0.3s": sum(r["no_feasible_within_03s"] for r in both),
            "other_b_then_contact_0.5s": sum(r["contact_within_05s"] and not r["contact_now"] for r in both)},
        "outcome_at_due": outcomes(due), "outcome_known": known, "executed_share": share(executed, known),
        "due_s": round(due_count(t_branch) * INTERVAL, 2),
        "slowed_by_due_share": share(sum(r["slowed_by_due"] for r in chosen), len(chosen)),
        "slowed_within_1s_share": share(sum(r["slowed_within_1s"] for r in chosen), len(chosen)),
        "speed": speeds(chosen), "speed_rescued": speeds(rescued),
        "gain_median": median([r["cost_a"] - r["cost_b"] for r in both]),
        "streaks": {"count": len(runs), "span_median_s": median([r["span_s"] for r in runs]),
                    "span_max_s": max([r["span_s"] for r in runs], default=None),
                    "past_due": sum(r["span_s"] >= due_count(t_branch) * INTERVAL - 1e-9 for r in runs)}}


def timing() -> dict:
    result = {}
    for name in NAMES:
        path = ev.TIMING / f"{name}.json"
        if path.exists():
            records = [r for r in json.loads(path.read_text(encoding="utf-8"))["branch_records"] if r["gp"]]
            result[name] = {"gp_decisions": len(records),
                            **{key: median([r[key] for r in records if key in r]) for key in (
                                "ms_total", "ms_rollout_a", "ms_branch_b", "branches")},
                            "ms_total_p90": round(float(np.percentile([r["ms_total"] for r in records], 90)), 1)}
    return result


def analyze() -> None:
    items = {"original": ev.load(ev.V1 / "runs" / "none"), **{f"t{t:g}": ev.load(ev.folder("decel", t)) for t in ev.TIMES}}
    if any(len(value) != 21 for value in items.values()):
        raise SystemExit({name: len(value) for name, value in items.items()})
    summary = {"paired_20": {}, "main_scene": {}, "paired": {}, "branch": {}, "timing_main_8s": timing()}
    metrics, table, all_rows = {}, [], []
    for name, runs in items.items():
        ms = {e: an.episode_metrics(item) for e, item in runs.items()}
        metrics[name] = {e: m for e, m in ms.items() if e != "main"}
        summary["paired_20"][name] = an.aggregate(metrics[name])
        summary["main_scene"][name] = {key: ms["main"][key] for key in (
            "success", "first_lead_s", "body_contact_steps", "contact_steps_side", "contact_steps_longitudinal",
            "side_switches_before_lead_total", "no_feasible", "slow_requests_before_lead", "decisions_before_lead")}
        table += [{"scope": "main_scene" if e == "main" else "paired_20", "strategy": name, "episode": e, **m}
                  for e, m in sorted(ms.items())]
        if name == "original":
            continue
        t_branch, rows, streaks = float(name[1:]), [], []
        for e, item in runs.items():
            a, b = rows_of(item, ms[e]["first_lead_s"], t_branch)
            rows, streaks = rows + a, streaks + b
        for scope, keep in (("before_lead", lambda r: r["episode"] != "main" and r["before_lead"]),
                            ("all", lambda r: r["episode"] != "main"), ("main_scene", lambda r: r["episode"] == "main")):
            summary["branch"].setdefault(scope, {})[name] = branch_summary(
                [r for r in rows if keep(r)], [r for r in streaks if keep(r)], t_branch)
        all_rows += [{"t_branch": t_branch, **r} for r in rows if r["branch"] == "B" or r["rescued_candidates"]]
    for first, second in (("original", "t0.1"), ("original", "t0.2"), ("original", "t0.3"), ("t0.3", "t0.1"), ("t0.3", "t0.2"),
                          ("t0.2", "t0.1")):
        summary["paired"][f"{second}_vs_{first}"] = an.paired(metrics[first], metrics[second])
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for path, data in (("per_episode.csv", table), ("branch_decisions.csv", all_rows)):
        with (HERE / path).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in data for key in row)))
            writer.writeheader()
            writer.writerows(data)
    plot_closed_loop(summary, metrics)
    plot_branches(summary)


# ---------- 圖 ----------

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LABELS = {"original": "no\nbranch", "t0.1": "0.1 s", "t0.2": "0.2 s", "t0.3": "0.3 s"}


def _axes(count: int, width: float, height: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, count, figsize=(width, height), layout="constrained", facecolor=SURFACE)
    for axis in axes:
        axis.set_facecolor(SURFACE)
        axis.grid(True, axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, labelsize=9, length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    return plt, figure, axes


def _bars(axis, names, values, title, color=BLUE, text=str, offset=0.0, width=0.6, label=None):
    x = np.arange(len(names)) + offset
    axis.bar(x, values, width=width, color=color, label=label)
    for px, value in zip(x, values):
        axis.annotate(text(value), (px, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=INK)
    axis.set_xticks(np.arange(len(names)), [LABELS[name] for name in names])
    axis.set_title(title, color=INK, fontsize=10, loc="left")
    axis.margins(y=0.15)


def plot_closed_loop(summary, metrics) -> None:
    """合計值；首次領先畫 20 場的分佈與中位數。"""
    plt, figure, axes = _axes(5, 14.5, 3.6)
    data = summary["paired_20"]
    for axis, key, title in ((axes[0], "success", "contact-free overtakes (of 20)"),
                             (axes[1], "body_contact_steps_total", "body contact steps"),
                             (axes[3], "side_switches_before_lead_total", "side switches before first lead"),
                             (axes[4], "no_feasible", "no_feasible decisions")):
        _bars(axis, NAMES, [data[name][key] for name in NAMES], title)
    rng = np.random.default_rng(0)
    for x, name in enumerate(NAMES):
        values = [21.0 if m["first_lead_s"] is None else m["first_lead_s"] for m in metrics[name].values()]
        axes[2].plot(x + rng.uniform(-0.13, 0.13, len(values)), values, "o", markersize=5, color=BLUE, alpha=0.45, markeredgewidth=0)
        axes[2].hlines(np.median(values), x - 0.28, x + 0.28, color=INK, linewidth=2)
        axes[2].annotate(f"{np.median(values):.2f}", (x + 0.28, np.median(values)), xytext=(0, 3),
                         textcoords="offset points", ha="right", fontsize=9, color=INK, fontweight="bold")
    axes[2].set_xticks(range(len(NAMES)), [LABELS[name] for name in NAMES])
    axes[2].set_xlim(-0.5, len(NAMES) - 0.1)
    axes[2].set_ylim(bottom=0)
    axes[2].set_title("first lead (s), line = median", color=INK, fontsize=10, loc="left")
    figure.supxlabel("branch time", color=MUTED, fontsize=9)
    figure.savefig(HERE / "closed_loop.png", dpi=150, facecolor=SURFACE)
    plt.close(figure)


def plot_branches(summary) -> None:
    plt, figure, axes = _axes(4, 14.5, 3.9)
    names, data = NAMES[1:], summary["branch"]["before_lead"]
    _bars(axes[0], names, [100 * data[n]["chosen_b_share_of_gp"] for n in names], "decelerate branch selected (% of GP decisions)",
          text=lambda v: f"{v:.1f}%")
    _bars(axes[1], names, [data[n]["rescue"]["rescued_candidates"] for n in names], "rescued candidates", color=BLUE,
          offset=-0.2, width=0.36, label="made feasible")
    _bars(axes[1], names, [data[n]["rescue"]["rescued_chosen"] for n in names], "rescued candidates", color=ORANGE,
          offset=0.2, width=0.36, label="and selected")
    axes[1].legend(frameon=False, fontsize=8, labelcolor=INK)
    _bars(axes[2], names, [100 * data[n]["executed_share"] for n in names], "slowed to planned level at the planned time",
          text=lambda v: f"{v:.0f}%")
    _bars(axes[3], names, [data[n]["speed"]["planned_drop_median"] for n in names], "speed below branch A at +1 s (m/s, median)",
          color=BLUE, offset=-0.2, width=0.36, label="planned", text=lambda v: f"{v:.2f}")
    _bars(axes[3], names, [data[n]["speed"]["actual_drop_vs_a_median"] for n in names],
          "speed below branch A at +1 s (m/s, median)", color=ORANGE, offset=0.2, width=0.36, label="actual",
          text=lambda v: f"{v:.2f}")
    axes[3].legend(frameon=False, fontsize=8, labelcolor=INK)
    axes[3].margins(y=0.3)
    figure.supxlabel("branch time", color=MUTED, fontsize=9)
    figure.savefig(HERE / "branches.png", dpi=150, facecolor=SURFACE)
    plt.close(figure)
