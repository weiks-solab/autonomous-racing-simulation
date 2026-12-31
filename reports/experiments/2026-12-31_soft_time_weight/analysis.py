"""時間加權軟懲罰的彙整、影子評估與個案時間序列。

寫入 summary.json、per_episode.csv、contacts.json、cases.json、weights.png、comparison.png、cases.png。
單場指標與成對比較沿用 rollout_2x2/results.py 與 ellipse_size/summarize.py；未領先一律以 21 s 計，比較對象都是 r=1。
"""

import csv
import json

import numpy as np

import weighting
from weighting import HERE, NAMES, RATIO_OF, RATIOS, compare, ev, main, soft_time_weights

import results  # noqa: E402  （rollout_2x2/results.py）
from strategy.bicycle_prediction import rollout_times  # noqa: E402

ell, report, AXES = results.ell, results.report, results.AXES
BASE, INTERVAL, DT = "r1", ev.gen.INTERVAL, report.DT
COST = {name: weighting.SOFT_FIELDS.index(f"cost_{name}") for name in NAMES}
WINDOW = 1.2       # 每段 no_feasible 之前往回追蹤的時間，s
COLORS = ("#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b")   # 單一色相由淺到深，對應 r 由小到大


def metrics(item: dict) -> dict:
    m = ell.metrics(item)
    m["no_feasible_runs_before_lead"] = len(onsets(item, m["first_lead_s"]))
    return m


def before_lead(item: dict, lead: float | None) -> list[dict]:
    return [d for d in item["decisions"] if lead is None or d["t"] < lead]


def key_of(decision: dict) -> tuple:
    return results._key(decision["target_d"], decision["speed_limit"])


def candidates(decision: dict) -> dict[tuple, dict]:
    """候選 → 總成本、軟懲罰、違反時間、首次侵入時間、最大侵入，以及各 r 下的總成本。"""
    table = {}
    for row, soft in zip(decision["all_candidates"], decision["soft"]):
        entry = {"violation": row[2], "total": row[3], "soft": row[4], "own": row[5], "front": row[6]}
        if soft is not None:
            entry.update(first=soft[0], depth=soft[1], deepest=soft[2],
                         **{f"total_{n}": row[3] - row[4] + soft[COST[n]] for n in NAMES})
        table[results._key(row[0], row[1])] = entry
    return table


def onsets(item: dict, lead: float | None) -> list[int]:
    """首次領先前每段連續 no_feasible 的第一個決策索引。"""
    flags = ["no_feasible" in d["mode"] for d in before_lead(item, lead)]
    return [i for i, flag in enumerate(flags) if flag and (i == 0 or not flags[i - 1])]


# ---------- 接受的風險與影子評估 ----------

def risk(items: dict[str, dict], ms: dict[str, dict]) -> dict:
    """首次領先前：選中候選帶有的侵入，以及 no_feasible 前的預警時間。"""
    chosen, warnings, unwarned, decisions = [], [], 0, 0
    for episode, item in items.items():
        before = before_lead(item, ms[episode]["first_lead_s"])
        decisions += len(before)
        rows = [None if "no_feasible" in d["mode"] else candidates(d)[key_of(d)] for d in before]
        chosen += [r for r in rows if r is not None and r["first"] is not None]
        for i in onsets(item, ms[episode]["first_lead_s"]):
            count = 0
            while i - count - 1 >= 0 and rows[i - count - 1] is not None and rows[i - count - 1]["first"] is not None:
                count += 1
            warnings.append(round(count * INTERVAL, 2))
            unwarned += count == 0
    near = [r for r in chosen if r["first"] <= 0.5]
    return {"decisions": decisions, "chosen_with_intrusion_share": round(len(chosen) / decisions, 4),
            "chosen_first_time_median_s": None if not chosen else round(float(np.median([r["first"] for r in chosen])), 3),
            "chosen_depth_median": None if not chosen else round(float(np.median([r["depth"] for r in chosen])), 4),
            "chosen_depth_above_0.1_share": round(sum(r["depth"] > 0.1 for r in chosen) / decisions, 4),
            "chosen_intrusion_within_0.5s_share": round(len(near) / decisions, 4),
            "no_feasible_runs": len(warnings), "no_feasible_runs_without_warning": unwarned,
            "warning_s": sorted(warnings)}


def shadow(items: dict[str, dict], ms: dict[str, dict]) -> dict:
    """在 r=1 閉迴路的同一批狀態下，只換 r 會改選哪一條（單步，不影響後續）。"""
    result = {}
    for name in NAMES[1:]:
        changed = total = slower = side = riskier = safer = 0
        for episode, item in items.items():
            for d in before_lead(item, ms[episode]["first_lead_s"]):
                if "no_feasible" in d["mode"]:
                    continue
                table = {k: v for k, v in candidates(d).items() if v["total"] is not None}
                old = key_of(d)
                new = min(table, key=lambda k: table[k][f"total_{name}"])
                total += 1
                if table[new][f"total_{name}"] >= table[old][f"total_{name}"] - 1e-9:
                    continue
                changed += 1
                slower += new[1] is not None and (old[1] is None or new[1] < old[1])
                side += new[0] * old[0] < 0
                a, b = (table[k]["depth"] or 0.0 for k in (old, new))
                riskier, safer = riskier + (b > a), safer + (b < a)
        result[name] = {"decisions": total, "changed": changed, "changed_share": round(changed / total, 4),
                        "to_slower": slower, "to_other_side": side, "to_deeper_intrusion": riskier,
                        "to_shallower_intrusion": safer}
    return result


def divergence(runs: dict) -> dict:
    """各場第一次與 r=1 選擇不同的決策：在此之前兩場狀態完全相同，因此是閉迴路中 r 的直接作用。"""
    result = {}
    for name in NAMES[1:]:
        events = []
        for episode, base in runs[BASE].items():
            for a, b in zip(base["decisions"], runs[name][episode]["decisions"]):
                if key_of(a) != key_of(b):
                    table = candidates(b)
                    old, new = table[key_of(a)], table[key_of(b)]
                    events.append({"episode": episode, "t": b["t"], "center_gap": b["center_gap"],
                                   "r1_choice": key_of(a), "choice": key_of(b), "r1_depth": old.get("depth"),
                                   "depth": new.get("depth"), "first_intrusion_in_s": new.get("first")})
                    break
        depth = [(e["r1_depth"] or 0.0, e["depth"] or 0.0) for e in events]
        result[name] = {"diverged": len(events), "deeper": sum(b > a for a, b in depth),
                        "shallower": sum(b < a for a, b in depth), "events": events}
    return result


def effective_weight(items: dict[str, dict], ms: dict[str, dict]) -> dict:
    """在 r=1 的狀態下，選中候選的軟懲罰換成各 r 後的倍率（只計軟懲罰 > 0.001 的決策）。"""
    chosen = [candidates(d)[key_of(d)] for e, item in items.items() for d in before_lead(item, ms[e]["first_lead_s"])
              if "no_feasible" not in d["mode"]]
    chosen = [c for c in chosen if c["soft"] > 1e-3]
    result = {}
    for name in NAMES[1:]:
        factor = np.array([(c[f"total_{name}"] - c["total"] + c["soft"]) / c["soft"] for c in chosen])
        result[name] = {"decisions": len(factor), "median": round(float(np.median(factor)), 3),
                        "above_1_share": round(float(np.mean(factor > 1.0)), 3)}
    return result


def accepted_risks(items: dict[str, dict], ms: dict[str, dict], minimum: float = 0.3) -> dict:
    """選中候選連續帶侵入達 minimum 秒的區段如何結束：無可行候選、改變選擇而避開，或選擇不變但侵入消失。"""
    ends = []
    for episode, item in items.items():
        before = before_lead(item, ms[episode]["first_lead_s"])
        rows = [None if "no_feasible" in d["mode"] else candidates(d)[key_of(d)] for d in before]
        start = None
        for i, d in enumerate(before):
            risky = rows[i] is not None and rows[i]["first"] is not None
            if risky and start is None:
                start = i
            if not risky and start is not None:
                if (i - start) * INTERVAL >= minimum - 1e-9:
                    kind = ("no_feasible" if rows[i] is None else
                            "changed" if key_of(d) != key_of(before[i - 1]) else "vanished")
                    ends.append({"episode": episode, "t": d["t"], "kind": kind, "remaining_s": rows[i - 1]["first"],
                                 "depth": rows[i - 1]["depth"], "feasible": d["feasible_count"]})
                start = None
    result = {"runs": len(ends)}
    for kind in ("no_feasible", "changed", "vanished"):
        group = [e for e in ends if e["kind"] == kind]
        result[kind] = {"count": len(group), **({} if not group else {
            "remaining_s_median": round(float(np.median([e["remaining_s"] for e in group])), 2),
            "depth_median": round(float(np.median([e["depth"] for e in group])), 3),
            "feasible_median": float(np.median([e["feasible"] for e in group]))})}
    return result


def weight_limit(times=(0.4, 0.5, 0.6, 0.7)) -> dict:
    """平均為 1 的指數權重在各預測時間的上限（掃描 r = 1～10⁴），以及實驗用的各 r 在該時間的權重。"""
    config = main.PAPER_ROLLOUT_OVERTAKING_CONFIG.relative
    grid = np.asarray(rollout_times(config.prediction_horizon, main.MODEL_CONFIG.time_step))
    soft = grid[grid > ev.HARD + 1e-9]
    at = [int(np.argmin(np.abs(soft - t))) for t in times]
    curves = np.array([soft_time_weights(soft, ratio)[at] for ratio in np.logspace(0.0, 4.0, 401)])
    return {f"{t:g}": {"maximum": round(float(curves[:, i].max()), 3),
                       **{n: round(float(soft_time_weights(soft, RATIO_OF[n])[at[i]]), 3) for n in NAMES}}
            for i, t in enumerate(times)}


# ---------- 個案 ----------

def required_factor(table: dict, chosen: tuple, name: str = BASE) -> float | None:
    """選中候選的軟懲罰（以 name 計）要放大幾倍，才會輸給任一侵入成本較低的候選；沒有這種候選時為 None。"""
    own = table[chosen]
    soft = own[f"total_{name}"] - own["total"] + own["soft"]
    factors = []
    for key, other in table.items():
        if key == chosen or other["total"] is None:
            continue
        less = soft - (other[f"total_{name}"] - other["total"] + other["soft"])
        if less > 1e-9:
            factors.append(((other["total"] - other["soft"]) - (own["total"] - own["soft"])) / less)
    return None if not factors else round(max(0.0, min(factors)), 3)

def case(item: dict, index: int, lead: float | None) -> dict:
    """一段 no_feasible 之前的過程：最後一次穩定選擇（同目標、同速度）從何時開始帶侵入、成本如何變化、何時避讓。"""
    before = before_lead(item, lead)
    start = before[index]["t"]
    rows = []
    for d in before[:index + 1]:
        if d["t"] < start - WINDOW - 1e-9:
            continue
        table = candidates(d)
        feasible = [v for v in table.values() if v["total"] is not None]
        own = table.get(key_of(d))
        no_feasible = "no_feasible" in d["mode"]
        clean = [v["total"] for v in table.values() if v["total"] is not None and v["first"] is None]
        base = {k: v[f"total_{BASE}"] for k, v in table.items() if v["total"] is not None}
        rows.append({"t": d["t"], "target_d": d["target_d"],
                     "speed_limit": None if d["speed_limit"] is None else round(d["speed_limit"], 2),
                     "no_feasible": no_feasible, "feasible": len(feasible),
                     "feasible_targets": sorted({k[0] for k, v in table.items() if v["total"] is not None}),
                     "center_gap": d["center_gap"],
                     "first_intrusion_in_s": None if no_feasible else own["first"],
                     "max_depth": None if no_feasible else own["depth"],
                     "soft_cost": None if no_feasible else round(own["soft"], 4),
                     "soft_cost_r1": None if no_feasible else round(own["total_r1"] - own["total"] + own["soft"], 4),
                     "total_cost": None if no_feasible else round(own["total"], 4),
                     # 完全不侵入的最佳候選比選中候選貴多少；放大幾倍才會改選；同一狀態下 r=1 會選哪一條。
                     "clean_margin": None if no_feasible or not clean else round(min(clean) - own["total"], 4),
                     "factor_to_change": None if no_feasible or own["first"] is None else required_factor(table, key_of(d)),
                     "applied_factor": None if no_feasible or not own["soft"] else round(
                         own["soft"] / (own["total_r1"] - own["total"] + own["soft"]), 3),
                     "r1_choice": min(base, key=base.get) if base else None})
    risky = [r for r in rows if not r["no_feasible"] and r["first_intrusion_in_s"] is not None]
    # 最後一次換到目前這一側（或追蹤範圍起點）的決策。
    valid = [r for r in rows if not r["no_feasible"]]
    first = len(valid) - 1
    while first > 0 and valid[first - 1]["target_d"] * valid[first]["target_d"] > 0.0:
        first -= 1
    commit = None if not valid else {k: valid[first][k] for k in (
        "t", "target_d", "speed_limit", "first_intrusion_in_s", "max_depth", "soft_cost", "feasible", "r1_choice")}
    # 緊鄰 no_feasible 之前，選中候選連續帶侵入的區段。
    run = []
    for r in reversed(rows[:-1]):
        if r["no_feasible"] or r["first_intrusion_in_s"] is None:
            break
        run.insert(0, r)
    reaction = None
    for a, b in zip(run, run[1:]):
        if b["target_d"] != a["target_d"] or (b["speed_limit"] or 99.0) < (a["speed_limit"] or 99.0):
            reaction = b
    return {"episode": item["episode"], "no_feasible_t": start,
            "risk_accepted_from_s": None if not run else run[0]["t"],
            "warning_s": round(len(run) * INTERVAL, 2),
            "first_seen_intrusion_in_s": None if not run else run[0]["first_intrusion_in_s"],
            "depth_first_seen": None if not run else run[0]["max_depth"],
            "commit": commit, "last_change": reaction, "accepted_decisions": len(risky), "timeline": rows}


# ---------- 輸出 ----------

def _axis(axis, title: str) -> None:
    axis.set_title(title, loc="left", fontsize=10, color="#191919")
    axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axis.tick_params(colors="#666666", labelsize=8, length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot_weights(plt) -> None:
    config, dt = main.PAPER_ROLLOUT_OVERTAKING_CONFIG.relative, main.MODEL_CONFIG.time_step
    times = np.asarray(rollout_times(config.prediction_horizon, dt))
    soft = times[times > ev.HARD + 1e-9]
    figure, axis = plt.subplots(figsize=(7.0, 3.8), layout="constrained", facecolor="white")
    axis.axvspan(0.0, ev.HARD, color="#f0f0f0", linewidth=0)
    axis.text(ev.HARD / 2, 1.5, "hard\nrejection", ha="center", va="center", fontsize=9, color="#666666")
    for color, ratio in zip(COLORS, RATIOS):
        weights = soft_time_weights(soft, ratio)
        axis.plot(soft, weights, color=color, linewidth=2)
        axis.annotate(f"r={ratio:g}  {weights[0]:.2f}", (soft[0], weights[0]), xytext=(-4, 0), textcoords="offset points",
                      ha="right", va="center", fontsize=8, color="#191919")
        axis.annotate(f"{weights[-1]:.2f}", (soft[-1], weights[-1]), xytext=(4, 0), textcoords="offset points",
                      ha="left", va="center", fontsize=8, color="#191919")
    axis.set_xlim(0.0, times[-1] + 0.06)
    axis.set_ylim(0.0, 3.2)
    _axis(axis, "Time weight of the soft penalty (mean = 1)")
    axis.set_xlabel("Prediction time (s)", fontsize=9, color="#666666")
    figure.savefig(HERE / "weights.png", dpi=150)
    plt.close(figure)


def plot_comparison(plt, totals: dict) -> None:
    panels = (("success", "Contact-free overtakes (of 20)", 1, "{:.0f}"), ("contact_steps", "Body contact steps", 1, "{:.0f}"),
              ("first_lead_censored_median_s", "First lead, median (s; no lead = 21)", 1, "{:.2f}"),
              ("side_switches_per_s", "Side switches per s before first lead", 1, "{:.2f}"),
              ("no_feasible", "no_feasible decisions", 1, "{:.0f}"),
              ("slow_request_share_before_lead", "Slow-down requests (% of decisions)", 100, "{:.1f}"))
    figure, axes = plt.subplots(2, 3, figsize=(11.0, 5.6), layout="constrained", facecolor="white")
    x = np.arange(len(NAMES))
    for axis, (key, title, scale, form) in zip(axes.flat, panels):
        values = [totals[name][key] * scale for name in NAMES]
        top = max(values) or 1
        axis.plot(x, values, color="#257de0", linewidth=2, marker="o", markersize=8, markeredgecolor="white", zorder=3)
        for i, value in enumerate(values):
            axis.annotate(form.format(value), (i, value), xytext=(0, 8), textcoords="offset points", ha="center",
                          fontsize=8, color="#191919")
        axis.axhline(values[0], color="#b0b0b0", linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        axis.set_ylim(0, 1.22 * top)
        axis.set_xlim(-0.35, len(NAMES) - 0.65)
        axis.set_xticks(x, [f"{ratio:g}" for ratio in RATIOS])
        _axis(axis, title)
    figure.supxlabel("Near / far penalty ratio r (dashed line: original, r = 1)", fontsize=9, color="#666666")
    figure.savefig(HERE / "comparison.png", dpi=150)
    plt.close(figure)


def plot_cases(plt, cases: dict) -> None:
    """no_feasible 前 0.9 s：上排為距離首次侵入的時間，下排為軟懲罰與「不侵入的最佳候選」多付的成本。"""
    picks = (("r1", "pv-018", 3.78), ("r8", "pv-018", 3.78), ("r8", "pv-004", 3.24), ("r16", "pv-011", 4.2))
    figure, axes = plt.subplots(2, len(picks), figsize=(12.0, 5.6), layout="constrained", facecolor="white",
                                sharex=True, sharey="row")
    for column, (name, episode, start) in enumerate(picks):
        found = next(c for c in cases[name] if c["episode"] == episode and abs(c["no_feasible_t"] - start) < 1e-6)
        rows = [r for r in found["timeline"] if not r["no_feasible"] and r["t"] >= start - 0.9]
        x = np.array([r["t"] - start for r in rows])
        series = lambda key: np.array([np.nan if r[key] is None else r[key] for r in rows], dtype=float)  # noqa: E731
        top, bottom = axes[:, column]
        _axis(top, f"{episode}, r = {RATIO_OF[name]:g}")
        top.axhspan(0.0, ev.HARD, color="#f0f0f0", linewidth=0)
        top.plot(x, series("first_intrusion_in_s"), color="#191919", linewidth=2, marker="o", markersize=5)
        for r, value in zip(rows, x):
            if r["first_intrusion_in_s"] is not None and rows.index(r) % 3 == 0:
                top.annotate(str(r["feasible"]), (value, r["first_intrusion_in_s"]), xytext=(0, 7),
                             textcoords="offset points", ha="center", fontsize=8, color="#666666")
        _axis(bottom, "")
        bottom.plot(x, series("clean_margin") + 0.0, color="#8a8a8a", linewidth=2, label="Extra cost of the best clean option")
        bottom.plot(x, series("soft_cost"), color="#257de0", linewidth=2, label="Soft penalty paid (weighted)")
        bottom.plot(x, series("soft_cost_r1"), color="#257de0", linewidth=1.5, linestyle=(0, (4, 3)),
                    label="Same intrusion at r = 1")
        bottom.set_xlabel("Time to no_feasible (s)", fontsize=9, color="#666666")
    axes[0, 0].set_ylabel("Time until predicted intrusion (s)", fontsize=9, color="#666666")
    axes[0, 0].text(-0.88, 0.15, "hard rejection zone", fontsize=8, color="#666666", va="center")
    axes[0, 0].text(-0.88, 1.03, "numbers: feasible candidates", fontsize=8, color="#666666", va="center")
    axes[0, 0].set_ylim(0.0, 1.1)
    axes[1, 0].set_ylabel("Cost (m)", fontsize=9, color="#666666")
    axes[1, 0].set_ylim(bottom=0.0)
    figure.legend(*axes[1, 0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="outside lower center", ncols=3)
    figure.savefig(HERE / "cases.png", dpi=150)
    plt.close(figure)


def analyze() -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {name: weighting.load(name) for name in NAMES}
    everything = {n: {e: metrics(item) for e, item in items.items()} for n, items in runs.items()}
    twenty = {n: {e: m for e, m in ms.items() if e != "main"} for n, ms in everything.items()}
    if any(len(ms) != 20 for ms in twenty.values()):
        raise RuntimeError({n: len(ms) for n, ms in twenty.items()})
    plain = {n: {e: item for e, item in items.items() if e != "main"} for n, items in runs.items()}
    totals = {n: ell.aggregate(ms) for n, ms in twenty.items()}
    for n in NAMES:
        totals[n]["risk"] = risk(plain[n], twenty[n])
        totals[n]["accepted_risks"] = accepted_risks(plain[n], twenty[n])
        totals[n]["switch_detail"] = results.switch_summary(
            {e: results.switches(item, twenty[n][e]["first_lead_s"]) for e, item in plain[n].items()})
    times = {}
    for n in NAMES:
        path = weighting.TIMING / f"{n}.json"
        if path.exists():
            used = [d["ms"] for d in json.loads(path.read_text(encoding="utf-8"))["decisions"] if d["model_used"]]
            times[n] = {"decisions": len(used), "median_ms": round(float(np.median(used)), 1),
                        "p90_ms": round(float(np.percentile(used, 90)), 1)}
    summary = {
        "groups_20": totals,
        "comparisons": {f"{n}_vs_{BASE}": {**ell.paired(twenty[BASE], twenty[n]),
                                           "first_lead_both_success": results.common_lead(twenty[BASE], twenty[n])}
                        for n in NAMES[1:]},
        "outcome_changes": {n: {"lost": sorted(e for e in twenty[n] if twenty[BASE][e]["success"] and not twenty[n][e]["success"]),
                                "gained": sorted(e for e in twenty[n] if not twenty[BASE][e]["success"] and twenty[n][e]["success"])}
                            for n in NAMES[1:]},
        "shadow_on_r1_states": shadow(plain[BASE], twenty[BASE]),
        "first_divergence_from_r1": divergence(runs),
        "effective_weight_on_r1_choices": effective_weight(plain[BASE], twenty[BASE]),
        "weight_at_prediction_time": weight_limit(),
        "main_scene": {n: ell.aggregate({"main": ms["main"]}) for n, ms in everything.items()},
        "timing_main_12s": times}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    contacts = {n: [c for item in items.values() for c in ell.contact_events(item, AXES)] for n, items in runs.items()}
    (HERE / "contacts.json").write_text(json.dumps(contacts, indent=1) + "\n", encoding="utf-8")
    cases = {n: [case(item, i, everything[n][e]["first_lead_s"]) for e, item in runs[n].items()
                 for i in onsets(item, everything[n][e]["first_lead_s"])] for n in NAMES}
    (HERE / "cases.json").write_text(json.dumps(cases, indent=0) + "\n", encoding="utf-8")
    keys = ("success", "first_lead_s", "body_contact_steps", "body_contact_events", "side_switches_before_lead_total",
            "side_switches_per_s", *(f"side_switches_before_lead_{name}" for name in report.SWITCHES),
            "side_switches_same_speed_penalized_before_lead", "no_feasible", "no_feasible_runs", "no_feasible_before_lead",
            "decisions_before_lead", "slow_requests_before_lead", "slow_feasible")
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("episode", "r", *keys))
        for episode in sorted(runs[BASE]):
            for n in NAMES:
                writer.writerow((episode, f"{RATIO_OF[n]:g}", *(
                    round(v, 4) if isinstance(v, float) else v for v in (everything[n][episode][k] for k in keys))))
    plot_weights(plt)
    plot_comparison(plt, totals)
    plot_cases(plt, cases)
    return summary


if __name__ == "__main__":
    analyze()
