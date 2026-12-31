"""非正規化時間加權與等平均固定權重的彙整與避讓診斷。

寫入 summary.json、per_episode.csv、contacts.json、cases.json、weights.png、comparison.png、same_state.png、cases.png。
單場指標與成對比較沿用 soft_time_weight／rollout_2x2／ellipse_size；未領先一律以 21 s 計。

避讓的定義：上一次選的候選（同目標、同速度檔位）在這次決策仍可行、仍帶侵入，卻改選「未加權侵入成本」更低的候選，
稱為自願避讓；上一次的候選已被硬剔除才改變，稱為被迫。速度檔位為不限速、前車速度、前車速度減 1、減 4 m/s；數值會隨前車速度變，因此以檔位識別同一候選。
"""

import csv
import json

import numpy as np

import unnormalized as un
from unnormalized import GROUPS, HERE, NAMES, PAIRED, ev, main, soft_time_weights

import analysis as old  # noqa: E402  （soft_time_weight/analysis.py）

results, ell, report, AXES, INTERVAL = old.results, old.ell, old.report, old.AXES, old.INTERVAL
before_lead, onsets, _axis = old.before_lead, old.onsets, old._axis
COST = {name: un.SOFT_FIELDS.index(f"cost_{name}") for name in NAMES}
LABEL = {"A": "A  w=300", "B": "B  r=4", "C": "C  r=8", "D": "D  r=16", "E": "E  w=652", "F": "F  w=1020", "G": "G  w=1650"}
FOCUS = ("pv-018", "pv-002", "pv-004", "pv-011", "pv-015")
BINS = ((0.0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.8), (0.8, 1.01))     # 上次選擇距離侵入的時間，s
INK, MUTED = "#191919", "#666666"
BLUES, ORANGES = ("#86b6ef", "#3987e5", "#184f95"), ("#f2b27a", "#eb6834", "#9c3a12")
COLOR = dict(zip(NAMES, (INK, *BLUES, *ORANGES)))
EPS = 1e-6


# ---------- 讀取候選 ----------

def table_of(decision: dict) -> dict[tuple, dict]:
    """(目標 d, 速度檔位) → 候選。total_X 為同一狀態下改用 X 組權重的總成本；raw 為 w=300、不加權的侵入成本。"""
    table, level = {}, {}
    for row, soft in zip(decision["all_candidates"], decision["soft"]):
        target = round(row[0], 5)
        level[target] = level.get(target, -1) + 1
        entry = {"target_d": target, "level": level[target], "speed_limit": row[1], "violation": row[2],
                 "feasible": soft is not None, "own": row[5], "front": row[6]}
        if soft is not None:
            rest = row[3] - row[4]
            entry.update(first=soft[0], depth=soft[1], deepest=soft[2], total=row[3], soft=row[4], rest=rest,
                         raw=soft[COST["A"]], **{f"soft_{n}": soft[COST[n]] for n in NAMES},
                         **{f"total_{n}": rest + soft[COST[n]] for n in NAMES})
        table[(target, level[target])] = entry
    return table


def chosen_key(decision: dict, table: dict) -> tuple | None:
    """選中候選；no_feasible 時沒有。"""
    if "no_feasible" in decision["mode"]:
        return None
    speed = decision["speed_limit"]
    for key, c in table.items():
        if key[0] == round(decision["target_d"], 5) and (
                (speed is None and c["speed_limit"] is None)
                or (speed is not None and c["speed_limit"] is not None and abs(speed - c["speed_limit"]) < 2e-5)):
            return key
    raise RuntimeError(f"chosen candidate not found at t={decision['t']}")


def best(table: dict, name: str) -> tuple:
    """同一狀態下，X 組權重會選的候選。"""
    feasible = {k: c for k, c in table.items() if c["feasible"]}
    return min(feasible, key=lambda k: feasible[k][f"total_{name}"])


def parse(item: dict) -> list[dict]:
    rows = []
    for d in item["decisions"]:
        table = table_of(d)
        rows.append({"t": d["t"], "table": table, "key": chosen_key(d, table), "gap": d["center_gap"], "decision": d,
                     "feasible": sum(c["feasible"] for c in table.values())})
    return rows


def action(old_key: tuple, new_key: tuple) -> str:
    if old_key[0] * new_key[0] < 0.0:
        return "side"
    if new_key[1] > old_key[1]:
        return "slow"
    return "target" if new_key[0] != old_key[0] else "faster"


# ---------- 避讓 ----------

def reactions(rows: list[dict]) -> list[dict]:
    """每次決策如何處理上一次選擇仍帶有的侵入：接受、自願避讓、改選但沒有變淺，或上一次的候選已被硬剔除。"""
    events = []
    for a, b in zip(rows, rows[1:]):
        if a["key"] is None:
            continue
        previous = b["table"].get(a["key"])
        if previous is None or (previous["feasible"] and previous["first"] is None):
            continue
        event = {"t": b["t"], "feasible": b["feasible"], "gap": b["gap"]}
        if not previous["feasible"]:
            if a["table"][a["key"]]["first"] is None:
                continue                                  # 原本沒有侵入，屬於突然被剔除，不是忽視風險
            events.append({**event, "kind": "forced", "remaining": previous["violation"], "no_feasible": b["key"] is None})
            continue
        now = b["table"][b["key"]]
        less = now["raw"] < previous["raw"] - EPS
        kind = "accept" if b["key"] == a["key"] else "avoid" if less else "other_change"
        if kind == "avoid":
            reference = b["table"][best(b["table"], "A")]
            event.update(action=action(a["key"], b["key"]), raw_before=previous["raw"], raw_after=now["raw"],
                         clean=now["first"] is None, only_with_this_weight=reference["raw"] > now["raw"] + EPS)
        events.append({**event, "kind": kind, "remaining": previous["first"], "depth": previous["depth"]})
    return events


def reaction_summary(parsed: dict, ms: dict) -> dict:
    every = [e for episode, rows in parsed.items() for e in reactions(before(rows, ms[episode]))]
    open_ = [e for e in every if e["kind"] != "forced"]
    avoided = [e for e in every if e["kind"] == "avoid"]
    result = {"decisions_with_known_intrusion": len(open_), "avoid": len(avoided),
              "avoid_share": round(len(avoided) / len(open_), 4) if open_ else None,
              "avoid_actions": {k: sum(e["action"] == k for e in avoided) for k in ("slow", "side", "target", "faster")},
              "avoid_not_chosen_by_A_weights": sum(e["only_with_this_weight"] for e in avoided),
              "avoid_remaining_median_s": round(float(np.median([e["remaining"] for e in avoided])), 3) if avoided else None,
              "avoid_feasible_median": float(np.median([e["feasible"] for e in avoided])) if avoided else None,
              "forced": sum(e["kind"] == "forced" for e in every),
              "forced_no_feasible": sum(e["kind"] == "forced" and e["no_feasible"] for e in every), "by_remaining": {}}
    for low, high in BINS:
        group = [e for e in open_ if low < e["remaining"] <= high]
        hit = [e for e in group if e["kind"] == "avoid"]
        result["by_remaining"][f"{low:g}-{min(high, 1.0):g}"] = {
            "decisions": len(group), "avoid": len(hit), "share": round(len(hit) / len(group), 3) if group else None,
            "feasible_median": float(np.median([e["feasible"] for e in group])) if group else None}
    return result


def before(rows: list[dict], m: dict) -> list[dict]:
    lead = m["first_lead_s"]
    return [r for r in rows if lead is None or r["t"] < lead]


def exposure(parsed: dict, ms: dict) -> dict:
    """首次領先前，選中候選帶有的侵入。"""
    rows = [r for e, items in parsed.items() for r in before(items, ms[e])]
    chosen = [None if r["key"] is None else r["table"][r["key"]] for r in rows]
    hit = [c for c in chosen if c is not None and c["first"] is not None]
    share = lambda n: round(n / len(rows), 4)  # noqa: E731
    return {"decisions": len(rows), "with_intrusion": share(len(hit)), "depth_above_0.1": share(sum(c["depth"] > 0.1 for c in hit)),
            "within_0.4s": share(sum(c["first"] <= 0.4 for c in hit)), "within_0.5s": share(sum(c["first"] <= 0.5 for c in hit)),
            "first_time_median_s": round(float(np.median([c["first"] for c in hit])), 3) if hit else None,
            "speed_levels": {str(i): share(sum(c is not None and c["level"] == i for c in chosen)) for i in range(4)}}


def shadow(parsed: dict, ms: dict) -> dict:
    """在 A 閉迴路的同一批狀態下，只換權重會改選哪一條（單步，不影響後續）。"""
    result = {}
    for name in NAMES[1:]:
        count = {"decisions": 0, "changed": 0, "lower_intrusion": 0, "higher_intrusion": 0, "slow": 0, "side": 0}
        for episode, rows in parsed.items():
            for r in before(rows, ms[episode]):
                if r["key"] is None:
                    continue
                count["decisions"] += 1
                a, b = r["key"], best(r["table"], name)
                if a == b or r["table"][b][f"total_{name}"] >= r["table"][a][f"total_{name}"] - EPS:
                    continue
                count["changed"] += 1
                raw = [r["table"][k]["raw"] for k in (a, b)]
                count["lower_intrusion"] += raw[1] < raw[0] - EPS
                count["higher_intrusion"] += raw[1] > raw[0] + EPS
                kind = action(a, b)
                count["slow"] += kind == "slow"
                count["side"] += kind == "side"
        result[name] = {**count, "changed_share": round(count["changed"] / count["decisions"], 4)}
    return result


def divergence(first: dict, second: dict) -> dict:
    """兩組第一次選擇不同的決策；在此之前狀態完全相同，因此是權重的直接作用。"""
    events = []
    for episode in first:
        for a, b in zip(first[episode], second[episode]):
            if a["key"] != b["key"]:
                x, y = (None if r["key"] is None else b["table"][r["key"]] for r in (a, b))
                events.append({"episode": episode, "t": b["t"], "center_gap": b["gap"], "feasible": b["feasible"],
                               "first_choice": a["key"], "second_choice": b["key"], "action": action(a["key"], b["key"]),
                               "first_remaining_s": x["first"], "first_depth": x["depth"], "second_remaining_s": y["first"],
                               "second_depth": y["depth"], "raw": [round(x["raw"], 4), round(y["raw"], 4)]})
                break
    raw = [e["raw"] for e in events]
    known = [e["first_remaining_s"] for e in events if e["first_remaining_s"] is not None]
    return {"diverged": len(events), "second_lower_intrusion": sum(b < a - EPS for a, b in raw),
            "second_higher_intrusion": sum(b > a + EPS for a, b in raw),
            "actions": {k: sum(e["action"] == k for e in events) for k in ("slow", "side", "target", "faster")},
            "remaining_median_s": round(float(np.median(known)), 3) if known else None, "events": events}


# ---------- no_feasible 前的過程 ----------

def alternative(table: dict, key: tuple, name: str) -> dict:
    """侵入較淺的候選中，最便宜的比目前選擇多付多少（扣除各自的軟懲罰前後），以及需要放大幾倍才會改選。"""
    own = table[key]
    lighter = [c for k, c in table.items() if c["feasible"] and k != key and c["raw"] < own["raw"] - EPS]
    clean = [c for c in lighter if c["first"] is None]
    factors = [(c["rest"] - own["rest"]) / (own["raw"] - c["raw"]) for c in lighter]
    return {"lighter": len(lighter), "clean": len(clean),
            "clean_margin": round(min(c["rest"] for c in clean) - own["rest"], 4) if clean else None,
            "factor_needed": round(max(0.0, min(factors)), 3) if factors else None,
            "factor_applied": round(own[f"soft_{name}"] / own["raw"], 3) if own["raw"] > EPS else None}


def timeline(rows: list[dict], start: float, end: float, name: str) -> list[dict]:
    result = []
    for r in rows:
        if not start - 1e-9 <= r["t"] <= end + 1e-9:
            continue
        out = {"t": r["t"], "center_gap": r["gap"], "feasible": r["feasible"], "no_feasible": r["key"] is None}
        if r["key"] is not None:
            own = r["table"][r["key"]]
            out.update(target_d=own["target_d"], level=own["level"], first_intrusion_in_s=own["first"], depth=own["depth"],
                       total=round(own["total"], 4), soft=round(own["soft"], 4),
                       **{f"soft_{n}": round(own[f"soft_{n}"], 4) for n in NAMES}, **alternative(r["table"], r["key"], name),
                       choices={n: best(r["table"], n) for n in NAMES})
        result.append(out)
    return result


def case(rows: list[dict], onset: float, name: str, window: float = 1.2) -> dict:
    """no_feasible 之前連續接受侵入的區段：何時第一次看到、何時第一次避讓，當時剩多少選擇。"""
    index = next(i for i, r in enumerate(rows) if r["t"] == onset)
    first = index
    while first > 0 and rows[first - 1]["key"] is not None and rows[first - 1]["table"][rows[first - 1]["key"]]["first"] is not None:
        first -= 1
    segment = rows[first:index]
    events = [e for e in reactions(rows[max(first - 1, 0):index + 1]) if e["kind"] == "avoid"]
    seen = None if not segment else segment[0]["table"][segment[0]["key"]]
    return {"no_feasible_t": onset, "warning_s": round(len(segment) * INTERVAL, 2),
            "first_seen_t": None if not segment else segment[0]["t"], "first_seen_in_s": seen and seen["first"],
            "first_seen_depth": seen and seen["depth"], "voluntary_avoidance": events,
            "first_avoidance": events[0] if events else None,
            "timeline": timeline(rows, onset - window, onset, name)}


def same_state(parsed: dict, ms: dict) -> list[dict]:
    """A 的每段 no_feasible 前，各組在 A 的狀態下最早會在哪一次決策改選侵入較淺的候選（單步）。"""
    result = []
    for episode, rows in parsed["A"].items():
        for i in onsets_of(rows, ms["A"][episode]):
            c = case(rows, rows[i]["t"], "A")
            segment = [r for r in rows[:i] if c["first_seen_t"] is not None and r["t"] >= c["first_seen_t"]]
            entry = {"episode": episode, **{k: c[k] for k in ("no_feasible_t", "warning_s", "first_seen_in_s", "first_seen_depth")},
                     "groups": {}}
            for name in NAMES:
                hits = []
                for r in segment:
                    a, b = r["table"][r["key"]], r["table"][best(r["table"], name)]
                    if b["raw"] < a["raw"] - EPS and b[f"total_{name}"] < a[f"total_{name}"] - EPS:
                        hits.append({"before_no_feasible_s": round(rows[i]["t"] - r["t"], 2), "remaining_s": a["first"],
                                     "feasible": r["feasible"], "action": action(r["key"], best(r["table"], name)),
                                     "clean": b["first"] is None})
                other = parsed[name][episode]
                split = next((b["t"] for a, b in zip(rows, other) if a["key"] != b["key"]), None)
                entry["groups"][name] = {"would_avoid": len(hits), "of": len(segment), "earliest": hits[0] if hits else None,
                                         "closed_loop_diverged_t": split,
                                         "diverged_before_risk": split is not None and split < c["first_seen_t"]}
            result.append(entry)
    return result


def onsets_of(rows: list[dict], m: dict) -> list[int]:
    flags = [r["key"] is None for r in before(rows, m)]
    return [i for i, flag in enumerate(flags) if flag and (i == 0 or not flags[i - 1])]


def late_segments(parsed: dict, ms: dict, limit: float = 0.4) -> dict:
    """選中候選的侵入接近到 limit 秒以內的連續區段，以及區段如何結束。"""
    ends = []
    for episode, rows in parsed.items():
        rows, inside = before(rows, ms[episode]), None
        for r in rows:
            own = None if r["key"] is None else r["table"][r["key"]]
            late = own is not None and own["first"] is not None and own["first"] <= limit + 1e-9
            if late:
                inside = inside or {"episode": episode, "t": r["t"], "depth": own["depth"], "feasible": r["feasible"]}
                inside["depth"] = max(inside["depth"], own["depth"])
                last = r
            elif inside is not None:
                kept = r["table"].get(last["key"])
                kind = ("no_feasible" if own is None else "vanished" if r["key"] == last["key"]
                        else "forced_change" if kept is None or not kept["feasible"] else "voluntary_change")
                ends.append({**inside, "end": kind})
                inside = None
    return {"segments": len(ends), **{k: sum(e["end"] == k for e in ends) for k in
                                      ("vanished", "voluntary_change", "forced_change", "no_feasible")},
            "depth_median": round(float(np.median([e["depth"] for e in ends])), 3) if ends else None}


def commitment(rows: list[dict], onset: float) -> dict:
    """no_feasible 之前最後一次換到目前這一側的決策：當時的侵入，以及 A 的權重在同一狀態會不會也選這一側。"""
    valid = [r for r in rows if r["t"] < onset and r["key"] is not None]
    i = len(valid) - 1
    while i > 0 and valid[i - 1]["key"][0] * valid[i]["key"][0] > 0.0:
        i -= 1
    r = valid[i]
    own, reference = r["table"][r["key"]], best(r["table"], "A")
    return {"t": r["t"], "choice": r["key"], "first_intrusion_in_s": own["first"], "depth": own["depth"],
            "feasible": r["feasible"], "A_choice": reference, "same_as_A": reference == r["key"]}


def factors(cases: dict) -> dict:
    """no_feasible 前，依剩餘時間列出改選所需倍率與本組實際倍率（相對 w=300、不加權）。侵入低於 0.02 者另計。"""
    result = {}
    for kind, groups in (("time_weighted", ("B", "C", "D")), ("fixed", ("E", "F", "G")), ("A", ("A",))):
        for low, high in ((0.4, 0.5), (0.5, 0.6), (0.6, 0.76)):
            rows = [r for n in groups for c in cases[n] for r in c["timeline"] if not r["no_feasible"]
                    and r["first_intrusion_in_s"] is not None and low < r["first_intrusion_in_s"] <= high
                    and r["depth"] >= 0.02 and r["factor_needed"] is not None and r["t"] >= (c["first_seen_t"] or 99.0)]
            if rows:
                need, used = (np.array([r[k] for r in rows]) for k in ("factor_needed", "factor_applied"))
                result.setdefault(kind, {})[f"{low:g}-{high:g}"] = {
                    "decisions": len(rows), "needed_median": round(float(np.median(need)), 2),
                    "needed_min": round(float(need.min()), 2), "applied_median": round(float(np.median(used)), 2),
                    "applied_max": round(float(used.max()), 2), "feasible_median": float(np.median([r["feasible"] for r in rows]))}
    return result


def focus(runs_ms: dict, parsed: dict, split: dict, episodes: list[str]) -> dict:
    """個案場景在各組的結果、與 A 第一次分歧的內容，以及侵入接近到 0.4 s 內的次數。"""
    result = {}
    for episode in episodes:
        for n in NAMES:
            m = runs_ms[n][episode]
            event = None if n == "A" else next((e for e in split[f"{n}_vs_A"]["events"] if e["episode"] == episode), None)
            result.setdefault(episode, {})[n] = {
                "success": bool(m["success"]), "first_lead_s": m["first_lead_s"], "contact_steps": m["body_contact_steps"],
                "no_feasible_runs": m["no_feasible_runs_before_lead"], "no_feasible": m["no_feasible"],
                "late": late_segments({episode: parsed[n][episode]}, {episode: m}),
                "diverged": event and {k: event[k] for k in ("t", "action", "first_choice", "second_choice", "first_remaining_s",
                                                             "first_depth", "second_depth", "feasible")}}
    return result


# ---------- 圖 ----------

def plot_weights(plt) -> None:
    base = ev.config_patches("oracle")["PAPER_ROLLOUT_OVERTAKING_CONFIG"].relative
    soft, w = un.soft_grid(base), base.soft_violation_weight
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 3.9), layout="constrained", facecolor="white", sharey=True)
    for axis, title in zip(axes, ("This experiment: far end stays at 1", "Previous experiment: mean = 1")):
        axis.axvspan(0.0, base.hard_horizon, color="#f0f0f0", linewidth=0)
        axis.text(base.hard_horizon / 2, 8.0, "hard\nrejection", ha="center", va="center", fontsize=9, color=MUTED)
        axis.axhline(1.0, color=INK, linewidth=1.2, zorder=1)
        _axis(axis, title)
        axis.set_xlim(0.0, soft[-1] + 0.02)
        axis.set_ylim(0.0, 17.0)
        axis.set_xlabel("Prediction time (s)", fontsize=9, color=MUTED)
    for (name, fixed) in PAIRED:
        ratio = GROUPS[name].ratio
        weights = soft_time_weights(soft, ratio, normalized=False)
        axes[0].plot(soft, weights, color=COLOR[name], linewidth=2, label=f"{name}: r={ratio:g}")
        axes[0].plot(soft, np.full(len(soft), weights.mean()), color=COLOR[fixed], linewidth=1.5, linestyle=(0, (4, 3)),
                     label=f"{fixed}: fixed {weights.mean():.2f}")
        axes[0].annotate(f"{weights[0]:.0f}", (soft[0], weights[0]), xytext=(-4, 0), textcoords="offset points", ha="right",
                         va="center", fontsize=8, color=INK)
        axes[1].plot(soft, soft_time_weights(soft, ratio), color=COLOR[name], linewidth=2)
    axes[0].set_ylabel(f"Weight relative to w = {w:g}", fontsize=9, color=MUTED)
    axes[0].legend(frameon=False, fontsize=8, ncols=1, loc="upper right")
    figure.savefig(HERE / "weights.png", dpi=150)
    plt.close(figure)


def plot_comparison(plt, totals: dict) -> None:
    panels = (("success", "Contact-free overtakes (of 20)", 1, "{:.0f}"), ("contact_steps", "Body contact steps", 1, "{:.0f}"),
              ("first_lead_censored_median_s", "First lead, median (s; no lead = 21)", 1, "{:.2f}"),
              ("side_switches_per_s", "Side switches per s before first lead", 1, "{:.2f}"),
              ("no_feasible", "no_feasible decisions", 1, "{:.0f}"),
              ("slow_request_share_before_lead", "Slow-down requests (% of decisions)", 100, "{:.1f}"))
    figure, axes = plt.subplots(2, 3, figsize=(11.0, 5.8), layout="constrained", facecolor="white")
    x = np.arange(4)
    for axis, (key, title, scale, form) in zip(axes.flat, panels):
        lines = {"Time-weighted (A, B, C, D)": (("A", "B", "C", "D"), "#257de0"),
                 "Fixed weight, same mean (A, E, F, G)": (("A", "E", "F", "G"), "#eb6834")}
        values = {label: [totals[n][key] * scale for n in names] for label, (names, _) in lines.items()}
        top = max(max(v) for v in values.values()) or 1
        both = list(values.values())
        for (label, (_, color)), own, other in zip(lines.items(), both, both[::-1]):
            axis.plot(x, own, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white", label=label, zorder=3)
            for i, value in enumerate(own):
                if i == 0 and own is both[1]:
                    continue
                above = value > other[i] or (value == other[i] and own is both[0])
                axis.annotate(form.format(value), (i, value), xytext=(0, 8 if above else -15), textcoords="offset points",
                              ha="center", fontsize=8, color=INK)
        axis.set_ylim(-0.18 * top, 1.2 * top)
        axis.set_yticks([t for t in axis.get_yticks() if 0 <= t <= 1.2 * top])
        axis.set_xlim(-0.35, 3.35)
        axis.set_xticks(x, ["1 (A)", "4", "8", "16"])
        _axis(axis, title)
    figure.supxlabel("r (fixed-weight groups use w x mean of the matching time weight)", fontsize=9, color=MUTED)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="outside upper center", ncols=2)
    figure.savefig(HERE / "comparison.png", dpi=150)
    plt.close(figure)


def plot_same_state(plt, parsed: dict, states: list[dict]) -> None:
    """A 的狀態下：各權重對目前選擇收取的軟懲罰，與最便宜的不侵入候選多付的成本。藍線高過灰線才會避讓。"""
    figure, axes = plt.subplots(2, len(states), figsize=(3.0 * len(states), 5.8), layout="constrained", facecolor="white",
                                sharex=True, sharey="row", squeeze=False)
    for column, entry in enumerate(states):
        rows = [r for r in timeline(parsed["A"][entry["episode"]], entry["no_feasible_t"] - entry["warning_s"],
                                    entry["no_feasible_t"], "A") if not r["no_feasible"]]
        x = np.array([r["t"] - entry["no_feasible_t"] for r in rows])
        series = lambda key: np.array([np.nan if r[key] is None else r[key] for r in rows], dtype=float)  # noqa: E731
        for axis, names in zip(axes[:, column], (("B", "C", "D"), ("E", "F", "G"))):
            axis.plot(x, series("clean_margin"), color="#8a8a8a", linewidth=2.5, label="Extra cost of best clean option")
            axis.plot(x, series("soft_A"), color=INK, linewidth=1.5, label="Soft penalty: A")
            for n in names:
                axis.plot(x, series(f"soft_{n}"), color=COLOR[n], linewidth=2, label=f"{n}")
            _axis(axis, "")
        _axis(axes[0, column], f"{entry['episode']}, no_feasible at {entry['no_feasible_t']:.2f} s")
        axes[1, column].set_xlabel("Time to no_feasible (s)", fontsize=9, color=MUTED)
    for axis, text in zip(axes[:, 0], ("Time-weighted\nCost (m)", "Fixed weight, same mean\nCost (m)")):
        axis.set_ylabel(text, fontsize=9, color=MUTED)
        axis.set_ylim(0.0, 16.0)
    handles = {l: h for a in axes[:, 0] for h, l in zip(*a.get_legend_handles_labels())}
    figure.legend(handles.values(), handles.keys(), frameon=False, fontsize=9, loc="outside lower center", ncols=8)
    figure.savefig(HERE / "same_state.png", dpi=150)
    plt.close(figure)


def plot_cases(plt, cases: dict) -> None:
    """閉迴路中 no_feasible 之前：上排為距離首次侵入的時間，下排為軟懲罰與不侵入的最佳候選多付的成本。"""
    picks = (("A", "pv-018", 3.78), ("D", "main", 6.06), ("D", "pv-011", 4.32), ("E", "pv-009", 4.26), ("G", "pv-008", 7.8))
    figure, axes = plt.subplots(2, len(picks), figsize=(13.5, 5.6), layout="constrained", facecolor="white", sharex=True,
                                sharey="row")
    hard = ev.HARD
    for column, (name, episode, onset) in enumerate(picks):
        found = next(c for c in cases[name] if c["episode"] == episode and abs(c["no_feasible_t"] - onset) < 1e-6)
        rows = [r for r in found["timeline"] if not r["no_feasible"] and r["t"] >= onset - 0.75]
        x = np.array([r["t"] - onset for r in rows])
        series = lambda key: np.array([np.nan if r[key] is None else r[key] for r in rows], dtype=float)  # noqa: E731
        top, bottom = axes[:, column]
        _axis(top, f"{LABEL[name]}\n{episode}, {onset:.2f} s")
        top.axhspan(0.0, hard, color="#f0f0f0", linewidth=0)
        top.plot(x, series("first_intrusion_in_s"), color=INK, linewidth=2, marker="o", markersize=5)
        for i, (r, value) in enumerate(zip(rows, x)):
            if r["first_intrusion_in_s"] is not None and i % 3 == 0:
                top.annotate(str(r["feasible"]), (value, r["first_intrusion_in_s"]), xytext=(0, 7), textcoords="offset points",
                             ha="center", fontsize=8, color=MUTED)
        _axis(bottom, "")
        bottom.plot(x, series("clean_margin"), color="#8a8a8a", linewidth=2.5, label="Extra cost of best clean option")
        bottom.plot(x, series("soft"), color="#257de0", linewidth=2, label="Soft penalty paid (this group)")
        bottom.plot(x, series("soft_A"), color="#257de0", linewidth=1.5, linestyle=(0, (4, 3)), label="Same intrusion with A weights")
        bottom.set_xlabel("Time to no_feasible (s)", fontsize=9, color=MUTED)
    axes[0, 0].set_ylabel("Time until predicted intrusion (s)", fontsize=9, color=MUTED)
    axes[0, 0].text(-0.74, 0.15, "hard rejection zone", fontsize=8, color=MUTED, va="center")
    axes[0, 0].text(-0.74, 1.08, "numbers: feasible candidates", fontsize=8, color=MUTED, va="center")
    axes[0, 0].set_ylim(0.0, 1.15)
    axes[1, 0].set_ylabel("Cost (m)", fontsize=9, color=MUTED)
    axes[1, 0].set_ylim(0.0, 14.0)
    figure.legend(*axes[1, 0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="outside lower center", ncols=3)
    figure.savefig(HERE / "cases.png", dpi=150)
    plt.close(figure)


# ---------- 輸出 ----------

def paired_with_lead(a: dict, b: dict) -> dict:
    return {**ell.paired(a, b), "first_lead_both_success": results.common_lead(a, b)}


def outcome(a: dict, b: dict) -> dict:
    return {"lost": sorted(e for e in b if a[e]["success"] and not b[e]["success"]),
            "gained": sorted(e for e in b if not a[e]["success"] and b[e]["success"])}


def analyze(plots: bool = True) -> tuple:
    runs = {n: un.load(n) for n in NAMES}
    everything = {n: {e: old.metrics(item) for e, item in items.items()} for n, items in runs.items()}
    parsed = {n: {e: parse(item) for e, item in items.items()} for n, items in runs.items()}
    twenty = {n: {e: m for e, m in ms.items() if e != "main"} for n, ms in everything.items()}
    if any(len(ms) != 20 for ms in twenty.values()):
        raise RuntimeError({n: len(ms) for n, ms in twenty.items()})
    part = {n: {e: rows for e, rows in items.items() if e != "main"} for n, items in parsed.items()}
    totals = {n: ell.aggregate(ms) for n, ms in twenty.items()}
    for n in NAMES:
        totals[n]["failed"] = sorted(e for e, m in twenty[n].items() if not m["success"])
        totals[n]["no_feasible_runs_before_lead"] = sum(m["no_feasible_runs_before_lead"] for m in twenty[n].values())
        totals[n]["exposure"] = exposure(part[n], twenty[n])
        totals[n]["reactions"] = reaction_summary(part[n], twenty[n])
        totals[n]["late_segments"] = late_segments(part[n], twenty[n])
        totals[n]["switch_detail"] = results.switch_summary(
            {e: results.switches(runs[n][e], twenty[n][e]["first_lead_s"]) for e in twenty[n]})
    times = {}
    for n in NAMES:
        path = un.TIMING / f"{n}.json"
        if path.exists():
            used = [d["ms"] for d in json.loads(path.read_text(encoding="utf-8"))["decisions"] if d["model_used"]]
            times[n] = {"decisions": len(used), "median_ms": round(float(np.median(used)), 1),
                        "p90_ms": round(float(np.percentile(used, 90)), 1)}
    states = same_state(part, twenty)
    split = {**{f"{n}_vs_A": divergence(parsed["A"], parsed[n]) for n in NAMES[1:]},
             **{f"{t}_vs_{f}": divergence(parsed[f], parsed[t]) for t, f in PAIRED}}
    cases = {n: [{"episode": e, **case(rows, rows[i]["t"], n), "commitment": commitment(rows, rows[i]["t"])}
                 for e, rows in parsed[n].items() for i in onsets_of(rows, everything[n][e])] for n in NAMES}
    failed = {e for n in NAMES for e, m in everything[n].items() if not m["success"]}
    summary = {
        "groups_20": totals,
        "vs_A": {n: {**paired_with_lead(twenty["A"], twenty[n]), "outcome": outcome(twenty["A"], twenty[n])} for n in NAMES[1:]},
        "time_weight_vs_fixed": {f"{t}_vs_{f}": {**paired_with_lead(twenty[f], twenty[t]), "outcome": outcome(twenty[f], twenty[t])}
                                 for t, f in PAIRED},
        "shadow_on_A_states": shadow(part["A"], twenty["A"]),
        "first_divergence": split,
        "factor_before_no_feasible": factors(cases),
        "commitment_before_no_feasible": {n: [{"episode": c["episode"], "no_feasible_t": c["no_feasible_t"], **c["commitment"]}
                                              for c in cases[n]] for n in NAMES},
        "focus": focus(everything, parsed, split, sorted({*FOCUS, *failed})),
        "same_state_before_A_no_feasible": states,
        "main_scene": {n: ell.aggregate({"main": ms["main"]}) for n, ms in everything.items()},
        "timing_main_12s": times}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    contacts = {n: [c for item in items.values() for c in ell.contact_events(item, AXES)] for n, items in runs.items()}
    (HERE / "contacts.json").write_text(json.dumps(contacts, indent=1) + "\n", encoding="utf-8")
    (HERE / "cases.json").write_text(json.dumps(cases, separators=(",", ":")) + "\n", encoding="utf-8")
    keys = ("success", "first_lead_s", "body_contact_steps", "body_contact_events", "side_switches_before_lead_total",
            "side_switches_per_s", *(f"side_switches_before_lead_{name}" for name in report.SWITCHES),
            "side_switches_same_speed_penalized_before_lead", "no_feasible", "no_feasible_runs", "no_feasible_before_lead",
            "decisions_before_lead", "slow_requests_before_lead", "slow_feasible")
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("episode", "group", "r", "weight", *keys))
        base = ev.config_patches("oracle")["PAPER_ROLLOUT_OVERTAKING_CONFIG"].relative
        for episode in sorted(runs["A"]):
            for n in NAMES:
                writer.writerow((episode, n, f"{GROUPS[n].ratio:g}", f"{un.settings_of(n, base)['soft_violation_weight']:.1f}", *(
                    round(v, 4) if isinstance(v, float) else v for v in (everything[n][episode][k] for k in keys))))
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plot_weights(plt)
        plot_comparison(plt, totals)
        plot_same_state(plt, parsed, states)
        plot_cases(plt, cases)
    return runs, everything, parsed, summary, cases, contacts


if __name__ == "__main__":
    analyze()
