"""換邊、no_feasible 與減速的成因診斷（20 組，首次領先前），寫入 mechanism.json。

sides       中心縱向差 0～2 m、左右兩側都有可行候選的決策：兩側最佳成本的差距，以及之後是否維持同側
front       逐條推演：巡航候選的目標 d 對前車 1 s 後 d 的斜率（1 表示完全跟到候選那一側，共用推演依定義為 0）
no_feasible 每段 no_feasible 開始前，選中候選連續帶軟懲罰（已預測到 0.3 s 後會侵入）的時間與大小
slow        仍有可行候選時選擇減速：同一時刻最佳巡航候選是全被剔除，還是帶軟懲罰
"""

import json

import numpy as np

import results
from results import GROUPS, HERE, compare, ell, ev

import diagnose  # noqa: E402  （ellipse_size/diagnose.py，取最小車身間隙）

INTERVAL = ev.gen.INTERVAL
side = ev.gen.ev._side


def chosen(decision: dict) -> dict | None:
    if "no_feasible" in decision["mode"]:
        return None
    return results._rows(decision).get(results._key(decision["target_d"], decision["speed_limit"]))


def mean_or_none(values, digits=3):
    return None if not len(values) else round(float(np.mean(values)), digits)


def median_or_none(values, digits=3):
    return None if not len(values) else round(float(np.median(values)), digits)


def analyze_group(group: str) -> dict:
    margins, slopes, spreads, onsets, slow, kept = [], [], [], [], [], {"0.3": [], "1.0": []}
    clearance, soft_chosen, switch_gaps, decisions_total = {}, 0, [], 0
    for episode, item in compare.load(group).items():
        if episode == "main":
            continue
        lead = ell.metrics(item)["first_lead_s"]
        decisions = item["decisions"]
        before = [d for d in decisions if lead is None or d["t"] < lead]
        decisions_total += len(before)
        clearance[episode] = 0.0 if any(item["body"]) else round(min(
            diagnose.clearance(s) for s in item["states"] if np.hypot(s[0] - s[4], s[1] - s[5]) < 1.0), 3)
        for i, d in enumerate(before):
            rows, best = results._rows(d), chosen(d)
            soft_chosen += best is not None and best["soft"] > 1e-9
            near = 0.0 < d["center_gap"] < 2.0
            feasible = {k: r for k, r in rows.items() if r["total"] is not None}
            if near and best is not None:
                left, right = ([r["total"] for k, r in feasible.items() if side(k[0]) == s] for s in (1, -1))
                if left and right:
                    margins.append(abs(min(left) - min(right)))
                if side(d["target_d"]) != 0:
                    for name in kept:
                        window = before[i:i + 1 + round(float(name) / INTERVAL)]
                        if len(window) == 1 + round(float(name) / INTERVAL):
                            kept[name].append(all(side(w["target_d"]) == side(d["target_d"]) for w in window))
                if group.endswith("per_candidate") and "all_candidates" in d:
                    cruise = [(r[0], r[7]) for r in d["all_candidates"] if r[1] is None]
                    x, y = np.array(cruise).T
                    if np.ptp(x) > 0:
                        slopes.append(float(np.polyfit(x, y, 1)[0]))
                        ends = [r[6] for r in d["all_candidates"] if r[1] is None]
                        spreads.append(max(ends) - min(ends))
            if d["speed_limit"] is not None and best is not None:
                cruise = [r for k, r in feasible.items() if k[1] is None]
                slow.append("cruise_rejected" if not cruise else
                            ("cruise_penalized" if min(cruise, key=lambda r: r["total"])["soft"] > 1e-9 else "other"))
            if "no_feasible" in d["mode"] and i > 0 and "no_feasible" not in before[i - 1]["mode"]:
                history = []
                for previous in reversed(before[:i]):
                    row = chosen(previous)
                    if row is None or row["soft"] <= 1e-9:
                        break
                    history.append(row["soft"])
                onsets.append({"episode": episode, "t": d["t"], "center_gap": d["center_gap"],
                               "soft_before_s": round(len(history) * INTERVAL, 2),
                               "soft_last": None if not history else round(history[0], 4),
                               "soft_max": None if not history else round(max(history), 3)})
        for event in results.switches(item, lead):
            switch_gaps.append(event["center_gap"])
    warned = [o for o in onsets if o["soft_before_s"] > 0.0]
    return {
        "sides": {"decisions": len(margins), "median_cost_margin": median_or_none(margins),
                  "share_margin_below_0.5": mean_or_none(np.array(margins) < 0.5),
                  "same_side_kept_0.3s": mean_or_none(kept["0.3"]), "same_side_kept_1.0s": mean_or_none(kept["1.0"])},
        "switch_center_gap_m": {"median": median_or_none(switch_gaps),
                                "quartiles": None if not switch_gaps else np.round(np.percentile(switch_gaps, (25, 75)), 2).tolist()},
        "front": {"decisions": len(slopes), "slope_median": median_or_none(slopes),
                  "slope_quartiles": None if not slopes else np.round(np.percentile(slopes, (25, 75)), 2).tolist(),
                  "progress_spread_median_m": median_or_none(spreads)},
        "chosen_soft_share": round(soft_chosen / decisions_total, 4),
        "no_feasible": {"onsets": len(onsets), "predicted_beforehand": len(warned),
                        "warning_median_s": median_or_none([o["soft_before_s"] for o in warned]),
                        "warning_at_least_0.3s": sum(o["soft_before_s"] >= 0.3 - 1e-9 for o in warned),
                        "soft_last_median": median_or_none([o["soft_last"] for o in warned]),
                        "events": onsets},
        "slow_with_feasible": {"decisions": len(slow), **{k: slow.count(k) for k in ("cruise_rejected", "cruise_penalized", "other")}},
        "min_clearance_m": {"median": median_or_none(list(clearance.values())),
                            "lowest": min(clearance.items(), key=lambda kv: kv[1])},
    }


if __name__ == "__main__":
    report = {group: analyze_group(group) for group in GROUPS}
    (HERE / "mechanism.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for group, value in report.items():
        print("==", group)
        for key, item in value.items():
            print("  ", key, {k: v for k, v in item.items() if k != "events"} if isinstance(item, dict) else item)
    for group in ("oracle_shared", "oracle_per_candidate"):
        print(group, *report[group]["no_feasible"]["events"], sep="\n   ")
