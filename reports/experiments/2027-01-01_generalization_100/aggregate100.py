"""100 組泛化的統計與診斷，寫入 summary.json、per_episode.csv、paired_comparisons.csv、no_feasible_runs.json、contacts.json。

單場指標沿用 ellipse_size／oracle_shared 的定義；未領先以 21 s 計。比較、檢定與校正依 protocol.json（campaign.FAMILIES）。
所有檢定以場景為單位：每場先彙整成一個數值，再做成對比較；不把同場內的決策當成獨立樣本。

no_feasible 區段的分類（依序判斷，互斥；執行前固定）：
    repeat          前一段 no_feasible 結束後 0.5 s 內再度發生
    accepted        之前連續接受侵入 ≥0.3 s，期間至少有一次存在完全不侵入的可行候選
    accepted_stuck  之前連續接受侵入 ≥0.3 s，期間沒有任何不侵入的可行候選
    short_warning   之前連續接受侵入不足 0.3 s
    sudden          前一次決策選中的候選沒有任何預測侵入
「接受侵入」指選中候選的 0.3～1 s 預測帶有侵入（e>0）。
"""

from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import json
import os
import sys

import numpy as np

import campaign as ca
from campaign import EXPERIMENTS, FAMILIES, GROUPS, HERE, NAMES, SECONDARY, ev, gen, main

sys.path.insert(0, str(EXPERIMENTS / "2026-12-31_rollout_2x2"))
import results  # noqa: E402  （rollout_2x2/results.py）

ell = results.ell
AXES, DT, INTERVAL, SECONDS = ca.sweep.SIZES[ca.SIZE], ell.DT, gen.INTERVAL, 21.0
WARNING, REPEAT, LATER = 0.3, 0.5, 0.5
EPS = 1e-6
LENGTH, WIDTH = main.VEHICLE_GEOMETRY.length, main.VEHICLE_GEOMETRY.width
MEAN_GAMMA = ca.mean_gamma(ev.config_patches("gp")["PAPER_ROLLOUT_OVERTAKING_CONFIG"].relative)
LEVELS = 4


# ---------- 候選 ----------

def table_of(decision: dict, cost: str) -> dict[tuple, dict]:
    """(目標 d, 速度檔位) → 候選；total_base／time／fixed 為同一狀態改用各軟懲罰權重的總成本。"""
    table, level = {}, {}
    for row in decision["table"]:
        c = dict(zip(ca.FIELDS, row))
        target = c["target_d"]
        level[target] = level.get(target, -1) + 1
        c.update(level=level[target], feasible=c["violation"] is None)
        if c["feasible"]:
            soft = {"base": c["raw"], "time": c["weighted"], "fixed": c["raw"] * MEAN_GAMMA}
            if abs(soft[cost] - c["soft"]) > 1e-3 * max(1.0, c["soft"]):
                raise RuntimeError(f"soft cost differs at t={decision['t']}: {soft[cost]} vs {c['soft']}")
            rest = c["total"] - c["soft"]
            c.update(rest=rest, **{f"total_{k}": rest + v for k, v in soft.items()})
        table[(target, c["level"])] = c
    return table


def chosen_key(decision: dict, table: dict) -> tuple | None:
    if "no_feasible" in decision["mode"]:
        return None
    speed = decision["speed_limit"]
    for key, c in table.items():
        if abs(key[0] - decision["target_d"]) < 2e-5 and (
                (speed is None and c["speed_limit"] is None)
                or (speed is not None and c["speed_limit"] is not None and abs(speed - c["speed_limit"]) < 2e-5)):
            return key
    raise RuntimeError(f"chosen candidate not found at t={decision['t']}")


def parse(item: dict, cost: str) -> list[dict]:
    rows = []
    for d in item["decisions"]:
        table = table_of(d, cost)
        key = chosen_key(d, table)
        rows.append({"t": d["t"], "table": table, "key": key, "own": None if key is None else table[key], "gap": d["center_gap"],
                     "feasible": sum(c["feasible"] for c in table.values()), "decision": d})
    return rows


def best(table: dict, cost: str) -> tuple:
    feasible = {k: c for k, c in table.items() if c["feasible"]}
    return min(feasible, key=lambda k: feasible[k][f"total_{cost}"])


def action(old: tuple, new: tuple) -> str:
    if old[0] * new[0] < 0.0:
        return "side"
    if new[1] > old[1]:
        return "slow"
    return "target" if new[0] != old[0] else "faster"


def warned(row: dict) -> bool:
    return row["own"] is not None and row["own"]["first"] is not None


# ---------- 幾何 ----------

def body_gaps(states: np.ndarray) -> np.ndarray:
    """每步兩車車身矩形（0.55×0.30 m）的最短距離；重疊為 0。"""
    def corners(part):
        x, y, yaw = part[:, 0], part[:, 1], part[:, 2]
        front, back = main.VEHICLE_GEOMETRY.rear_axle_to_center + LENGTH / 2, main.VEHICLE_GEOMETRY.rear_axle_to_center - LENGTH / 2
        local = np.array([(front, WIDTH / 2), (back, WIDTH / 2), (back, -WIDTH / 2), (front, -WIDTH / 2)])
        cos, sin = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        return np.stack((x[:, None] + local[:, 0] * cos - local[:, 1] * sin, y[:, None] + local[:, 0] * sin + local[:, 1] * cos), 2)

    def to_edges(points, polygon):
        a, b = polygon[:, None], np.roll(polygon, -1, axis=1)[:, None]
        p, edge = points[:, :, None], b - a
        u = np.clip(np.sum((p - a) * edge, 3) / np.sum(edge**2, 3), 0.0, 1.0)
        return np.linalg.norm(p - a - u[..., None] * edge, axis=3).min(axis=(1, 2))

    first, second = corners(states[:, :4]), corners(states[:, 4:])
    overlap = np.ones(len(states), dtype=bool)          # 分離軸判定，與模擬的車身接觸相同
    for yaw in (states[:, 2], states[:, 6]):
        for axis in (np.stack((np.cos(yaw), np.sin(yaw)), 1), np.stack((-np.sin(yaw), np.cos(yaw)), 1)):
            a, b = (np.einsum("nij,nj->ni", polygon, axis) for polygon in (first, second))
            overlap &= (a.max(1) >= b.min(1) - 1e-12) & (b.max(1) >= a.min(1) - 1e-12)
    return np.where(overlap, 0.0, np.minimum(to_edges(first, second), to_edges(second, first)))


# ---------- 單場 ----------

def episode_metrics(item: dict, rows: list[dict], gaps: np.ndarray) -> dict:
    m = ell.metrics(item)
    lead = m["first_lead_s"]
    before = [r for r in rows if lead is None or r["t"] < lead]
    n = len(before)
    flags = [r["key"] is None for r in rows]
    events = results.switches({**item, "decisions": [{**d, "all_candidates": d["table"]} for d in item["decisions"]]}, lead)
    costs, one_sided, feasible = [], 0, []
    for r in before:
        side = [[c["total"] for k, c in r["table"].items() if c["feasible"] and k[0] * s > 0] for s in (1, -1)]
        one_sided += bool(side[0]) != bool(side[1])
        if side[0] and side[1]:
            costs.append(abs(min(side[0]) - min(side[1])))
        feasible.append(r["feasible"])
    # 時刻恰等於首次領先的決策，既有指標因浮點誤差有時計入；這裡一律只計 t < 首次領先，核對時容許這一次之差。
    at_lead = sum(a["t"] < lead <= b["t"] == lead and a["target_d"] * b["target_d"] < 0
                  for a, b in zip(item["decisions"], item["decisions"][1:])) if lead is not None else 0
    if not 0 <= m["side_switches_before_lead_total"] - len(events) <= at_lead:
        raise RuntimeError("switch count differs")
    contact = m["body_contact_steps"] > 0
    first_contact = item["body_contact_onsets"][0]["step"] if contact else None
    ms = [d["ms"] for d in item["decisions"] if d["model_used"] or item["group"] == "E1"]
    chosen, revised = [r["own"] for r in before if warned(r)], revisions(before)
    return {
        "success": int(m["success"]), "lead": int(lead is not None), "contact": int(contact),
        "outcome": ("success" if m["success"] else "no_lead_contact" if lead is None and contact else "no_lead" if lead is None
                    else "contact_before_lead" if (first_contact + 1) * DT <= lead else "contact_after_lead"),
        "first_lead_s": lead, "first_lead_censored": m["first_lead_censored"],
        "contact_events": m["body_contact_events"], "contact_steps": m["body_contact_steps"],
        "contact_steps_side": m["contact_steps_side"], "contact_steps_longitudinal": m["contact_steps_longitudinal"],
        "contact_steps_before_lead": m["contact_steps_before_lead"], "min_gap_m": round(float(gaps.min()), 4),
        "switches": len(events), "switches_per_s": round(len(events) / (n * INTERVAL), 5),
        "switch_all_rejected": sum(e["kind"] == "all_rejected" for e in events),
        "switch_old_rejected": sum(e["kind"] == "old_rejected" for e in events),
        "switch_cost": sum(e["kind"] == "cost" for e in events),
        "switch_reversed_0.5s": sum(e.get("reversed_after_s", 99.0) <= results.QUICK for e in events),
        "no_feasible_decisions": sum(flags), "no_feasible_before_lead": sum(r["key"] is None for r in before),
        "no_feasible_runs": m["no_feasible_runs"], "no_feasible_seconds": round(sum(flags) * INTERVAL, 2),
        "no_feasible_share": round(sum(flags) / len(flags), 5),
        "decisions": len(rows), "decisions_before_lead": n,
        "slow_share": round(m["slow_share"], 5), "slow_share_feasible": round(m["slow_share_feasible"], 5),
        "feasible_median": float(np.median(feasible)), "feasible_p10": float(np.percentile(feasible, 10)),
        "feasible_low_share": round(float(np.mean([1 <= f <= 5 for f in feasible])), 5),
        "side_cost_gap_median": round(float(np.median(costs)), 4) if costs else None,
        "side_cost_gap_below_0.5": round(float(np.mean(np.array(costs) < 0.5)), 4) if costs else None,
        "one_side_rejected_share": round(one_sided / n, 5),
        "intrusion_share": round(len(chosen) / n, 5), "intrusion_deep_share": round(sum(c["depth"] > 0.1 for c in chosen) / n, 5),
        "intrusion_near_share": round(sum(c["first"] <= 0.5 for c in chosen) / n, 5),
        "model_used_share": round(m["model_used_before_lead"] / n, 5),
        "prediction_revision_median_m": round(float(np.median(revised)), 4), "prediction_revision_p90_m": round(float(np.percentile(revised, 90)), 4),
        "decision_ms_median": round(float(np.median(ms)), 2) if ms else None,
        "decision_ms_p90": round(float(np.percentile(ms, 90)), 2) if ms else None}


def reactions(rows: list[dict], cost: str) -> list[dict]:
    """上一次選擇在這次仍帶侵入時如何處理：accept、avoid（改選較淺）、other，或已被硬剔除 forced。"""
    events = []
    for a, b in zip(rows, rows[1:]):
        if a["key"] is None:
            continue
        previous = b["table"].get(a["key"])
        if previous is None or (previous["feasible"] and previous["first"] is None):
            continue
        if not previous["feasible"]:
            if warned(a):
                events.append({"kind": "forced", "no_feasible": b["key"] is None})
            continue
        now = b["own"]
        kind = "accept" if b["key"] == a["key"] else "avoid" if now["raw"] < previous["raw"] - EPS else "other"
        event = {"kind": kind, "remaining": previous["first"], "depth": previous["depth"], "feasible": b["feasible"], "t": b["t"]}
        if kind == "avoid":
            event.update(action=action(a["key"], b["key"]), base_would_not=b["table"][best(b["table"], "base")]["raw"] > now["raw"] + EPS)
        events.append(event)
    return events


def no_feasible_runs(item: dict, rows: list[dict], gaps: np.ndarray, lead: float | None) -> list[dict]:
    states, body, front_d = item["states"], item["body"], item["front_d"]
    runs, last_end, i = [], None, 0
    while i < len(rows):
        if rows[i]["key"] is not None:
            i += 1
            continue
        end = i
        while end < len(rows) and rows[end]["key"] is None:
            end += 1
        first = i                                        # 之前連續接受侵入的起點
        while first > 0 and warned(rows[first - 1]):
            first -= 1
        segment, previous = rows[first:i], rows[i - 1] if i else None
        t, warning = rows[i]["t"], round((i - first) * INTERVAL, 2)
        clean = [[c for c in r["table"].values() if c["feasible"] and c["first"] is None] for r in segment]
        margins = [min(c["rest"] for c in options) - r["own"]["rest"] for r, options in zip(segment, clean) if options]
        cause = ("repeat" if last_end is not None and t - last_end <= REPEAT + 1e-9 else
                 "sudden" if not segment else "short_warning" if warning < WARNING - 1e-9 else
                 "accepted" if margins else "accepted_stuck")
        # 接受侵入期間第一次改選較淺的候選
        avoid = [e for e in reactions(rows[max(first - 1, 0):i + 1], "") if e["kind"] == "avoid"]
        k = max(round(t / DT) - 1, 0)                    # states[k] 為 t 時刻決策前的狀態
        back = max(k - round(0.5 / DT), 0)
        along, across, yaw = ell.pose(states[k])
        track = [ell.world_to_track(ell.VehicleState(*values), ell.TRACK) for values in (states[k][:4], states[k][4:])]
        violations = [c["violation"] for c in rows[i]["table"].values()]
        stop = min(round(rows[end - 1]["t"] / DT) + round((INTERVAL + LATER) / DT), len(body))
        hit = next((j for j in range(k, stop) if body[j]), None)
        defender = [e for e in item["defender_decisions"] if e[0] <= t + 1e-9]
        kept = None if previous is None else rows[i]["table"].get(previous["key"])
        toward = (front_d[k] - front_d[back]) * np.sign(track[0].d - track[1].d)
        runs.append({
            "group": item["group"], "episode": item["episode"], "t": t, "decisions": end - i, "seconds": round((end - i) * INTERVAL, 2),
            "before_lead": lead is None or t < lead, "cause": cause,
            "along_m": round(along, 3), "across_m": round(across, 3), "yaw_diff_deg": round(yaw, 1), "rho": round(ell.rho(along, across, AXES), 3),
            "alongside": abs(along) < LENGTH, "center_gap": rows[i]["gap"], "speeds": [round(states[k][3], 2), round(states[k][7], 2)],
            "attacker_d": round(track[0].d, 3), "defender_d": round(track[1].d, 3),
            "attacker_target": None if previous is None else previous["decision"]["target_d"],
            "attacker_speed_limit": None if previous is None else previous["decision"]["speed_limit"],
            "defender_mode": defender[-1][1] if defender else None, "defender_target": defender[-1][2] if defender else None,
            "defender_target_changed_s_ago": round(t - defender[-1][0], 2) if defender else None,
            "defender_moved_toward_attacker_0.5s": round(float(toward), 3),
            "last_side_switch_s_ago": next((round(t - rows[j + 1]["t"], 2) for j in range(i - 2, -1, -1)
                                            if rows[j]["key"] and rows[j + 1]["key"] and rows[j]["key"][0] * rows[j + 1]["key"][0] < 0), None),
            "model_used_before": None if previous is None else previous["decision"]["model_used"],
            "feasible_before": [r["feasible"] for r in rows[max(i - 10, 0):i]],
            "violation_earliest_latest": [min(violations), max(violations)],
            "previous_choice_violation": None if kept is None else kept["violation"],
            # 同一候選在相鄰兩次決策（0.06 s）之間，前車 1 s 終點預測的改變；以及前一次選擇在 0.3 s 內離橢圓多近。
            "prediction_revision_d": None if kept is None else round(kept["front_d"] - previous["own"]["front_d"], 3),
            "previous_plan_min_rho": None if previous is None else round(min(ell.rho(*p[:2], AXES) for p in previous["decision"]["plan"][1:]), 3),
            "warning_s": warning, "first_seen_remaining_s": segment[0]["own"]["first"] if segment else None,
            "depth_first_last_max": [segment[0]["own"]["depth"], segment[-1]["own"]["depth"], max(r["own"]["depth"] for r in segment)] if segment else None,
            "last_remaining_s": segment[-1]["own"]["first"] if segment else None,
            "soft_last": segment[-1]["own"]["soft"] if segment else None,
            "clean_share": round(len(margins) / len(segment), 2) if segment else None,
            "clean_margin_min": round(min(margins), 3) if margins else None,
            "clean_margin_first": round(margins[0], 3) if margins else None,
            "feasible_at_first_seen": segment[0]["feasible"] if segment else None,
            "first_avoidance": {"before_s": round(t - avoid[0]["t"], 2), **{key: avoid[0][key] for key in ("action", "remaining", "feasible")}} if avoid else None,
            "avoidances": len(avoid), "contact": hit is not None, "contact_t": None if hit is None else round((hit + 1) * DT, 2),
            "contact_steps": int(sum(body[k:stop])), "min_gap_after": round(float(gaps[k:stop].min()), 4)})
        last_end, i = rows[end - 1]["t"] + INTERVAL, end
    return runs


def contact_rows(item: dict, rows: list[dict], lead: float | None, runs: list[dict]) -> list[dict]:
    result = []
    for event in ell.contact_events(item, AXES):
        recent = [r for r in rows if r["t"] <= event["t"] - DT + 1e-9]
        near = [r for r in runs if r["t"] <= event["t"] and r["t"] + r["seconds"] + LATER >= event["t"]]
        event = {k: v for k, v in event.items() if k not in ("targets_last_0.5s", "plan_min_rho_0.3s")}
        result.append({"group": item["group"], **event, "before_lead": lead is None or event["t"] <= lead,
                       "kind": "side" if abs(event["across_m"]) >= WIDTH else "longitudinal", "attacker_ahead": event["along_m"] > 0.0,
                       "speeds": [round(item["states"][round(event["t"] / DT) - 1][j], 2) for j in (3, 7)],
                       "last_feasible": recent[-1]["feasible"], "no_feasible_cause": near[-1]["cause"] if near else None,
                       "warning_before_no_feasible_s": near[-1]["warning_s"] if near else None})
    return result


def revisions(rows: list[dict]) -> list[float]:
    """同一候選在相鄰兩次決策之間，前車 1 s 終點橫向預測的改變量（絕對值），作為 no_feasible 前改變量的對照。"""
    result = []
    for a, b in zip(rows, rows[1:]):
        kept = None if a["key"] is None else b["table"].get(a["key"])
        if kept is not None and kept["front_d"] is not None and a["own"]["front_d"] is not None:
            result.append(abs(kept["front_d"] - a["own"]["front_d"]))
    return result


def same_state(rows: list[dict]) -> dict:
    """原版權重所在的狀態下，只換權重會改選哪一條（單步）。"""
    count = dict.fromkeys(("decisions", "time_changed", "fixed_changed", "time_lower", "fixed_lower", "time_fixed_differ"), 0)
    for r in rows:
        if r["key"] is None:
            continue
        picks = {c: best(r["table"], c) for c in ("time", "fixed")}
        for c, pick in picks.items():
            if r["table"][pick][f"total_{c}"] >= r["table"][r["key"]][f"total_{c}"] - EPS:
                picks[c] = r["key"]
            count[f"{c}_changed"] += picks[c] != r["key"]
            count[f"{c}_lower"] += r["table"][picks[c]]["raw"] < r["own"]["raw"] - EPS
        count["decisions"] += 1
        count["time_fixed_differ"] += picks["time"] != picks["fixed"]
    return count


def edge_rows(rows: list[dict], states: list) -> list[tuple]:
    """首次領先前、中心縱向差 1 m 內的每對相鄰決策：前一次計畫在 0.3 s 硬限制內的最小 ρ，以及下一次決策時（0.06 s 後）
    實際 ρ 減預測 ρ；另記下一次是否 no_feasible、前一次選擇是否不帶侵入。（看過結果後加入的說明用診斷。）"""
    result, step = [], round(INTERVAL / DT)
    for a, b in zip(rows, rows[1:]):
        if a["key"] is None or abs(a["gap"]) > 1.0:
            continue
        plan, k = a["decision"]["plan"], max(round(a["t"] / DT) - 1, 0)
        actual = ell.rho(*ell.pose(states[k + step])[:2], AXES)
        result.append((b["key"] is None, a["own"]["first"] is None, min(ell.rho(*p[:2], AXES) for p in plan[1:]),
                       actual - ell.rho(*plan[step][:2], AXES)))
    return result


def edge_summary(rows: list[tuple]) -> dict:
    lost, clean, closest, error = np.array(rows, dtype=float).T
    sudden, near = (lost == 1) & (clean == 1), closest < 1.05
    middle = lambda v: round(float(np.median(v)), 4) if len(v) else None  # noqa: E731
    return {"decisions": len(lost), "sudden": int(sudden.sum()),
            "plan_min_rho_median": {"before_sudden": middle(closest[sudden]), "otherwise": middle(closest[lost == 0])},
            "rho_error_0.06s_median": {"before_sudden": middle(error[sudden]), "otherwise": middle(error[lost == 0])},
            "near_edge_share": round(float(near.mean()), 4), "no_feasible_next_if_near_edge": round(float(lost[near].mean()), 4),
            "no_feasible_next_otherwise": round(float(lost[~near].mean()), 4)}


def analyse(name: str, episode: str) -> dict:
    item = ca.read(ca.path_of(name, episode))
    rows, gaps = parse(item, GROUPS[name].cost), body_gaps(np.asarray(item["states"]))
    if np.any((gaps == 0.0) != np.asarray(item["body"])):
        raise RuntimeError(f"{name}/{episode}: body distance disagrees with recorded contact")
    m = episode_metrics(item, rows, gaps)
    lead = m["first_lead_s"]
    before = [r for r in rows if lead is None or r["t"] < lead]
    runs = no_feasible_runs(item, rows, gaps, lead)
    if len(runs) != m["no_feasible_runs"]:
        raise RuntimeError("no_feasible run count differs")
    histogram = np.bincount([r["feasible"] for r in before], minlength=29).tolist()
    return {"group": name, "episode": episode, "metrics": m, "runs": runs, "contacts": contact_rows(item, rows, lead, runs),
            "reactions": [{k: e.get(k) for k in ("kind", "remaining", "action", "no_feasible", "base_would_not")} for e in reactions(before, "")],
            "same_state": same_state(before) if GROUPS[name].cost == "base" else None, "feasible_histogram": histogram,
            "edge": edge_rows(before, item["states"])}


# ---------- 統計 ----------

def holm(values: list[float | None]) -> list[float | None]:
    """差值全為 0 的比較沒有檢定量，視為 p=1 並計入比較數。"""
    p = np.array([1.0 if v is None else v for v in values])
    order, adjusted, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return [round(float(v), 5) for v in adjusted]


def sign_flip_p(values: np.ndarray, draws: int = 20000) -> float:
    """平均值為 0 的對稱虛無假設下的雙尾置換檢定。"""
    if not np.any(values):
        return 1.0
    signs = np.random.default_rng(20270101).choice((-1.0, 1.0), size=(draws, len(values)))
    extreme = np.sum(np.abs(signs @ values) >= abs(values.sum()) - 1e-9)
    return round(float((extreme + 1) / (draws + 1)), 5)


LOWER_IS_BETTER = {"success": False, "min_gap_m": False}


def paired_rows(table: dict) -> list[dict]:
    rows = []
    for family, pairs in FAMILIES.items():
        for endpoint in ("success", *SECONDARY):
            block = []
            for first, second in pairs:
                a, b = table[endpoint][first], table[endpoint][second]
                diff = np.round(b - a, 9)
                better = diff < 0 if LOWER_IS_BETTER.get(endpoint, True) else diff > 0
                improved, same = int(better.sum()), int(np.sum(diff == 0))
                worse = len(diff) - improved - same
                p = gen.exact_binomial_p(worse, improved) if endpoint == "success" else gen.wilcoxon_p(diff)
                block.append({"family": family, "endpoint": endpoint, "first": first, "second": second,
                              "first_mean": round(float(a.mean()), 4), "second_mean": round(float(b.mean()), 4),
                              "improved": improved, "same": same, "worse": worse,
                              "mean_diff": round(float(diff.mean()), 4), "ci_low": gen.boot_ci(diff)[0], "ci_high": gen.boot_ci(diff)[1],
                              "median_diff": round(float(np.median(diff)), 4), "p": p})
            for row, adjusted in zip(block, holm([r["p"] for r in block])):
                row["p_holm_family"] = adjusted
            rows += block
    primary = [r for r in rows if r["endpoint"] == "success"]
    for row, adjusted in zip(primary, holm([r["p"] for r in primary])):
        row["p_holm_all"] = adjusted
    return rows


def lead_when_both_succeed(table: dict) -> list[dict]:
    rows = []
    for family, pairs in FAMILIES.items():
        for first, second in pairs:
            both = (table["success"][first] == 1) & (table["success"][second] == 1)
            a, b = (table["first_lead_censored"][n][both] for n in (first, second))
            diff = np.round(b - a, 9)
            rows.append({"family": family, "endpoint": "first_lead_both_success", "first": first, "second": second,
                         "episodes": int(both.sum()), "first_mean": round(float(a.mean()), 4), "second_mean": round(float(b.mean()), 4),
                         "improved": int(np.sum(diff < 0)), "same": int(np.sum(diff == 0)), "worse": int(np.sum(diff > 0)),
                         "mean_diff": round(float(diff.mean()), 4), "ci_low": gen.boot_ci(diff)[0], "ci_high": gen.boot_ci(diff)[1],
                         "median_diff": round(float(np.median(diff)), 4), "p": gen.wilcoxon_p(diff)})
    for family in FAMILIES:
        block = [r for r in rows if r["family"] == family]
        for row, adjusted in zip(block, holm([r["p"] for r in block])):
            row["p_holm_family"] = adjusted
    return rows


def contrasts() -> dict[str, dict[str, float]]:
    """12 組（不含 baseline）的合併效果與交互作用；每場算出一個對比值。"""
    sign = {"model": {"gp": -1, "oracle": 1}, "rollout": {"shared": -1, "per_candidate": 1},
            "time_vs_base": {"base": -1, "time": 1, "fixed": 0}, "fixed_vs_base": {"base": -1, "time": 0, "fixed": 1},
            "time_vs_fixed": {"base": 0, "time": 1, "fixed": -1}}
    value = lambda name, factor: sign[factor][getattr(GROUPS[name], factor if factor in ("model", "rollout") else "cost")]  # noqa: E731
    result = {}
    def add(label, factors):
        raw = {n: float(np.prod([value(n, f) for f in factors])) for n in NAMES if n != "E1"}
        # 主效應為兩側平均之差；交互作用為差中差，其餘因子取平均。
        free = 1
        if "model" not in factors:
            free *= 2
        if "rollout" not in factors:
            free *= 2
        if all(f in ("model", "rollout") for f in factors):
            free *= 3
        result[label] = {n: v / free for n, v in raw.items()}
    for f in ("model", "rollout", "time_vs_base", "fixed_vs_base", "time_vs_fixed"):
        add(f, (f,))
    add("model x rollout", ("model", "rollout"))
    for f in ("time_vs_base", "fixed_vs_base", "time_vs_fixed"):
        add(f"rollout x {f}", ("rollout", f))
        add(f"model x {f}", ("model", f))
        add(f"model x rollout x {f}", ("model", "rollout", f))
    return result


def factorial(table: dict) -> dict:
    result = {}
    for endpoint in ("success", *SECONDARY):
        for label, weights in contrasts().items():
            values = sum(w * table[endpoint][n] for n, w in weights.items())
            result.setdefault(label, {})[endpoint] = {
                "estimate": round(float(values.mean()), 4), "ci": gen.boot_ci(values), "p": sign_flip_p(np.round(values, 9))}
    return result


def aggregate(ms: list[dict], histogram: np.ndarray) -> dict:
    column = lambda key: np.array([m[key] for m in ms if m[key] is not None], dtype=float)  # noqa: E731
    total = lambda key: int(column(key).sum())  # noqa: E731
    middle = lambda values: None if not len(values) else round(float(np.median(values)), 3)  # noqa: E731
    wins = [m for m in ms if m["success"]]
    decisions = total("decisions_before_lead")
    cumulative = np.cumsum(histogram) / histogram.sum()
    return {
        "episodes": len(ms), "success": len(wins), "success_ci": gen.wilson(len(wins), len(ms)),
        "outcomes": {k: sum(m["outcome"] == k for m in ms) for k in
                     ("success", "no_lead", "no_lead_contact", "contact_before_lead", "contact_after_lead")},
        "lead": total("lead"), "no_lead": len(ms) - total("lead"), "contact_episodes": total("contact"),
        "contact_events": total("contact_events"), "contact_steps": total("contact_steps"),
        "contact_steps_side": total("contact_steps_side"), "contact_steps_longitudinal": total("contact_steps_longitudinal"),
        "contact_steps_before_lead": total("contact_steps_before_lead"),
        "min_gap_median_m": middle(column("min_gap_m")), "min_gap_p10_m": round(float(np.percentile(column("min_gap_m"), 10)), 3),
        "first_lead_censored_median": middle(column("first_lead_censored")), "first_lead_censored_mean": round(float(column("first_lead_censored").mean()), 3),
        "first_lead_success_median": middle(np.array([m["first_lead_s"] for m in wins])),
        "switches": total("switches"), "switches_per_s_mean": round(float(column("switches_per_s").mean()), 4),
        "switch_reasons": {k: total(f"switch_{k}") for k in ("all_rejected", "old_rejected", "cost")}, "switch_reversed_0.5s": total("switch_reversed_0.5s"),
        "no_feasible_episodes": int(np.sum(column("no_feasible_decisions") > 0)), "no_feasible_runs": total("no_feasible_runs"),
        "no_feasible_decisions": total("no_feasible_decisions"), "no_feasible_before_lead": total("no_feasible_before_lead"),
        "no_feasible_seconds": round(total("no_feasible_decisions") * INTERVAL, 1),
        "no_feasible_share": round(total("no_feasible_decisions") / total("decisions"), 5),
        "slow_share_mean": round(float(column("slow_share").mean()), 4), "slow_share_feasible_mean": round(float(column("slow_share_feasible").mean()), 4),
        "feasible_quantiles": {f"p{q}": int(np.searchsorted(cumulative, q / 100)) for q in (10, 25, 50, 75, 90)},
        "feasible_1_to_5_share": round(float(histogram[1:6].sum() / decisions), 4), "feasible_histogram": histogram.tolist(),
        "side_cost_gap_median": middle(column("side_cost_gap_median")), "side_cost_gap_below_0.5": round(float(column("side_cost_gap_below_0.5").mean()), 4),
        "one_side_rejected_share": round(float(column("one_side_rejected_share").mean()), 4),
        "intrusion_share": round(float(column("intrusion_share").mean()), 4), "intrusion_deep_share": round(float(column("intrusion_deep_share").mean()), 4),
        "intrusion_near_share": round(float(column("intrusion_near_share").mean()), 4),
        "model_used_share": round(float(column("model_used_share").mean()), 4),
        "prediction_revision_median_m": middle(column("prediction_revision_median_m")), "prediction_revision_p90_m": middle(column("prediction_revision_p90_m")),
        "decision_ms_median": middle(column("decision_ms_median")), "decision_ms_p90": middle(column("decision_ms_p90"))}


CAUSES = ("accepted", "accepted_stuck", "short_warning", "sudden", "repeat")


def run_summary(runs: list[dict]) -> dict:
    """no_feasible 區段的成因；另列每場至少一段屬於該成因的場數（以場景為單位）。"""
    def middle(values):
        values = [v for v in values if v is not None]
        return round(float(np.median(values)), 3) if values else None
    first = {}
    for r in runs:
        first.setdefault(r["episode"], r["cause"])
    primary = [r for r in runs if r["cause"] != "repeat"]
    seen = [r for r in primary if r["warning_s"] > 0.0]
    return {"runs": len(runs), "before_lead": sum(r["before_lead"] for r in runs), "episodes": len(first),
            "causes": {c: sum(r["cause"] == c for r in runs) for c in CAUSES},
            "causes_before_lead": {c: sum(r["cause"] == c and r["before_lead"] for r in runs) for c in CAUSES},
            "episodes_by_cause": {c: len({r["episode"] for r in runs if r["cause"] == c}) for c in CAUSES},
            "first_run_cause": {c: sum(v == c for v in first.values()) for c in CAUSES},
            "seconds_median": middle([r["seconds"] for r in runs]), "seconds_max": max((r["seconds"] for r in runs), default=None),
            "alongside": sum(r["alongside"] for r in runs), "contact": sum(r["contact"] for r in runs),
            "contact_by_cause": {c: sum(r["cause"] == c and r["contact"] for r in runs) for c in CAUSES},
            "primary_runs": len(primary), "warning_median_s": middle([r["warning_s"] for r in primary]),
            "previous_feasible_median": middle([r["feasible_before"][-1] if r["feasible_before"] else None for r in primary]),
            "first_seen_remaining_median_s": middle([r["first_seen_remaining_s"] for r in seen]),
            "feasible_at_first_seen_median": middle([r["feasible_at_first_seen"] for r in seen]),
            "depth_last_median": middle([r["depth_first_last_max"][1] for r in seen]),
            "depth_last_below_0.02": sum(r["depth_first_last_max"][1] < 0.02 for r in seen),
            "clean_margin_min_median": middle([r["clean_margin_min"] for r in seen]),
            "with_avoidance": sum(r["avoidances"] > 0 for r in seen),
            "first_avoidance_before_median_s": middle([r["first_avoidance"] and r["first_avoidance"]["before_s"] for r in seen]),
            "first_avoidance_feasible_median": middle([r["first_avoidance"] and r["first_avoidance"]["feasible"] for r in seen]),
            "defender_moved_toward_0.05m": sum(r["defender_moved_toward_attacker_0.5s"] > 0.05 for r in primary),
            "side_switch_within_0.5s": sum((r["last_side_switch_s_ago"] or 99.0) <= 0.5 for r in primary),
            "prediction_revision_abs_median_m": middle([None if r["prediction_revision_d"] is None else abs(r["prediction_revision_d"]) for r in primary]),
            "previous_plan_min_rho_median": middle([r["previous_plan_min_rho"] for r in primary]),
            "model_not_used_before": sum(not r["model_used_before"] for r in primary)}


def reaction_summary(events: list[dict]) -> dict:
    open_ = [e for e in events if e["kind"] != "forced"]
    avoid = [e for e in open_ if e["kind"] == "avoid"]
    bins = ((0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.8), (0.8, 1.01))
    return {"known_intrusion": len(open_), "avoid": len(avoid), "avoid_share": round(len(avoid) / len(open_), 4) if open_ else None,
            "actions": {k: sum(e["action"] == k for e in avoid) for k in ("slow", "side", "target", "faster")},
            "avoid_base_would_not": sum(bool(e["base_would_not"]) for e in avoid),
            "forced": sum(e["kind"] == "forced" for e in events), "forced_no_feasible": sum(bool(e["no_feasible"]) for e in events),
            "avoid_share_by_remaining": {f"{a:g}-{min(b, 1.0):g}": (lambda g: [len(g), round(float(np.mean([e["kind"] == "avoid" for e in g])), 3) if g else None])(
                [e for e in open_ if a < e["remaining"] <= b]) for a, b in bins}}


def contact_summary(rows: list[dict]) -> dict:
    return {"events": len(rows), "episodes": len({r["episode"] for r in rows}), "steps": sum(r["steps"] for r in rows),
            "side": sum(r["kind"] == "side" for r in rows), "before_lead": sum(r["before_lead"] for r in rows),
            "attacker_responsible": sum(r["attacker_responsible"] for r in rows), "defender_responsible": sum(r["defender_responsible"] for r in rows),
            "attacker_ahead": sum(r["attacker_ahead"] for r in rows), "after_no_feasible": sum(r["no_feasible_cause"] is not None for r in rows),
            "feasible_at_last_decision": sum(r["last_feasible"] > 0 for r in rows),
            "predicted_inside_ellipse": sum(r.get("predicted_rho_at_contact", 9.0) < 1.0 for r in rows),
            "rho_median": round(float(np.median([r["rho"] for r in rows])), 3) if rows else None,
            "yaw_diff_abs_median_deg": round(float(np.median([abs(r["yaw_diff_deg"]) for r in rows])), 1) if rows else None}


def _episodes(items: list[dict], scenes: dict) -> dict:
    """依場景條件分組的成功場數（描述用，不檢定）。"""
    result = {}
    for item in items:
        for key, value in gen._groups(scenes[item["episode"]]).items():
            cell = result.setdefault(key, {}).setdefault(value, {}).setdefault(item["group"], [0, 0])
            cell[0] += item["metrics"]["success"]
            cell[1] += 1
    return result


def write_lines(path, rows: list[dict]) -> None:
    path.write_text("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n]\n", encoding="utf-8")


def summarize(names=NAMES, episodes=None) -> None:
    scenes = ca.scenarios()
    episodes = episodes or sorted(scenes)
    jobs = list(product(names, episodes))
    with ProcessPoolExecutor(min(16, os.cpu_count())) as pool:
        items = list(pool.map(analyse, [n for n, _ in jobs], [e for _, e in jobs], chunksize=8))
    by = {n: [i for i in items if i["group"] == n] for n in names}
    keys = ("success", *SECONDARY)
    table = {k: {n: np.array([i["metrics"][k] for i in by[n]], dtype=float) for n in names} for k in keys}
    pairs = [*paired_rows(table), *lead_when_both_succeed(table)]
    runs, contacts = ([r for i in items for r in i[k]] for k in ("runs", "contacts"))
    summary = {
        "groups": {n: {"model": GROUPS[n].model, "rollout": GROUPS[n].rollout, "cost": GROUPS[n].cost,
                       **aggregate([i["metrics"] for i in by[n]], np.sum([i["feasible_histogram"] for i in by[n]], axis=0))} for n in names},
        "pooled_effects_and_interactions": factorial(table),
        "no_feasible": {n: run_summary([r for r in runs if r["group"] == n]) for n in names},
        "edge_grazing_before_lead": {n: edge_summary([e for i in by[n] for e in i["edge"]]) for n in names},
        "reactions_before_lead": {n: reaction_summary([e for i in by[n] for e in i["reactions"]]) for n in names},
        "contacts": {n: contact_summary([r for r in contacts if r["group"] == n]) for n in names},
        "same_state_weights": {n: {k: int(sum(i["same_state"][k] for i in by[n])) for k in by[n][0]["same_state"]}
                               for n in names if GROUPS[n].cost == "base"},
        "failures_per_scenario": {e: [i["group"] for i in items if i["episode"] == e and not i["metrics"]["success"]] for e in episodes},
        "success_by_condition": _episodes(items, scenes)}
    if (HERE / "timing.json").exists():
        summary["timing"] = json.loads((HERE / "timing.json").read_text(encoding="utf-8"))
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    write_lines(HERE / "no_feasible_runs.json", runs)
    write_lines(HERE / "contacts.json", contacts)
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        scene_keys = ("front_speed", "attacker_speed", "initial_gap", "origin", "origin_curvature")
        writer.writerow(["group", "episode", *scene_keys, *items[0]["metrics"]])
        for i in items:
            writer.writerow([i["group"], i["episode"], *(round(scenes[i["episode"]][k], 4) for k in scene_keys), *i["metrics"].values()])
    with (HERE / "paired_comparisons.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, ["family", "endpoint", "first", "second", "episodes", "first_mean", "second_mean", "improved", "same",
                                         "worse", "mean_diff", "ci_low", "ci_high", "median_diff", "p", "p_holm_family", "p_holm_all"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows({"episodes": len(episodes), **r} for r in pairs)


if __name__ == "__main__":
    summarize()
