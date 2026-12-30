"""兩階段推演 V1 的彙整：閉迴路指標、分支統計、預計減速是否執行、計算時間。由 evaluate.py analyze 呼叫。

原版＝mode none（與 12/29 own_staged_h0.3_w300 逐項相同，另有逐步車速）；V1＝mode decel。
時間：第 k 步在 t=k·dt 決策後車輛前進，因此第 k 筆逐步紀錄對應 t=(k+1)·dt。
"""

import csv
import json

import numpy as np

import evaluate as ev

HERE, dp, pc, st = ev.HERE, ev.dp, ev.pc, ev.st
DT, INTERVAL, WIDTH = 0.02, 0.06, 0.30
DUE = 5                      # 選中分支 B 後第 5 次決策＝+0.30 s，即計畫開始減速的時間
NAMES = {"none": "original", "decel": "v1"}
OUTCOMES = ("executed", "partial", "deferred", "dropped", "no_feasible", "gp_off", "end")
side = dp.ev._side


def _median(values):
    return None if len(values) == 0 else round(float(np.median(values)), 4)


def _share(part, whole):
    return None if whole == 0 else round(part / whole, 4)


# ---------- 閉迴路指標 ----------

def contact_steps(item: dict) -> dict:
    """接觸步數依該次接觸起點的方向歸類（|Δn| ≥ 車身寬為側面）。"""
    body, result = item["steps"]["body"], {"contact_steps_side": 0, "contact_steps_longitudinal": 0}
    for onset in item["body_contact_onsets"]:
        end = onset["step"]
        while end < len(body) and body[end]:
            end += 1
        result["contact_steps_side" if abs(onset["across_m"]) >= WIDTH else "contact_steps_longitudinal"] += end - onset["step"]
    if sum(result.values()) != item["body_contact_steps"]:
        raise RuntimeError(f"{item['episode']}: contact steps do not add up")
    return result


def episode_metrics(item: dict) -> dict:
    m = dp.episode_metrics(item)
    lead = m["first_lead_s"]
    before = [d for d in item["decisions"] if lead is None or d["t"] < lead]
    steps = len(item["steps"]["att_v"]) if lead is None else round(lead / DT)
    m.update(contact_steps(item))
    m.update({
        "success": pc._success(m),
        "side_switches_before_lead_total": sum(m[f"side_switches_before_lead_{c}"] for c in dp.ev.SWITCH_CLASSES),
        "no_feasible_before_lead": sum("no_feasible" in d["mode"] for d in before),
        "feasible_median_before_lead": float(np.median([d["feasible_count"] for d in before])),
        "feasible_1_to_3_before_lead": sum(1 <= d["feasible_count"] <= 3 for d in before),
        "slow_requests_before_lead": sum(d["speed_limit"] is not None for d in before),
        "attacker_speed_mean_before_lead": round(float(np.mean(item["steps"]["att_v"][:steps])), 4)})
    return m


def aggregate(ms: dict[str, dict]) -> dict:
    values = list(ms.values())
    result = dp._aggregate(values)
    success = [m for m in values if m["success"]]
    total = lambda key: int(sum(m[key] for m in values))  # noqa: E731
    seconds = result["decisions_before_lead"] * INTERVAL
    result.update({
        "success": len(success), "success_rate": round(len(success) / len(values), 3),
        "failed_episodes": sorted(e for e, m in ms.items() if not m["success"]),
        "success_first_lead_median_s": _median([m["first_lead_s"] for m in success]),
        "side_switches_per_s_before_lead": round(result["side_switches_before_lead_total"] / seconds, 3),
        **{key: total(key) for key in ("contact_steps_side", "contact_steps_longitudinal", "no_feasible_before_lead",
                                       "feasible_1_to_3_before_lead", "slow_requests_before_lead")},
        "episodes_with_no_feasible": sum(m["no_feasible"] > 0 for m in values),
        "feasible_median_of_episodes": _median([m["feasible_median_before_lead"] for m in values])})
    result["slow_request_share_before_lead"] = _share(result["slow_requests_before_lead"], result["decisions_before_lead"])
    result["feasible_1_to_3_share_before_lead"] = _share(result["feasible_1_to_3_before_lead"],
                                                        result["decisions_before_lead"])
    return result


def paired(first: dict[str, dict], second: dict[str, dict]) -> dict:
    """second（V1）相對 first（原版）逐組較少／相同／較多與符號檢定 p；沿用 12/28，再加本實驗的項目。"""
    result = st._paired(first, second)
    episodes = sorted(set(first) & set(second))
    keys = {key: (lambda m, key=key: m[key]) for key in (
        "contact_steps_side", "contact_steps_longitudinal", "no_feasible_before_lead", "attacker_speed_mean_before_lead")}
    keys["slow_request_share_before_lead"] = lambda m: m["slow_requests_before_lead"] / m["decisions_before_lead"]
    keys["feasible_1_to_3_share_before_lead"] = lambda m: m["feasible_1_to_3_before_lead"] / m["decisions_before_lead"]
    keys["side_switches_per_decision"] = lambda m: m["side_switches_before_lead_total"] / m["decisions_before_lead"]
    for name, value in keys.items():
        diff = [value(second[e]) - value(first[e]) for e in episodes]
        lower, higher = sum(d < 0 for d in diff), sum(d > 0 for d in diff)
        result[name] = {"lower": lower, "same": len(diff) - lower - higher, "higher": higher,
                        "sign_test_p": pc._sign_p(lower, higher)}
    leads = [(first[e]["first_lead_s"], second[e]["first_lead_s"]) for e in episodes]
    result["first_lead_diff_median_s"] = _median([b - a for a, b in leads if a is not None and b is not None])
    return result


# ---------- 分支統計 ----------

def change_kind(record: dict) -> str:
    """只看 A 的選擇 → 實際選擇：換到另一側／同側（含中心線）換目標／同目標但較快或較慢的速度要求。"""
    (old_d, _), (new_d, _) = record["only_a"], record["chosen"]
    if record["only_a"] == record["chosen"]:
        return "same"
    if old_d != new_d:
        return "other_side" if side(old_d) * side(new_d) < 0 else "other_target_same_side"
    return "faster_speed" if record["level"] < record["only_a_level"] else "slower_speed"


def outcome(record: dict, later: dict | None) -> str:
    """計畫開始減速的時刻，實際送出的速度要求。等級越大越慢。"""
    if later is None:
        return "end"
    if not later["gp"]:
        return "gp_off"
    if not later["feasible"]:
        return "no_feasible"
    if later["level"] >= record["level_b"]:
        return "executed"
    if later["level"] > record["level"]:
        return "partial"
    return "deferred" if later["branch"] == "B" else "dropped"


def sent_level(record: dict) -> int:
    """實際送出的速度等級；GP 未啟用的決策沒有記等級，有速度要求就算 1。"""
    return record["level"] if record["gp"] else int(record["chosen"][1] is not None)


def slow_runs(item: dict, lead: float | None) -> list[int]:
    """首次領先前，連續送出減速要求的決策數。"""
    result, count = [], 0
    for d in item["decisions"]:
        if lead is not None and d["t"] >= lead:
            break
        if d["speed_limit"] is not None:
            count += 1
        elif count:
            result.append(count)
            count = 0
    return result + ([count] if count else [])


def is_b(record: dict) -> bool:
    return record["gp"] and record["feasible"] and record["branch"] == "B"


def streaks(records: list[dict]) -> list[dict]:
    """連續選中 B、而實際速度要求沒有變慢的區段；結束原因看下一次決策（與區段最後一次相比）。"""
    result, i = [], 0
    while i < len(records):
        if not is_b(records[i]):
            i += 1
            continue
        j = i
        while j + 1 < len(records) and is_b(records[j + 1]) and records[j + 1]["level"] <= records[j]["level"]:
            j += 1
        after = records[j + 1] if j + 1 < len(records) else None
        result.append({"start": i, "stop": j, "count": j - i + 1, "span_s": round((j - i) * INTERVAL, 2),
                       "end": outcome(records[j], after)})
        i = j + 1
    return result


def branch_rows(item: dict, lead: float | None) -> tuple[list[dict], list[dict]]:
    records, att, front = item["branch_records"], item["steps"]["att_v"], item["steps"]["front_v"]
    runs = streaks(records)
    by_index = {i: (number, run) for number, run in enumerate(runs) for i in range(run["start"], run["stop"] + 1)}
    rows = []
    for i, r in enumerate(records):
        if not r["gp"]:
            continue
        step = round(r["t"] / DT)
        if step > 0 and abs(att[step - 1] - r["v"]) > 1e-4:
            raise RuntimeError(f"{item['episode']} t={r['t']}: step log and decision log disagree")
        later = records[i + DUE] if i + DUE < len(records) else None
        if later is not None and abs(later["t"] - r["t"] - 0.3) > 1e-6:
            raise RuntimeError(f"{item['episode']} t={r['t']}: decisions are not evenly spaced")
        row = {"episode": item["episode"], "t": r["t"], "before_lead": lead is None or r["t"] < lead, "gap": r["gap"],
               "feasible": r["feasible"], "branch": r["branch"], "b_available": r["level_b"] is not None,
               "target_d": r["chosen"][0], "speed_limit": r["chosen"][1], "level": r["level"], "v_b": r["v_b"],
               "level_b": r["level_b"], "v": r["v"], "front_v": r["front_v"], "front_v_split_pred": r["front_v_split"],
               "front_v_split_actual": front[step + 14] if step + 14 < len(front) else None,
               "only_a_d": None if r["only_a"] is None else r["only_a"][0],
               "only_a_speed": None if r["only_a"] is None else r["only_a"][1],
               "change": "none_feasible" if r["only_a"] is None else change_kind(r),
               "previous_d": r["previous"][0], "v_a_1s": r["speeds_a"][2],
               "v_b_1s": None if r["speeds_b"] is None else r["speeds_b"][2],
               "v_actual_1s": att[step + 49] if step + 49 < len(att) else None}
        cand = next(c for c in r["cands"] if c[:2] == r["chosen"])
        row.update(cost_a=cand[3], cost_b=cand[4], soft_a=cand[5], soft_b=cand[6])
        best_a = next((c for c in r["cands"] if c[:2] == r["only_a"]), None)
        row.update(only_a_soft=None if best_a is None else best_a[5],
                   cands_with_b=sum(c[4] is not None for c in r["cands"]),
                   cands_b_cheaper=sum(c[4] is not None and c[4] < c[3] for c in r["cands"]),
                   slowing_cost=[c[4] - c[3] for c in r["cands"] if c[4] is not None and c[5] == 0.0 and c[6] == 0.0])
        if is_b(r):
            number, run = by_index[i]
            wait = next((k for k, x in enumerate(records[i + 1:], 1) if sent_level(x) >= r["only_a_level"]), None)
            row.update(postponed=r["only_a_level"] > r["level"],   # 只看 A 會送出較慢的速度等級
                       postponed_wait_s=None if wait is None else round(wait * INTERVAL, 2))
            slowed = [sent_level(x) > r["level"] for x in records[i + 1:i + 17]]   # 之後 0.96 s 內
            row.update(outcome=outcome(r, later), slowed_within_0_3s=any(slowed[:DUE]), slowed_within_1s=any(slowed),
                       kept_target_at_due=None if later is None else later["chosen"][0] == r["chosen"][0],
                       streak=number, streak_span_s=run["span_s"], streak_position_s=round((i - run["start"]) * INTERVAL, 2))
        rows.append(row)
    for run in runs:
        first = records[run["start"]]
        run.update(episode=item["episode"], t=first["t"], before_lead=lead is None or first["t"] < lead)
    return rows, runs


def branch_summary(rows: list[dict], runs: list[dict]) -> dict:
    feasible = [r for r in rows if r["feasible"]]
    available = [r for r in feasible if r["b_available"]]
    chosen = [r for r in feasible if r["branch"] == "B"]
    changed = [r for r in feasible if r["change"] != "same"]
    count = lambda items, key, value: sum(r[key] == value for r in items)  # noqa: E731
    kinds = ("other_side", "other_target_same_side", "faster_speed", "slower_speed")
    crosses = lambda d, r: side(d) * side(r["previous_d"]) < 0  # noqa: E731
    due = [r for r in chosen if r["outcome"] in ("executed", "partial", "deferred", "dropped", "no_feasible")]
    result = {
        "gp_decisions": len(rows), "gp_no_feasible": len(rows) - len(feasible),
        "chosen_b": len(chosen), "chosen_b_share_of_gp": _share(len(chosen), len(rows)),
        "b_available": len(available), "chosen_b_share_of_available": _share(len(chosen), len(available)),
        "chosen_b_by_level": {f"{a}->{b}": sum(r["level"] == a and r["level_b"] == b for r in chosen)
                              for a in range(3) for b in range(a + 1, 4)},
        "gain_median": _median([r["cost_a"] - r["cost_b"] for r in chosen]),
        "soft_a_median": _median([r["soft_a"] for r in chosen]), "soft_b_median": _median([r["soft_b"] for r in chosen]),
        "changed": len(changed), "changed_share_of_gp": _share(len(changed), len(rows)),
        "changed_kinds": {kind: count(changed, "change", kind) for kind in kinds},
        "changed_with_b": count(changed, "branch", "B"),
        # 改變決策時，速度等級由只看 A 的選擇變快或變慢（含換目標者）
        "side_switch_steps_only_a": sum(crosses(r["only_a_d"], r) for r in feasible),
        "side_switch_steps_actual": sum(crosses(r["target_d"], r) for r in feasible),
        "slow_request_steps_only_a": sum(r["only_a_speed"] is not None for r in feasible),
        "slow_request_steps_actual": sum(r["speed_limit"] is not None for r in feasible),
        "slow_now_replaced_by_cruise": sum(r["only_a_speed"] is not None and r["speed_limit"] is None for r in changed),
        "cruise_replaced_by_slow_now": sum(r["only_a_speed"] is None and r["speed_limit"] is not None for r in changed),
        "outcome_at_0.3s": {name: count(chosen, "outcome", name) for name in OUTCOMES},
        "outcome_known": len(due),
        "outcome_share": {name: _share(count(due, "outcome", name), len(due)) for name in OUTCOMES[:5]},
        "slowed_within_0.3s_share": _share(sum(r["slowed_within_0_3s"] for r in chosen), len(chosen)),
        "slowed_within_1s_share": _share(sum(r["slowed_within_1s"] for r in chosen), len(chosen)),
        "never_slowed_within_1s": sum(not r["slowed_within_1s"] for r in chosen),
        "not_slow_at_due": {f"{name}_{'slowed_earlier' if early else 'never_slowed'}": sum(
            r["outcome"] == name and r["slowed_within_0_3s"] == early for r in due)
            for name in ("deferred", "dropped") for early in (True, False)},
        # 只看 A 會立刻送出較慢等級、V1 改選較快初始候選者；等待時間為實際送出該等級（或更慢）前的時間
        "postponed": sum(r["postponed"] for r in chosen),
        "postponed_wait_median_s": _median([r["postponed_wait_s"] for r in chosen
                                            if r["postponed"] and r["postponed_wait_s"] is not None]),
        **{f"postponed_wait_le_{limit}s": sum(r["postponed"] and r["postponed_wait_s"] is not None
                                              and r["postponed_wait_s"] <= limit + 1e-9 for r in chosen) for limit in (0.06, 0.3, 0.96)},
        # 為何很少選 B：只看 A 的最佳候選是否帶軟懲罰；B 較便宜的候選比例；兩分支都沒有侵入時，減速本身的成本
        "only_a_best_with_soft": sum(r["only_a_soft"] > 0.0 for r in feasible),
        "b_chosen_when_only_a_best_has_soft": sum(r["only_a_soft"] > 0.0 for r in chosen),
        "b_chosen_when_only_a_best_has_no_soft": sum(r["only_a_soft"] == 0.0 for r in chosen),
        "candidates_with_b": sum(r["cands_with_b"] for r in feasible),
        "candidates_b_cheaper": sum(r["cands_b_cheaper"] for r in feasible),
        "slowing_cost_without_soft_median": _median([v for r in feasible for v in r["slowing_cost"]]),
        "kept_target_at_due_share": _share(sum(bool(r["kept_target_at_due"]) for r in due), len(due))}
    # 實際車速與預測：只用 A、B 預測在 +1 s 相差 0.1 m/s 以上者
    speed = [r for r in chosen if r["v_actual_1s"] is not None and r["v_a_1s"] - r["v_b_1s"] > 0.1]
    control = [r for r in feasible if r["branch"] == "A" and r["v_actual_1s"] is not None]
    result["speed_1s"] = {
        "n": len(speed), "planned_drop_median": _median([r["v_a_1s"] - r["v_b_1s"] for r in speed]),
        "actual_minus_a_median": _median([r["v_actual_1s"] - r["v_a_1s"] for r in speed]),
        "actual_minus_b_median": _median([r["v_actual_1s"] - r["v_b_1s"] for r in speed]),
        "realized_drop_median": _median([(r["v_a_1s"] - r["v_actual_1s"]) / (r["v_a_1s"] - r["v_b_1s"]) for r in speed]),
        "closer_to_b_share": _share(sum(abs(r["v_actual_1s"] - r["v_b_1s"]) < abs(r["v_actual_1s"] - r["v_a_1s"])
                                        for r in speed), len(speed)),
        "control_a_chosen_n": len(control),
        "control_actual_minus_a_median": _median([r["v_actual_1s"] - r["v_a_1s"] for r in control])}
    front = [r for r in rows if r["front_v_split_actual"] is not None]
    result["front_speed_0.3s_mae"] = {
        "gp": round(float(np.mean([abs(r["front_v_split_pred"] - r["front_v_split_actual"]) for r in front])), 4),
        "constant": round(float(np.mean([abs(r["front_v"] - r["front_v_split_actual"]) for r in front])), 4)}
    spans = [run["span_s"] for run in runs]
    long = [run for run in runs if run["span_s"] >= 0.3 - 1e-9]
    ends = lambda items: {name: sum(run["end"] == name for run in items) for name in OUTCOMES}  # noqa: E731
    result["streaks"] = {
        "count": len(runs), "single_decision": sum(run["count"] == 1 for run in runs), "span_median_s": _median(spans),
        "span_p90_s": None if not spans else round(float(np.percentile(spans, 90)), 3), "span_max_s": max(spans, default=None),
        **{f"span_ge_{limit}s": sum(s >= limit - 1e-9 for s in spans) for limit in (0.3, 0.6, 1.0)},
        "b_decisions_in_long": sum(run["count"] for run in long), "end_all": ends(runs), "end_long": ends(long)}
    return result


def before_events(items: dict[str, dict]) -> dict:
    """V1：車身接觸起點與 no_feasible 之前 0.5 s（不含事件當下的決策）選中分支 B 的比例，對照全部 GP 決策。"""
    result = {}
    for name in ("contact", "no_feasible"):
        events, with_b, decisions, b = 0, 0, 0, 0
        for item in items.values():
            records = item["branch_records"]
            times = ([(o["step"] + 1) * DT for o in item["body_contact_onsets"]] if name == "contact" else
                     [r["t"] for i, r in enumerate(records) if not r["feasible"] and (i == 0 or records[i - 1]["feasible"])])
            for t in times:
                window = [r for r in records if t - 0.5 - 1e-9 <= r["t"] < t - 1e-9 and r["gp"] and r["feasible"]]
                events, decisions = events + 1, decisions + len(window)
                b, with_b = b + sum(map(is_b, window)), with_b + any(map(is_b, window))
        result[name] = {"events": events, "events_with_b_in_0.5s": with_b, "gp_decisions_in_0.5s": decisions,
                        "b_share_in_0.5s": _share(b, decisions)}
    return result


# ---------- 計算時間 ----------

def timing() -> dict:
    result = {}
    for mode in ("none", "decel"):
        path = ev.TIMING / f"{mode}_main.json"
        if not path.exists():
            continue
        item = json.loads(path.read_text(encoding="utf-8"))
        records = [r for r in item["branch_records"] if r["gp"]]
        result[NAMES[mode]] = {
            "gp_decisions": len(records), "wall_s": round(item["wall_seconds"], 1),
            **{f"{key}_median": _median([r[key] for r in records if key in r])
               for key in ("ms_total", "ms_rollout_a", "ms_score_a", "ms_branch_b", "branches")},
            "ms_total_p90": round(float(np.percentile([r["ms_total"] for r in records], 90)), 1)}
    return result


# ---------- 彙整 ----------

def analyze() -> None:
    summary = {"paired_20": {}, "main_scene": {}, "branch": {}, "timing_single_process_main": timing()}
    per_episode, metrics, items = [], {}, {}
    for mode, name in NAMES.items():
        items[name] = ev.load(mode)
        if len(items[name]) != 21:
            raise SystemExit(f"{mode}: {len(items[name])} runs, expected 21")
        ms = {e: episode_metrics(item) for e, item in items[name].items()}
        metrics[name] = {e: m for e, m in ms.items() if e != "main"}
        summary["paired_20"][name] = aggregate(metrics[name])
        summary["main_scene"][name] = {key: ms["main"][key] for key in (
            "success", "first_lead_s", "body_contact_steps", "contact_steps_side", "contact_steps_longitudinal",
            "body_contact_events", "side_switches_before_lead_total", "no_feasible", "slow_requests_before_lead",
            "decisions_before_lead", "feasible_1_to_3_before_lead", "final_gap_m")}
        per_episode += [{"scope": "main_scene" if e == "main" else "paired_20", "strategy": name, "episode": e, **m}
                        for e, m in sorted(ms.items())]
    summary["paired_v1_vs_original"] = paired(metrics["original"], metrics["v1"])
    summary["same_closed_loop"] = sorted(e for e in items["v1"] if items["v1"][e]["relative_gap"]
                                         == items["original"][e]["relative_gap"])
    rows, runs = [], []
    for e, item in items["v1"].items():
        lead = dp.episode_metrics(item)["first_lead_s"]
        a, b = branch_rows(item, lead)
        rows, runs = rows + a, runs + b
    scopes = {"paired_20_before_lead": lambda r: r["episode"] != "main" and r["before_lead"],
              "paired_20_all": lambda r: r["episode"] != "main", "main_scene": lambda r: r["episode"] == "main"}
    for scope, keep in scopes.items():
        summary["branch"][scope] = branch_summary([r for r in rows if keep(r)], [r for r in runs if keep(r)])
    summary["branch"]["per_episode_before_lead"] = {
        e: {"gp": len(sub), "b": sum(r["feasible"] and r["branch"] == "B" for r in sub),
            "changed": sum(r["feasible"] and r["change"] != "same" for r in sub),
            "longest_streak_s": max([r["span_s"] for r in runs if r["episode"] == e and r["before_lead"]], default=0.0)}
        for e in sorted(items["v1"]) for sub in [[r for r in rows if r["episode"] == e and r["before_lead"]]]}
    summary["slow_request_runs_before_lead"] = {}
    for name in NAMES.values():
        counts = [n for e, item in items[name].items() if e != "main" for n in slow_runs(item, metrics[name][e]["first_lead_s"])]
        summary["slow_request_runs_before_lead"][name] = {
            "runs": len(counts), "median_s": round(float(np.median(counts)) * INTERVAL, 3),
            "p90_s": round(float(np.percentile(counts, 90)) * INTERVAL, 3), "single_decision": sum(n == 1 for n in counts)}
    summary["branch"]["before_events_paired_20"] = before_events({e: i for e, i in items["v1"].items() if e != "main"})
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for path, table in (("per_episode.csv", per_episode), ("branch_decisions.csv", [
            {k: v for k, v in r.items() if k != "slowing_cost"} for r in rows if r["branch"] == "B"])):
        fields = list(dict.fromkeys(key for row in table for key in row))
        with (HERE / path).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(table)
    import plots
    plots.plot_all(summary, metrics, items, rows, runs)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
