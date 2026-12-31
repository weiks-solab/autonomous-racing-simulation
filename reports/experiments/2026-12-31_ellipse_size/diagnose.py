"""GP 接觸原因的補充診斷：接觸前的前車橫移、預測誤差與軟段侵入，以及各設定的最小車身間隙。寫入 diagnosis.json。"""

import json

import numpy as np

import summarize as sz
import sweep
from sweep import HERE, MODELS, SIZES, ev

LEADS = ev.dp.LEADS
DT = sz.DT


def track_d(values) -> float:
    return float(sz.world_to_track(sz.VehicleState(*values), sz.TRACK).d)


def chosen_soft(decision: dict) -> float | None:
    """選中候選的軟段侵入成本；no_feasible 時沒有可行候選。"""
    if "no_feasible" in decision["mode"]:
        return None
    return next(c[4] for c in decision["candidates"] if c[0] == decision["target_d"] and c[1] == decision["speed_limit"])


def corners(x, y, yaw):
    x, y = x + sz.OFFSET * np.cos(yaw), y + sz.OFFSET * np.sin(yaw)
    local = np.array([(0.275, 0.15), (0.275, -0.15), (-0.275, -0.15), (-0.275, 0.15)])
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array((x, y)) + local @ np.array(((c, s), (-s, c)))


def clearance(state) -> float:
    """兩個不重疊車身矩形的最短距離（m）。"""
    a, b = corners(*state[:3]), corners(*state[4:7])

    def to_edges(points, polygon):
        best = np.inf
        for i in range(4):
            p, q = polygon[i], polygon[(i + 1) % 4]
            t = np.clip(((points - p) @ (q - p)) / ((q - p) @ (q - p)), 0.0, 1.0)
            best = min(best, float(np.min(np.linalg.norm(points - (p + t[:, None] * (q - p)), axis=1))))
        return best
    return min(to_edges(a, b), to_edges(b, a))


def signed_errors(item: dict, decisions: list[dict], side: float | None = None) -> np.ndarray:
    """前車 d 的預測減實際（各提前量）；side 給攻方所在側時，正值表示低估前車往攻方靠近。"""
    rows = []
    for d in decisions:
        k = round(d["t"] / DT)
        if d["predicted_front_d"] is None or k + round(LEADS[-1] / DT) >= len(item["front_d"]):
            continue
        actual = [item["front_d"][k + round(lead / DT)] for lead in LEADS]
        rows.append(np.subtract(d["predicted_front_d"], actual))
    return np.array(rows).reshape(-1, len(LEADS)) * (1.0 if side is None else -side)


def diagnose() -> None:
    result = {"leads_s": list(LEADS)}
    for model in MODELS:
        for size, axes in SIZES.items():
            runs = {e: r for e, r in sweep.load(model, size).items() if e != "main"}
            errors, gaps, events = [], {}, []
            for episode, item in runs.items():
                lead = sz.metrics(item)["first_lead_s"]
                before = [d for d in item["decisions"] if lead is None or d["t"] < lead]
                near = [d for d in before if d["t"] > 0 and 0 < sz.center_gap(item["states"][round(d["t"] / DT) - 1]) < 2.0]
                errors.append(np.abs(signed_errors(item, near)))
                gaps[episode] = 0.0 if any(item["body"]) else round(min(
                    clearance(s) for s in item["states"] if np.hypot(s[0] - s[4], s[1] - s[5]) < 1.0), 3)
                for event in sz.contact_events(item, axes):
                    k = round(event["t"] / DT) - 1
                    side = np.sign(event["across_m"])
                    window = [d for d in item["decisions"] if k * DT - 0.6 <= d["t"] <= k * DT - 0.3 + 1e-9]
                    softs = [chosen_soft(d) for d in window]
                    e = signed_errors(item, window, side)
                    ahead = max(0, k - 25)
                    a0, b0, a1, b1 = (track_d(item["states"][j][p:p + 4]) for j in (ahead, k) for p in (0, 4))
                    predicted = [(sz.rho(*d["plan"][15][:2], axes),
                                  sz.rho(*sz.pose(item["states"][round(d["t"] / DT) + 14])[:2], axes))
                                 for d in window if "plan" in d]
                    events.append({"episode": episode, "t": event["t"], "steps": event["steps"],
                                   "attacker_d_0.5s_before_and_at": [round(a0, 2), round(a1, 2)],
                                   "front_d_0.5s_before_and_at": [round(b0, 2), round(b1, 2)],
                                   "chosen_soft_cost_0.6_to_0.3s_before": [None if v is None else round(v, 2) for v in softs],
                                   "front_d_underestimate_m": None if not len(e) else np.round(e.mean(axis=0), 3).tolist(),
                                   "rho_predicted_vs_actual_at_0.3s": [[round(p, 2), round(a, 2)] for p, a in predicted]})
            stacked = np.vstack(errors)
            lowest = min(gaps, key=gaps.get)
            result[f"{model}_{size}"] = {
                "front_d_mae_gap_0_to_2m": np.round(stacked.mean(axis=0), 4).tolist(), "decisions": len(stacked),
                "min_body_clearance_m": {"lowest": [lowest, gaps[lowest]], "median": round(float(np.median(list(gaps.values()))), 3)},
                "first_lead_censored_median_s": round(float(np.median([sz.metrics(i)["first_lead_censored"] for i in runs.values()])), 2),
                "contacts": events}
    (HERE / "diagnosis.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for name, value in result.items():
        if name == "leads_s":
            print(value)
            continue
        print(name, {k: v for k, v in value.items() if k != "contacts"})
        for event in value["contacts"]:
            print("   ", event)


if __name__ == "__main__":
    diagnose()
