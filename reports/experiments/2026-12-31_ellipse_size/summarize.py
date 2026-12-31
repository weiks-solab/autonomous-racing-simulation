"""三種橢圓 × Oracle／GP 的彙整、成對比較與接觸分析，寫入 summary.json、per_episode.csv、contacts.json、tradeoff.png。

指標沿用 oracle_shared/report.py。第 k 步在 t=k·dt 決策後車輛前進，因此 states[k]、body[k] 對應 t=(k+1)·dt。
"""

import csv
import json

import numpy as np

import sweep
from sweep import HERE, MODELS, ORIGINAL, SIZES, ev, main

import report  # noqa: E402  （oracle_shared/report.py）
from core.track_geometry import signed_longitudinal_gap, track_length, world_to_track  # noqa: E402
from core.vehicle_state import VehicleState  # noqa: E402

DT = report.DT
OFFSET = main.VEHICLE_GEOMETRY.rear_axle_to_center
HALF_SUM = main.COLLISION_CONFIG.length            # 兩車碰撞框長相同，L̄＝框長
TRACK = main.create_demo_track()
LENGTH = track_length(TRACK)
EXTRA = ("body_contact_events", "slow_share", "slow_share_feasible")
LABELS, COLORS = {"oracle": "Oracle", "gp": "GP"}, report.COLORS


def metrics(item: dict) -> dict:
    m = report.metrics(item)
    lead = m["first_lead_s"]
    before = [d for d in item["decisions"] if lead is None or d["t"] < lead]
    slow = [d for d in before if d["speed_limit"] is not None]
    m["slow_share"] = len(slow) / len(before)
    m["slow_feasible"] = sum("no_feasible" not in d["mode"] for d in slow)
    m["slow_share_feasible"] = m["slow_feasible"] / len(before)
    return m


def aggregate(ms: dict[str, dict]) -> dict:
    result = report.aggregate(ms)
    result["slow_share_feasible_before_lead"] = round(
        sum(m["slow_feasible"] for m in ms.values()) / result["decisions_before_lead"], 4)
    # 未領先的場次以 21 s 計，避免中位數只反映有領先的場次。
    result["first_lead_censored_median_s"] = round(float(np.median([m["first_lead_censored"] for m in ms.values()])), 2)
    result["no_feasible_share_before_lead"] = round(result["no_feasible_before_lead"] / result["decisions_before_lead"], 4)
    return result


def paired(first: dict, second: dict) -> dict:
    result = report.paired(first, second)
    for key in EXTRA:
        diff = np.round([second[e][key] - first[e][key] for e in sorted(first)], 9)
        lower, higher = int(np.sum(diff < 0)), int(np.sum(diff > 0))
        result[key] = {"lower": lower, "same": len(diff) - lower - higher, "higher": higher,
                       "sign_test_p": ev.pc._sign_p(lower, higher), "median_diff": round(float(np.median(diff)), 4),
                       "mean_diff": round(float(diff.mean()), 4), "mean_diff_ci": ev.gen.boot_ci(diff)}
    return result


# ---------- 接觸分析 ----------

def pose(state) -> tuple[float, float, float]:
    """攻方中心相對守方，在守方車身座標的縱向、橫向（m）與航向差（deg）。"""
    ax, ay, ayaw, _, bx, by, byaw, _ = state
    dx = ax + OFFSET * np.cos(ayaw) - bx - OFFSET * np.cos(byaw)
    dy = ay + OFFSET * np.sin(ayaw) - by - OFFSET * np.sin(byaw)
    return (float(dx * np.cos(byaw) + dy * np.sin(byaw)), float(-dx * np.sin(byaw) + dy * np.cos(byaw)),
            float(np.degrees(np.angle(np.exp(1j * (ayaw - byaw))))))


def rho(along, across, axes) -> float:
    return float(np.hypot(along / axes[0], across / axes[1]))


def center_gap(state) -> float:
    """守方減攻方的中心縱向差，與 responsibility.center_gap_now 相同（兩車幾何相同，中心偏移相消）。"""
    own, other = (world_to_track(VehicleState(*values), TRACK) for values in (state[:4], state[4:]))
    return float(signed_longitudinal_gap(own, other, LENGTH))


def contact_events(item: dict, axes: tuple[float, float]) -> list[dict]:
    states, body, events = item["states"], item["body"], []
    for onset in item["body_contact_onsets"]:
        k = onset["step"]
        end = k
        while end < len(body) and body[end]:
            end += 1
        entry = k                                          # 接觸前連續位於橢圓內的第一步
        while entry > 0 and rho(*pose(states[entry - 1])[:2], axes) < 1.0:
            entry -= 1
        inside = rho(*pose(states[k])[:2], axes) < 1.0
        recent = [d for d in item["decisions"] if k * DT - 0.5 - 1e-9 <= d["t"] <= k * DT + 1e-9]
        last = recent[-1]
        at_decision = states[round(last["t"] / DT) - 1]
        gap = center_gap(at_decision)
        if "center_gap" in last and abs(gap - last["center_gap"]) > 1e-3:
            raise RuntimeError(f"{item['episode']}: center gap mismatch")
        along, across, yaw = pose(states[k])
        event = {
            "episode": item["episode"], "t": round((k + 1) * DT, 2), "steps": end - k,
            "along_m": round(along, 3), "across_m": round(across, 3), "yaw_diff_deg": round(yaw, 1),
            "rho": round(rho(along, across, axes), 3),
            "rho_min_during": round(min(rho(*pose(states[j])[:2], axes) for j in range(k, end)), 3),
            "rho_original": round(rho(along, across, SIZES[ORIGINAL]), 3),
            "speed_diff": round(states[k][3] - states[k][7], 2),
            "center_gap_at_decision": round(gap, 3),
            "attacker_responsible": gap > -HALF_SUM, "defender_responsible": gap < HALF_SUM,
            "responsible_share_last_0.5s": round(float(np.mean(
                [center_gap(states[round(d["t"] / DT) - 1]) > -HALF_SUM for d in recent])), 2),
            "last_mode": last["mode"], "last_target_d": last["target_d"], "last_speed_limit": last["speed_limit"],
            "targets_last_0.5s": [d["target_d"] for d in recent],
            "no_feasible_last_0.5s": sum("no_feasible" in d["mode"] for d in recent),
            "inside_ellipse_before_contact_s": round((k - entry) * DT, 2) if inside else None,
        }
        if "plan" in last:
            lead = k + 1 - round(last["t"] / DT)           # 接觸時刻在最後一次決策的預測中是第幾點
            planned = last["plan"][lead]
            event["predicted_rho_at_contact"] = round(rho(*planned[:2], axes), 3)
            event["predicted_across_m"], event["predicted_along_m"] = round(planned[1], 3), round(planned[0], 3)
            event["plan_min_rho_0.3s"] = [round(min(rho(*p[:2], axes) for p in d["plan"][1:]), 3) for d in recent]
        if "defender_decisions" in item:
            event["defender_mode"] = [e for e in item["defender_decisions"] if e[0] <= k * DT + 1e-9][-1][1:]
        events.append(event)
    return events


# ---------- 輸出 ----------

def plot(totals: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    panels = (("success", "Contact-free overtakes (of 20)", 1, "{:.0f}"), ("contact_steps", "Body contact steps", 1, "{:.0f}"),
              ("first_lead_censored_median_s", "First lead, median (s; no lead = 21)", 1, "{:.2f}"),
              ("side_switches", "Side switches before first lead", 1, "{:.0f}"),
              ("no_feasible", "no_feasible decisions", 1, "{:.0f}"),
              ("slow_request_share_before_lead", "Slow-down requests (% of decisions)", 100, "{:.1f}"))
    figure, axes = plt.subplots(2, 3, figsize=(11.0, 6.0), layout="constrained", facecolor="white")
    x = np.arange(len(SIZES))
    for axis, (key, title, scale, form) in zip(axes.flat, panels):
        values = {m: [totals[f"{m}_{s}"][key] * scale for s in SIZES] for m in MODELS}
        top = max(max(v) for v in values.values()) or 1
        for model in MODELS:
            axis.plot(x, values[model], color=COLORS[model], linewidth=2, marker="o", markersize=8,
                      markeredgecolor="white", label=LABELS[model], zorder=3)
            other = values["gp" if model == "oracle" else "oracle"]
            for i, value in enumerate(values[model]):
                above = value > other[i] or (value == other[i] and model == "gp")
                axis.annotate(form.format(value), (i, value), xytext=(0, 8 if above else -16), textcoords="offset points",
                              ha="center", fontsize=8, color=ink)
        axis.set_ylim(-0.12 * top, 1.18 * top)
        axis.set_xlim(-0.3, len(SIZES) - 0.7)
        axis.set_xticks(x, [f"{a:.2f} / {b:.2f}" for a, b in SIZES.values()], fontsize=8, color=ink)
        axis.set_title(title, loc="left", fontsize=10, color=ink)
        axis.grid(axis="y", color=grid, linewidth=0.8)
        axis.tick_params(axis="y", colors=muted, labelsize=8)
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower left")
    figure.supxlabel("Attacker ellipse half-axes, longitudinal / lateral (m)", fontsize=9, color=muted)
    figure.savefig(HERE / "tradeoff.png", dpi=150)


def analyze() -> None:
    runs = {f"{m}_{s}": sweep.load(m, s) for m in MODELS for s in SIZES}
    everything = {name: {e: metrics(item) for e, item in items.items()} for name, items in runs.items()}
    twenty = {name: {e: v for e, v in ms.items() if e != "main"} for name, ms in everything.items()}
    if any(len(ms) != 20 for ms in twenty.values()):
        raise RuntimeError({name: len(ms) for name, ms in twenty.items()})
    pairs = [(f"{m}_{a}", f"{m}_{b}") for m in MODELS for a, b in (("0.65", "0.72"), ("0.65", "0.75"), ("0.72", "0.75"))]
    pairs += [(f"gp_{s}", f"oracle_{s}") for s in SIZES]
    totals = {name: aggregate(ms) for name, ms in twenty.items()}
    summary = {"paired_20": totals, "comparisons": {f"{b}_vs_{a}": paired(twenty[a], twenty[b]) for a, b in pairs},
               "main_scene": {name: aggregate({"main": ms["main"]}) for name, ms in everything.items()}}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    contacts = {name: [event for item in items.values() for event in contact_events(item, SIZES[name.split("_")[1]])]
                for name, items in runs.items()}
    (HERE / "contacts.json").write_text(json.dumps(contacts, indent=1) + "\n", encoding="utf-8")
    keys = ("success", "first_lead_s", "body_contact_steps", "body_contact_events", "contact_steps_side",
            "contact_steps_longitudinal", "side_switches_before_lead_total",
            *(f"side_switches_before_lead_{name}" for name in report.SWITCHES), "no_feasible", "no_feasible_before_lead",
            "decisions_before_lead", "slow_requests_before_lead", "slow_feasible")
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("episode", "model", "ellipse_longitudinal", "ellipse_lateral", *keys))
        for episode in sorted(runs["oracle_0.65"]):
            for name in runs:
                model, size = name.split("_")
                writer.writerow((episode, model, *SIZES[size], *(everything[name][episode][k] for k in keys)))
    plot(totals)


if __name__ == "__main__":
    analyze()
