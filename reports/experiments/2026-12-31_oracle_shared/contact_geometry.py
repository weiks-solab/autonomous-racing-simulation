"""車身接觸當下在避撞橢圓中的位置：ρ ≥ 1 表示避撞條件認為合格，但車身已經接觸。寫入 contact_geometry.json。

兩車中心差投影到前車車身座標（縱向 Δt、橫向 Δn），ρ＝√((Δt/0.65)²＋(Δn/0.45)²)，與 strategy/responsibility 的橢圓相同。
同向時，車身 0.55×0.30 m 在 |Δt|<0.55 且 |Δn|<0.30 時接觸；角落 (0.55, 0.30) 的 ρ＝1.077，落在橢圓外。
"""

import json

import numpy as np

import evaluate as ev

OFFSET = ev.main.VEHICLE_GEOMETRY.rear_axle_to_center
SHAPE = ev.main.RESPONSIBILITY_CONFIG
A, B = SHAPE.ellipse_longitudinal, SHAPE.ellipse_lateral


def frame(state) -> tuple[float, float, float, float]:
    ax, ay, ayaw, _, bx, by, byaw, _ = state
    dx = ax + OFFSET * np.cos(ayaw) - bx - OFFSET * np.cos(byaw)
    dy = ay + OFFSET * np.sin(ayaw) - by - OFFSET * np.sin(byaw)
    along, across = dx * np.cos(byaw) + dy * np.sin(byaw), -dx * np.sin(byaw) + dy * np.cos(byaw)
    return along, across, float(np.hypot(along / A, across / B)), float(np.degrees(np.angle(np.exp(1j * (ayaw - byaw)))))


def analyze() -> dict:
    report = {"corner_rho_same_heading": round(float(np.hypot(0.55 / A, 0.30 / B)), 4)}
    for name in ev.STRATEGIES:
        events, steps, outside = [], 0, 0
        for episode, item in ev.load(name).items():
            touching = [k for k, flag in enumerate(item["body"]) if flag]
            if episode != "main":
                steps += len(touching)
                outside += sum(frame(item["states"][k])[2] >= 1.0 for k in touching)
            for onset in item["body_contact_onsets"]:
                k = onset["step"]
                end = k
                while end < len(item["body"]) and item["body"][end]:
                    end += 1
                along, across, rho, yaw = frame(item["states"][k])
                events.append({"episode": episode, "t": round((k + 1) * 0.02, 2), "steps": end - k,
                               "along_m": round(along, 3), "across_m": round(across, 3), "rho": round(rho, 3),
                               "rho_min_during": round(min(frame(item["states"][j])[2] for j in range(k, end)), 3),
                               "yaw_diff_deg": round(yaw, 1),
                               "speed_diff": round(item["states"][k][3] - item["states"][k][7], 2)})
        twenty = [e for e in events if e["episode"] != "main"]
        report[name] = {"events_20": len(twenty), "onset_rho_ge_1": sum(e["rho"] >= 1.0 for e in twenty),
                        "whole_contact_rho_ge_1": sum(e["rho_min_during"] >= 1.0 for e in twenty),
                        "contact_steps_20": steps, "contact_steps_rho_ge_1": int(outside), "events": events}
    (ev.HERE / "contact_geometry.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    result = analyze()
    for name in ev.STRATEGIES:
        print(name, {k: v for k, v in result[name].items() if k != "events"})
        if name != "constant":
            print(*result[name]["events"], sep="\n")
