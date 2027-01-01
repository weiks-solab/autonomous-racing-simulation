"""代表性場次的時間序列圖 cases.png，以及挑選結果 cases.json。

挑選規則（不看圖，只用指標）：
    success     13 組全部成功的場景中，D1 首次領先時間最接近 D1 全體中位數者，畫 D1
    model       A1 失敗（有接觸）、C1 成功的場景中，A1 接觸步數最接近該批中位數者，畫 A1 與 C1
    planning    Oracle 逐條（D1～D3）領先前出現「接受侵入」型 no_feasible 的區段中，預警時間最接近中位數者
    oracle_fail D1～D3 中有接觸的場次，接觸步數最接近中位數者；沒有時省略
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import aggregate100 as ag  # noqa: E402
import campaign as ca  # noqa: E402
from campaign import GROUPS, HERE, NAMES  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ATTACKER, DEFENDER, BAD = "#257de0", "#f47230", "#ec4647"


def nearest(items: list, key) -> object:
    values = [key(i) for i in items]
    middle = float(np.median(values))
    return min(zip(items, values), key=lambda pair: abs(pair[1] - middle))[0]


def pick_cases(table: dict) -> list[dict]:
    """table[group][episode] → per_episode 的欄位（數值）。"""
    runs = json.loads((HERE / "no_feasible_runs.json").read_text(encoding="utf-8"))
    contacts = json.loads((HERE / "contacts.json").read_text(encoding="utf-8"))
    first = lambda g, e: next(r["t"] for r in contacts if (r["group"], r["episode"]) == (g, e))  # noqa: E731
    cases, scenes = [], list(table["D1"])
    every = [e for e in scenes if all(table[n][e]["success"] for n in NAMES)]
    if every:
        middle = float(np.median([table["D1"][e]["first_lead_censored"] for e in scenes]))
        e = min(every, key=lambda e: abs(table["D1"][e]["first_lead_censored"] - middle))
        cases.append({"kind": "success", "group": "D1", "episode": e, "center": table["D1"][e]["first_lead_censored"] - 1.0, "of": len(every)})
    model = [e for e in scenes if table["A1"][e]["contact"] and table["C1"][e]["success"]]
    if model:
        e = nearest(model, lambda e: table["A1"][e]["contact_steps"])
        cases += [{"kind": "model", "group": g, "episode": e, "of": len(model),
                   "center": first("A1", e) if g == "A1" else table["C1"][e]["first_lead_censored"] - 1.0} for g in ("A1", "C1")]
    late = [r for r in runs if r["group"][0] == "D" and r["before_lead"] and r["cause"].startswith("accepted")]
    if late:
        r = nearest(late, lambda r: r["warning_s"])
        cases.append({"kind": "planning", "group": r["group"], "episode": r["episode"], "center": r["t"], "of": len(late)})
    failed = [(g, e) for g in ("D1", "D2", "D3") for e in scenes if table[g][e]["contact"]]
    if failed:
        g, e = nearest(failed, lambda k: table[k[0]][k[1]]["contact_steps"])
        cases.append({"kind": "oracle_fail", "group": g, "episode": e, "center": first(g, e), "of": len(failed)})
    return cases


TITLES = {"success": "success in all 13 groups", "model": "GP fails, Oracle succeeds", "planning": "intrusion accepted, then no_feasible",
          "oracle_fail": "contact despite exact model"}


def _axis(axis) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(length=0, labelsize=8, colors=MUTED)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def draw(cases: list[dict], before: float = 2.5, after: float = 1.5) -> None:
    figure, axes = plt.subplots(4, len(cases), figsize=(3.3 * len(cases), 8.8), layout="constrained", facecolor="white", sharey="row", sharex="col", squeeze=False)
    for column, case in zip(axes.T, cases):
        item = ca.read(ca.path_of(case["group"], case["episode"]))
        rows, states = ag.parse(item, GROUPS[case["group"]].cost), item["states"]
        low, high = max(case["center"] - before, 0.0), min(case["center"] + after, 21.0)
        steps = range(int(low / ag.DT), min(int(high / ag.DT), len(states)))
        t = np.array([(k + 1) * ag.DT for k in steps])
        d = np.array([[ag.ell.world_to_track(ag.ell.VehicleState(*values), ag.ell.TRACK).d for values in (states[k][:4], states[k][4:])] for k in steps])
        gaps = ag.body_gaps(np.asarray(states))[list(steps)]
        part = [r for r in rows if low <= r["t"] <= high]
        x = np.array([r["t"] for r in part])
        pick = lambda key: np.array([np.nan if r["own"] is None or r["own"][key] is None else r["own"][key] for r in part], dtype=float)  # noqa: E731
        own, front, feasible, warn = column
        own.step(x, [r["decision"]["target_d"] for r in part], where="post", color=ATTACKER, linewidth=1, alpha=0.55, label="attacker target")
        own.plot(t, d[:, 0], color=ATTACKER, linewidth=2, label="attacker")
        own.plot(t, d[:, 1], color=DEFENDER, linewidth=2, label="defender")
        front.plot(t, gaps, color=INK, linewidth=2)
        front.axhline(0.0, color=BAD, linewidth=1)
        feasible.step(x, [r["feasible"] for r in part], where="post", color=INK, linewidth=2)
        warn.plot(x, pick("first"), color=ATTACKER, marker="o", markersize=4, linestyle="none")
        warn.axhspan(0.0, 0.3, color="#f0f0f0", linewidth=0)
        for axis in column:
            _axis(axis)
            for r in part:
                if r["key"] is None:
                    axis.axvspan(r["t"], r["t"] + ag.INTERVAL, color=BAD, alpha=0.18, linewidth=0)
        for k, time in zip(steps, t):
            if item["body"][k]:
                front.plot(time, 0.0, "s", color=BAD, markersize=4)
        lead = next((k * ag.DT for k, g in enumerate(item["relative_gap"]) if g < -0.6), None)
        if lead is not None and low <= lead <= high:
            own.axvline(lead, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
            own.annotate("lead", (lead, 0.97), xycoords=own.get_xaxis_transform(), xytext=(3, 0), textcoords="offset points", fontsize=8, color=MUTED, va="top")
        own.set_title(f"{case['group']}  {case['episode']}\n{TITLES[case['kind']]}", loc="left", fontsize=9.5, color=INK)
        warn.set_xlabel("Time (s)", fontsize=9, color=MUTED)
        warn.set_ylim(0.0, 1.05)
        front.set_ylim(-0.05, 1.0)
        feasible.set_ylim(-1, 30)
    for axis, label in zip(axes[:, 0], ("Lateral position d (m)", "Body clearance (m)", "Feasible candidates (of 28)", "Predicted intrusion starts in (s)")):
        axis.set_ylabel(label, fontsize=9, color=MUTED)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False, fontsize=9)
    figure.supxlabel("Red band: no_feasible.  Red squares: body contact.  Grey zone in the last row: 0.3 s hard-rejection window", fontsize=8.5, color=MUTED)
    figure.savefig(HERE / "cases.png", dpi=150)
    plt.close(figure)


def main() -> None:
    from figures100 import load_episodes
    table = {n: {r["episode"]: {k: float(r[k]) for k in ("success", "contact", "contact_steps", "first_lead_censored")} for r in rows}
             for n, rows in load_episodes().items()}
    cases = pick_cases(table)
    (HERE / "cases.json").write_text(json.dumps(cases, indent=1) + "\n", encoding="utf-8")
    draw(cases)


if __name__ == "__main__":
    main()
