"""三種前車預測的彙整：20 組合計、成對比較、main 場景、每場明細與圖。由 evaluate.py analyze 呼叫。

第 k 步在 t=k·dt 決策後車輛前進，因此 body 的第 k 個旗標對應 t=(k+1)·dt。
"""

import csv
import json

import numpy as np

import evaluate as ev

HERE, gen, dp, pc = ev.HERE, ev.gen, ev.dp, ev.pc
DT, WIDTH = 0.02, 0.30          # 模擬步長；車身寬：接觸起點的橫向中心距 ≥ 車身寬算側面
SWITCHES = gen.ev.SWITCH_CLASSES
PAIRS = (("gp", "oracle"), ("constant", "oracle"), ("constant", "gp"))   # (基準, 比較對象)
LABELS = {"oracle": "Oracle shared", "gp": "GP shared", "constant": "Constant speed"}
COLORS = {"oracle": "#257de0", "gp": "#f47230", "constant": "#8a8a8a"}


def contacts(item: dict, lead: float | None) -> dict:
    """每段接觸依起點的方向分類，步數也依此歸類；起點不晚於首次領先者算領先前。"""
    result = {f"contact_{kind}_{part}": 0 for kind in ("events", "steps") for part in
              ("side", "longitudinal", "before_lead", "after_lead")}
    for onset in item["body_contact_onsets"]:
        end = onset["step"]
        while end < len(item["body"]) and item["body"][end]:
            end += 1
        kinds = ("side" if abs(onset["across_m"]) >= WIDTH else "longitudinal",
                 "before_lead" if lead is None or (onset["step"] + 1) * DT <= lead else "after_lead")
        for kind in kinds:
            result[f"contact_events_{kind}"] += 1
            result[f"contact_steps_{kind}"] += end - onset["step"]
    for a, b in (("side", "longitudinal"), ("before_lead", "after_lead")):
        if result[f"contact_steps_{a}"] + result[f"contact_steps_{b}"] != item["body_contact_steps"]:
            raise RuntimeError(f"{item['episode']}: contact steps do not add up")
    return result


def metrics(item: dict) -> dict:
    m = gen.episode_metrics(item)
    lead = m["first_lead_s"]
    before = [d for d in item["decisions"] if lead is None or d["t"] < lead]
    infeasible = ["no_feasible" in d["mode"] for d in item["decisions"]]
    m.update(contacts(item, lead))
    m.update({
        "side_switches_per_s": m["side_switches_before_lead_total"] / (len(before) * gen.INTERVAL),
        "no_feasible_before_lead": sum("no_feasible" in d["mode"] for d in before),
        "no_feasible_runs": sum(now and not previous for previous, now in zip([False, *infeasible], infeasible)),
        "model_used_before_lead": sum(d["model_used"] for d in before),
        "slow_requests_before_lead": sum(d["speed_limit"] is not None for d in before),
        "feasible_median_before_lead": float(np.median([d["feasible_count"] for d in before]))})
    return m


def aggregate(ms: dict[str, dict]) -> dict:
    values = list(ms.values())
    total = lambda key: int(sum(m[key] for m in values))  # noqa: E731
    median = lambda items: None if not items else round(float(np.median(items)), 3)  # noqa: E731
    wins = [m for m in values if m["success"]]
    return {
        "episodes": len(values), "success": len(wins), "success_ci": gen.wilson(len(wins), len(values)),
        "failed_episodes": sorted(e for e, m in ms.items() if not m["success"]),
        "episodes_with_lead": sum(m["first_lead_s"] is not None for m in values),
        "first_lead_median_s": median([m["first_lead_s"] for m in values if m["first_lead_s"] is not None]),
        "first_lead_median_s_success": median([m["first_lead_s"] for m in wins]),
        "episodes_with_contact": sum(m["body_contact_steps"] > 0 for m in values),
        "contact_steps": total("body_contact_steps"), "contact_events": total("body_contact_events"),
        **{key: total(key) for key in values[0] if key.startswith(("contact_steps_", "contact_events_"))
           and key != "contact_events_attacker_ahead"},
        "side_switches": total("side_switches_before_lead_total"),
        "side_switches_per_s": round(total("side_switches_before_lead_total")
                                     / (total("decisions_before_lead") * gen.INTERVAL), 3),
        **{f"side_switches_{name}": total(f"side_switches_before_lead_{name}") for name in SWITCHES},
        "side_switches_same_speed_penalized": total("side_switches_same_speed_penalized_before_lead"),
        "no_feasible": total("no_feasible"), "episodes_with_no_feasible": sum(m["no_feasible"] > 0 for m in values),
        "no_feasible_runs": total("no_feasible_runs"), "no_feasible_before_lead": total("no_feasible_before_lead"),
        "episodes_with_no_feasible_before_lead": sum(m["no_feasible_before_lead"] > 0 for m in values),
        "decisions_before_lead": total("decisions_before_lead"),
        "model_used_share_before_lead": round(total("model_used_before_lead") / total("decisions_before_lead"), 4),
        "slow_request_share_before_lead": round(total("slow_requests_before_lead") / total("decisions_before_lead"), 4),
        "feasible_median_of_episodes": median([m["feasible_median_before_lead"] for m in values]),
    }


def paired(first: dict[str, dict], second: dict[str, dict]) -> dict:
    """second 減 first：較少／相同／較多場數、符號檢定 p、差值中位數與平均（95% bootstrap CI）。未領先以 21 s 計。"""
    episodes = sorted(first)
    a, b = (np.array([ms[e]["success"] for e in episodes], dtype=int) for ms in (first, second))
    lost, won = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
    result = {"success": {"lower": lost, "same": len(episodes) - lost - won, "higher": won,
                          "mcnemar_p": gen.exact_binomial_p(lost, won), "mean_diff": round(float((b - a).mean()), 3),
                          "mean_diff_ci": gen.boot_ci(b - a)}}
    for key in ("body_contact_steps", "contact_steps_side", "contact_steps_longitudinal", "first_lead_censored",
                "side_switches_before_lead_total", "side_switches_per_s", "no_feasible", "no_feasible_before_lead"):
        diff = np.round(np.array([second[e][key] - first[e][key] for e in episodes], dtype=float), 9)
        lower, higher = int(np.sum(diff < 0)), int(np.sum(diff > 0))
        result[key] = {"lower": lower, "same": len(diff) - lower - higher, "higher": higher,
                       "sign_test_p": pc._sign_p(lower, higher), "median_diff": round(float(np.median(diff)), 3),
                       "mean_diff": round(float(diff.mean()), 3), "mean_diff_ci": gen.boot_ci(diff)}
    return result


def timing() -> dict:
    result = {}
    for name in ev.STRATEGIES:
        path = ev.TIMING / f"{name}.json"
        if path.exists():
            decisions = json.loads(path.read_text(encoding="utf-8"))["decisions"]
            used = [d["ms"] for d in decisions if d["model_used"] or name == "constant"]
            result[name] = {"decisions": len(used), "median_ms": round(float(np.median(used)), 1),
                            "p90_ms": round(float(np.percentile(used, 90)), 1), "max_ms": max(used)}
    return result


def analyze() -> None:
    runs = {name: ev.load(name) for name in ev.STRATEGIES}
    everything = {name: {e: metrics(item) for e, item in items.items()} for name, items in runs.items()}
    twenty = {name: {e: m for e, m in ms.items() if e != "main"} for name, ms in everything.items()}
    fallbacks = {}
    for name, items in runs.items():
        reasons: dict[str, int] = {}
        for episode, item in items.items():
            lead = everything[name][episode]["first_lead_s"]
            for d in item["decisions"]:
                if not d["model_used"] and (lead is None or d["t"] < lead):
                    reasons[d["fallback"]] = reasons.get(d["fallback"], 0) + 1
        fallbacks[name] = reasons
    summary = {"paired_20": {name: aggregate(ms) for name, ms in twenty.items()},
               "comparisons": {f"{b}_vs_{a}": paired(twenty[a], twenty[b]) for a, b in PAIRS},
               "main_scene": {name: aggregate({"main": ms["main"]}) for name, ms in everything.items()},
               "fallback_reasons_before_lead": fallbacks, "timing_main_12s": timing()}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    keys = ("success", "first_lead_s", "body_contact_steps", "body_contact_events", "contact_steps_side",
            "contact_steps_longitudinal", "contact_steps_before_lead", "contact_steps_after_lead",
            "side_switches_before_lead_total", *(f"side_switches_before_lead_{name}" for name in SWITCHES),
            "side_switches_same_speed_penalized_before_lead", "no_feasible", "no_feasible_before_lead",
            "decisions_before_lead", "model_used_before_lead")
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("episode", "strategy", "front_speed", "attacker_speed", "initial_gap", *keys))
        for episode in sorted(runs["oracle"]):
            for name in ev.STRATEGIES:
                item = runs[name][episode]
                writer.writerow((episode, name, *(round(item[k], 3) for k in ("front_speed", "attacker_speed", "initial_gap")),
                                 *(everything[name][episode][key] for key in keys)))
    plot(twenty)
    print(json.dumps(summary, indent=2))


def plot(ms: dict[str, dict[str, dict]]) -> None:
    """每格一個指標、每點一場；粗線為中位數，標題附 20 組合計。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    panels = (("first_lead_censored", "First lead (s)", None),
              ("side_switches_before_lead_total", "Side switches before first lead", "total"),
              ("no_feasible", "no_feasible decisions", "total"),
              ("body_contact_steps", "Body contact steps (0.02 s each)", "total"))
    figure, axes = plt.subplots(1, 4, figsize=(13.0, 3.9), layout="constrained", facecolor="white")
    episodes = sorted(ms["oracle"])
    offsets = np.linspace(-0.22, 0.22, len(episodes))
    for axis, (key, title, note) in zip(axes, panels):
        for x, name in enumerate(ev.STRATEGIES):
            values = np.array([ms[name][e][key] for e in episodes], dtype=float)
            axis.scatter(x + offsets, values, s=34, color=COLORS[name], edgecolor="white", linewidth=0.8, zorder=3)
            axis.plot((x - 0.32, x + 0.32), [np.median(values)] * 2, color=ink, linewidth=2, zorder=4)
        text = (lambda v: f"sum {v.sum():.0f}") if note else (lambda v: f"median {np.median(v):.2f}")
        axis.set_xticks(range(3), [f"{LABELS[n]}\n{text(np.array([ms[n][e][key] for e in episodes], dtype=float))}"
                                   for n in ev.STRATEGIES], fontsize=8, color=ink)
        axis.set_title(title, loc="left", fontsize=10, color=ink)
        axis.set_ylim(bottom=0)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=grid, linewidth=0.8)
        axis.tick_params(axis="y", colors=muted, labelsize=8)
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    success = ", ".join(f"{LABELS[n]} {sum(m['success'] for m in ms[n].values())}/20" for n in ev.STRATEGIES)
    figure.suptitle(f"20 paired episodes (dot = one episode, black line = median). Contact-free overtakes: {success}",
                    x=0.01, ha="left", fontsize=10, color=ink)
    figure.savefig(HERE / "comparison.png", dpi=150)
