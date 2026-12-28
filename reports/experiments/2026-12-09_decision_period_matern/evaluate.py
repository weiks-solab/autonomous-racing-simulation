"""補測：四輸出 GP 改用 Matérn ν=1.5，攻方決策週期 0.05 與 0.2 s；其餘條件同 2026-12-08_decision_period。

沿用 12/08 的 evaluate.py（run_one、指標、成對比較）；比較對象直接讀 12/08 的 RBF paper 與 relative 結果。
模型路徑與決策週期都以 patch 明確指定，不依賴 main 的當下值。
    python evaluate.py run --period <0.05|0.2> [--shard i/n]   20 組，寫入 runs/
    python evaluate.py main --period <0.05|0.2>                main 預設場景，寫入 runs_main/
    python evaluate.py check        環境核對：main 場景 relative 0.05 與 RBF paper 0.2 須與 12/08 逐項相同
    python evaluate.py summarize    輸出 summary.json、per_episode.csv、decision_period_matern.png
"""

import argparse
import csv
import importlib.util
import json
from math import comb
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "2026-12-08_decision_period"
_spec = importlib.util.spec_from_file_location("decision_period_evaluate", BASE / "evaluate.py")
dp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dp)  # 連帶載入 alongside_reward、current_setup 與 main

import numpy as np  # noqa: E402

import main  # noqa: E402

MATERN = "models/compact/paper_gp_matern_v1.npz"
RBF = "models/compact/paper_gp_v1.npz"
PERIODS = dp.PERIODS
NAME = "paper_matern"


def main_scenario() -> dict:
    specs = {spec.vehicle_id: spec for spec in main.VEHICLE_SPECS}
    rear, front = specs[dp.base.ATTACKER], specs[dp.base.DEFENDER]
    return {"episode": "main", "origin": rear.start_s, "initial_gap": front.start_s - rear.start_s,
            "front_speed": front.target_speed, "attacker_speed": rear.target_speed}


def run_one(scenario: dict, period: float, model: str = MATERN, strategy: str = "paper") -> dict:
    with patch.multiple(main, PAPER_GP_MODEL_PATH=model):
        result = dp.run_one(strategy, scenario, period)
    if strategy == "paper" and model == MATERN:
        result["strategy"] = NAME
    return result


def run(period: float, shard: str) -> None:
    index, count = (int(part) for part in shard.split("/"))
    track_len = dp.base.track_length(main.create_demo_track())
    chosen = [item for number, item in enumerate(dp.base.scenarios(track_len)) if number % count == index]
    results = []
    for scenario in chosen:
        results.append(run_one(scenario, period))
        print(f"{NAME} p={period:g} {scenario['episode']} done in {results[-1]['wall_seconds']:.0f} s", flush=True)
    dp._write(HERE / "runs" / f"{NAME}_p{period:g}_{index}of{count}.json", NAME, period, results)


def run_main_scene(period: float) -> None:
    result = run_one(main_scenario(), period)
    dp._write(HERE / "runs_main" / f"{NAME}_p{period:g}.json", NAME, period, [result])
    print(f"main {NAME} p={period:g}: {json.dumps(dp.episode_metrics(result))}", flush=True)


def check() -> None:
    """確認 main 目前的未提交修改沒有改變其他設定：重跑兩個 12/08 的 main 場景，須逐項相同；另核對模型檔的 kernel。"""
    report = {}
    for strategy, period, model in (("relative", 0.05, RBF), ("paper", 0.2, RBF)):
        new = run_one(main_scenario(), period, model=model, strategy=strategy)
        old = json.loads((BASE / "runs_main" / f"{strategy}_p{period:g}.json").read_text(encoding="utf-8"))["results"][0]
        report[f"{strategy}_p{period:g}"] = {
            key: new[key] == old[key] for key in ("relative_gap", "collision_steps", "body_contact_steps")}
        report[f"{strategy}_p{period:g}"]["paper_model"] = new["settings"]["paper_model"]
    with np.load(MATERN, allow_pickle=False) as bundle:
        report["matern_bundle"] = {key: str(bundle[key]) for key in bundle.files
                                   if "kernel" in key or key.endswith("nu")}
    (HERE / "environment_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def _sign_p(lower: int, higher: int) -> float | None:
    n, k = lower + higher, min(lower, higher)
    return None if n == 0 else round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n), 4)


def _paired(first: dict[str, dict], second: dict[str, dict]) -> dict:
    """second 相對 first：逐組較少／相同／較多與符號檢定 p（首次領先未達視為最晚）。"""
    result = dp._paired(first, second)
    for value in result.values():
        value["sign_test_p"] = _sign_p(value["lower"], value["higher"])
    return result


def _success(metrics: dict) -> bool:
    return metrics["first_lead_s"] is not None and metrics["body_contact_steps"] == 0


def _headline(items: dict[str, dict]) -> dict:
    """主表：有車身接觸的場數、零接觸成功率、成功場次首次領先中位數、首次領先前每秒換邊。"""
    ms = list(items.values())
    success = [m for m in ms if _success(m)]
    interval = {0.05: 0.06, 0.2: 0.2}
    return {"episodes": len(ms), "episodes_with_body_contact": sum(m["body_contact_steps"] > 0 for m in ms),
            "success": len(success), "success_rate": round(len(success) / len(ms), 3),
            "success_first_lead_median_s": None if not success else round(float(np.median(
                [m["first_lead_s"] for m in success])), 3),
            "_interval": interval}


def summarize() -> None:
    groups = {key: value for key, value in dp._load(BASE / "runs").items() if key[0] in ("paper", "relative")}
    groups.update(dp._load(HERE / "runs"))
    mains = {key: value for key, value in dp._load(BASE / "runs_main").items() if key[0] in ("paper", "relative")}
    mains.update(dp._load(HERE / "runs_main"))
    summary: dict = {"paired_20": {}, "main_scene": {}, "matern_vs_rbf": {}, "matern_vs_relative": {},
                     "matern_0.2_vs_0.05": {}}
    rows, metrics = [], {}
    for scope, source in (("paired_20", groups), ("main_scene", mains)):
        for (strategy, period), items in sorted(source.items()):
            ms = {e: dp.episode_metrics(item) for e, item in items.items()}
            aggregate = dp._aggregate(list(ms.values()))
            headline = _headline(ms)
            interval = headline.pop("_interval")[period]
            aggregate.update(headline)
            aggregate["side_switches_per_s_before_lead"] = round(
                aggregate["side_switches_before_lead_total"] / max(aggregate["decisions_before_lead"] * interval, 1e-9), 3)
            summary[scope][f"{strategy}_p{period:g}"] = aggregate
            rows += [{"scope": scope, "strategy": strategy, "period": period, "episode": e, "success": _success(m), **m}
                     for e, m in sorted(ms.items())]
            if scope == "paired_20":
                metrics[(strategy, period)] = ms
    for period in PERIODS:
        matern = metrics.get((NAME, period))
        if matern is None:
            continue
        summary["matern_vs_rbf"][f"p{period:g}"] = _paired(metrics[("paper", period)], matern)
        summary["matern_vs_relative"][f"p{period:g}"] = _paired(metrics[("relative", period)], matern)
    if (NAME, 0.05) in metrics and (NAME, 0.2) in metrics:
        summary["matern_0.2_vs_0.05"] = _paired(metrics[(NAME, 0.05)], metrics[(NAME, 0.2)])
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(summary["paired_20"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def plot(paired: dict) -> None:
    """20 組合計：車身接觸步數、首次領先前換邊次數；三條線為 RBF GP、Matérn GP、定速預測。"""
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#ffffff", "#191919", "#666666", "#e6e6e6"
    # 參考色票前三個分類槽位，依固定順序指派。
    series = (("paper", "four-output GP, RBF", "#257de0", "o"),
              ("relative", "constant-velocity prediction", "#f47230", "s"),
              (NAME, "four-output GP, Matern 1.5", "#00b894", "^"))
    panels = (("body_contact_steps_total", "body contact steps (0.02 s each)"),
              ("side_switches_before_lead_total", "side switches before first lead"))
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), layout="constrained", facecolor=surface)
    for axis, (key, title) in zip(axes, panels):
        axis.set_facecolor(surface)
        values = {(name, period): paired[f"{name}_p{period:g}"][key] for name, *_ in series for period in PERIODS
                  if f"{name}_p{period:g}" in paired}
        span = max(values.values()) or 1

        def shift(name: str, period: float) -> int:
            """同一點上與其他線的數值相近（差距小於全距 10%）時，較大者標籤上移、較小者下移。"""
            mine = values[(name, period)]
            close = [v for (other, p), v in values.items() if p == period and other != name
                     and abs(v - mine) < 0.1 * span]
            return 0 if not close else (7 if mine >= max(close) else -7)

        for name, label, color, marker in series:
            points = [(period, paired[f"{name}_p{period:g}"][key]) for period in PERIODS
                      if f"{name}_p{period:g}" in paired]
            if not points:
                continue
            x, y = zip(*points)
            axis.plot(x, y, color=color, linewidth=2, marker=marker, markersize=8,
                      markeredgecolor=surface, markeredgewidth=2, label=label)
            for px, py in points:
                axis.annotate(f"{py}", (px, py), textcoords="offset points", xytext=(8, shift(name, px)), va="center",
                              fontsize=8, color=ink)
        axis.set_title(title, color=ink, fontsize=10, loc="left")
        axis.set_xticks(PERIODS, [f"{p:g} s" for p in PERIODS])
        axis.set_xlim(0.0, 0.25)
        axis.set_ylim(bottom=0)
        axis.set_xlabel("attacker decision period", color=muted, fontsize=9)
        axis.grid(True, color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, labelsize=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8, labelcolor=ink)
    figure.suptitle("20 episodes total, defender period fixed at 0.05 s", color=muted, fontsize=9, x=0.01,
                    ha="left")
    figure.savefig(HERE / "decision_period_matern.png", dpi=150, facecolor=surface)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "main", "check", "summarize"))
    parser.add_argument("--period", type=float, choices=PERIODS)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.command == "run":
        run(args.period, args.shard)
    elif args.command == "main":
        run_main_scene(args.period)
    elif args.command == "check":
        check()
    else:
        summarize()
