"""避撞責任改用橢圓後的 20 組成對閉迴路；比較基準是 2026-12-02_current_setup 的圓 r_col=0.5 結果。

沿用 current_setup/evaluate.py 的初始條件、單場執行與指標（直接載入該檔），只多一個形狀覆寫。
    python evaluate.py run <paper|relative|relative_switch> [--shard i/n] [--shape circle]
        main 目前設定（橢圓）寫入 runs/；--shape circle 改回圓形，寫入 runs_circle/
    python evaluate.py main <策略> [--shape circle]   main 預設場景一場，寫入 runs_main/<策略>[_circle].json
    python evaluate.py check                        核對 runs_main/relative_circle.json 與 current_setup 的圓形結果逐項相同
    python evaluate.py summarize                    輸出 summary.json、per_episode.csv、paired.png
"""

import argparse
from contextlib import nullcontext
import csv
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "2026-12-02_current_setup"
_spec = importlib.util.spec_from_file_location("current_setup_evaluate", BASELINE / "evaluate.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)  # 會把專案根目錄加入 sys.path 並載入 main

import numpy as np  # noqa: E402

import main  # noqa: E402

STRATEGIES = ("paper", "relative", "relative_switch")


def shape_patches(shape: str | None) -> dict:
    """把攻守雙方的避撞責任改成指定形狀；None 表示用 main 目前的設定。"""
    if shape is None:
        return {}
    responsibility = replace(main.RESPONSIBILITY_CONFIG, shape=shape)
    paper = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
    return {
        "RELATIVE_OVERTAKING_CONFIG": replace(main.RELATIVE_OVERTAKING_CONFIG, responsibility=responsibility),
        "PAPER_ROLLOUT_OVERTAKING_CONFIG": replace(paper, relative=replace(paper.relative, responsibility=responsibility)),
        "DEFENSE_CONFIG": replace(main.DEFENSE_CONFIG, responsibility=responsibility),
    }


def run_one(strategy: str, scenario: dict, shape: str | None) -> dict:
    overrides = shape_patches(shape)
    with patch.multiple(main, **overrides) if overrides else nullcontext():
        result = base.run_one(strategy, scenario)
        attacker = (main.PAPER_ROLLOUT_OVERTAKING_CONFIG.relative if strategy == "paper"
                    else main.RELATIVE_OVERTAKING_CONFIG).responsibility
        defender = main.DEFENSE_CONFIG.responsibility
    result["settings"].update({
        "attacker_shape": attacker.shape, "defender_shape": defender.shape,
        "ellipse_axes": [attacker.ellipse_longitudinal, attacker.ellipse_lateral],
    })
    return result


def write(path: Path, strategy: str, results: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({
        "strategy": strategy, "episodes": base.EPISODES, "seed": base.SEED, "seconds": main.SIMULATION_SECONDS,
        "lead_margin": base.LEAD_MARGIN, "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "results": results}, default=str) + "\n", encoding="utf-8")


def run(strategy: str, shard: str, shape: str | None) -> None:
    index, count = (int(part) for part in shard.split("/"))
    track_len = base.track_length(main.create_demo_track())
    chosen = [item for number, item in enumerate(base.scenarios(track_len)) if number % count == index]
    results = []
    for scenario in chosen:
        results.append(run_one(strategy, scenario, shape))
        print(f"{strategy} {scenario['episode']} done in {results[-1]['wall_seconds']:.0f} s", flush=True)
    folder = "runs" if shape is None else f"runs_{shape}"
    write(HERE / folder / f"{strategy}_{index}of{count}.json", strategy, results)


def run_main_scene(strategy: str, shape: str | None) -> None:
    specs = {spec.vehicle_id: spec for spec in main.VEHICLE_SPECS}
    rear, front = specs[base.ATTACKER], specs[base.DEFENDER]
    scenario = {"episode": "main", "origin": rear.start_s, "initial_gap": front.start_s - rear.start_s,
                "front_speed": front.target_speed, "attacker_speed": rear.target_speed}
    result = run_one(strategy, scenario, shape)
    name = strategy if shape is None else f"{strategy}_{shape}"
    write(HERE / "runs_main" / f"{name}.json", strategy, [result])
    print(f"main {name}: {json.dumps(base.episode_metrics(result))}", flush=True)


def check() -> None:
    """新程式以圓形重跑 main 場景 relative，須與修改前的結果（current_setup）逐項相同。"""
    new = json.loads((HERE / "runs_main" / "relative_circle.json").read_text(encoding="utf-8"))["results"][0]
    old = json.loads((BASELINE / "runs_main" / "relative.json").read_text(encoding="utf-8"))["results"][0]
    keys = ("relative_gap", "collision_steps", "decisions")
    same = {key: new[key] == old[key] for key in keys}
    report = {"compared": list(keys), "identical": same, "decisions": len(new["decisions"]),
              "steps": len(new["relative_gap"]), "new_settings": new["settings"]}
    (HERE / "circle_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not all(same.values()):
        raise SystemExit("circle path differs from the pre-change result")


def load(folder: Path) -> dict[str, dict[str, dict]]:
    runs: dict[str, dict[str, dict]] = {name: {} for name in STRATEGIES}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["strategy"] in runs:
            for item in data["results"]:
                runs[data["strategy"]][item["episode"]] = item
    return runs


def aggregate(ms: list[dict]) -> dict:
    leads = [m["first_lead_s"] for m in ms if m["first_lead_s"] is not None]
    return {
        "episodes": len(ms), "episodes_with_lead": len(leads),
        "episodes_ahead_at_end": sum(m["ahead_at_end"] for m in ms),
        "first_lead_s_median": None if not leads else float(np.median(leads)),
        "collision_steps_total": sum(m["collision_steps"] for m in ms),
        "episodes_with_collision": sum(m["collision_steps"] > 0 for m in ms),
        "target_switches_mean": float(np.mean([m["target_switches"] for m in ms])),
        "no_feasible_total": sum(m["no_feasible"] for m in ms),
        "gp_used_share": float(sum(m["gp_used"] for m in ms) / max(sum(m["decisions"] for m in ms), 1)),
        "wall_seconds_mean": float(np.mean([m["wall_seconds"] for m in ms])),
    }


def summarize() -> None:
    shapes = {"circle": load(BASELINE / "runs"), "ellipse": load(HERE / "runs")}
    metrics = {shape: {name: {e: base.episode_metrics(item) for e, item in runs[name].items()}
                       for name in STRATEGIES} for shape, runs in shapes.items()}
    summary, rows = {}, []
    for name in STRATEGIES:
        episodes = sorted(set(metrics["circle"][name]) & set(metrics["ellipse"][name]))
        if not episodes:
            continue
        entry = {shape: aggregate([metrics[shape][name][e] for e in episodes]) for shape in shapes}
        both = [(metrics["ellipse"][name][e]["first_lead_s"], metrics["circle"][name][e]["first_lead_s"])
                for e in episodes]
        led = [(a, b) for a, b in both if a is not None and b is not None]
        entry["paired"] = {
            "both_led": len(led), "ellipse_earlier": sum(a < b for a, b in led),
            "lead_time_diff_median_s": None if not led else float(np.median([a - b for a, b in led])),
            "only_ellipse_led": sum(a is not None and b is None for a, b in both),
            "only_circle_led": sum(a is None and b is not None for a, b in both),
            "fewer_collisions_with_ellipse": sum(metrics["ellipse"][name][e]["collision_steps"]
                                                 < metrics["circle"][name][e]["collision_steps"] for e in episodes),
            "more_collisions_with_ellipse": sum(metrics["ellipse"][name][e]["collision_steps"]
                                                > metrics["circle"][name][e]["collision_steps"] for e in episodes),
        }
        summary[name] = entry
        for e in episodes:
            item = shapes["ellipse"][name][e]
            for shape in shapes:
                rows.append({"strategy": name, "shape": shape, "episode": e,
                             "front_speed": round(item["front_speed"], 3),
                             "attacker_speed": round(item["attacker_speed"], 3), **metrics[shape][name][e]})
    main_scene = {}
    for path in sorted((HERE / "runs_main").glob("*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))["results"][0]
        main_scene[path.stem] = {"settings": item["settings"], **base.episode_metrics(item)}
    for name in ("paper", "relative"):
        path = BASELINE / "runs_main" / f"{name}.json"
        if path.exists():
            item = json.loads(path.read_text(encoding="utf-8"))["results"][0]
            main_scene[f"{name}_circle_before"] = {"settings": item["settings"], **base.episode_metrics(item)}
    summary["main_scene"] = main_scene
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    plot(metrics)


def plot(metrics: dict) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    surface, ink, muted, grid = "#fcfcfb", "#1f1f1d", "#6b6a63", "#e4e3de"
    colors = {"paper": "#1baf7a", "relative": "#2a78d6", "relative_switch": "#eb6834"}
    figure = Figure(figsize=(12, 4.2), layout="constrained", facecolor=surface)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    panels = (("first_lead_s", "First lead > 0.6 m (s)"), ("collision_steps", "Collision-box overlap steps"),
              ("target_switches", "Target-d switches"))
    for axis, (key, title) in zip(axes, panels):
        axis.set_facecolor(surface)
        top = 0.0
        for name in STRATEGIES:
            episodes = sorted(set(metrics["circle"][name]) & set(metrics["ellipse"][name]))
            if not episodes:
                continue
            circle = np.array([metrics["circle"][name][e][key] or np.nan for e in episodes], float)
            ellipse = np.array([metrics["ellipse"][name][e][key] or np.nan for e in episodes], float)
            if key != "first_lead_s":
                circle = np.nan_to_num(circle)
                ellipse = np.nan_to_num(ellipse)
            top = max(top, np.nanmax(circle), np.nanmax(ellipse))
            axis.scatter(circle, ellipse, s=24, color=colors[name], label=name, edgecolors=surface,
                         linewidths=0.6, zorder=3)
        axis.plot([0, top * 1.05], [0, top * 1.05], color=muted, linewidth=0.8, linestyle=":")
        axis.set_title(title, color=ink, fontsize=10, loc="left")
        axis.set_xlabel("Circle r = 0.5 m", color=muted, fontsize=9)
        axis.set_ylabel("Ellipse 0.6 / 0.45 m", color=muted, fontsize=9)
        axis.grid(True, color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, labelsize=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncol=3, frameon=False, fontsize=9, labelcolor=ink)
    figure.savefig(HERE / "paired.png", dpi=150, facecolor=surface)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "main", "check", "summarize"))
    parser.add_argument("strategy", nargs="?", choices=STRATEGIES)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--shape", choices=("circle", "ellipse"), default=None)
    args = parser.parse_args()
    if args.command == "run":
        run(args.strategy, args.shard, args.shape)
    elif args.command == "main":
        run_main_scene(args.strategy, args.shape)
    elif args.command == "check":
        check()
    else:
        summarize()
