"""kmdkl（兩個 GP 都沒看過的賽道）上的成對閉迴路比較：paper_rollout_overtake 用 v1 與 coverage 版 GP，另加不用 GP 的 relative_overtake。

初始條件與單場執行沿用 2026-12-02_current_setup/evaluate.py（20 組、seed 20261202、前車 3～6 m/s、攻方快 0.5～1.0 m/s、相距 2～5 m），
其餘設定一律讀 main 目前的值，只覆寫賽道與 PAPER_GP_MODEL_PATH。
    python closed_loop.py run <變體> [--shard i/n]   結果寫入 runs/<變體>_<i>of<n>.json
    python closed_loop.py summarize                 輸出 summary.json、per_episode.csv
變體：paper_v1、paper_coverage、relative。
"""

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache/matplotlib"))

import numpy as np  # noqa: E402

import main  # noqa: E402
from core.track_geometry import track_length  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "current_setup_evaluate", PROJECT_ROOT / "reports/experiments/2026-12-02_current_setup/evaluate.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

TRACK = "kmdkl"
VARIANTS = {   # 名稱: (evaluate.py 的策略, GP 精簡檔)
    "paper_v1": ("paper", "models/compact/paper_gp_v1.npz"),
    "paper_coverage": ("paper", "models/compact/paper_gp_coverage_v1.npz"),
    "relative": ("relative", None),
}


def run(variant: str, shard: str) -> None:
    strategy, model = VARIANTS[variant]
    index, count = (int(value) for value in shard.split("/"))
    overrides = {"TRACK_NAME": TRACK, "TRACK_MIRROR": False}
    if model is not None:
        overrides["PAPER_GP_MODEL_PATH"] = model
    with patch.multiple(main, **overrides):
        scenarios = base.scenarios(track_length(main.create_demo_track()))[index::count]
        results = []
        for scenario in scenarios:
            result = base.run_one(strategy, scenario)
            results.append(result)
            print(f"{variant} {scenario['episode']}: {json.dumps(base.episode_metrics(result))}", flush=True)
    out = HERE / "runs"
    out.mkdir(exist_ok=True)
    (out / f"{variant}_{index}of{count}.json").write_text(json.dumps(
        {"variant": variant, "strategy": strategy, "model": model, "track": TRACK, "width": main.TRACK_WIDTH,
         "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "results": results}) + "\n", encoding="utf-8")


def summarize() -> None:
    runs: dict[str, dict[str, dict]] = {name: {} for name in VARIANTS}
    for path in sorted((HERE / "runs").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data["results"]:
            runs[data["variant"]][item["episode"]] = item
    episodes = sorted(set.intersection(*(set(items) for items in runs.values())))
    rows, totals = [], {}
    for variant in VARIANTS:
        metrics = []
        for episode in episodes:
            item = runs[variant][episode]
            m = base.episode_metrics(item)
            off: dict[str, int] = {}
            for decision in item["decisions"]:
                if decision["gp_off"]:
                    off[decision["gp_off"]] = off.get(decision["gp_off"], 0) + 1
            curvature_off = sum(value for key, value in off.items() if "curvature" in key)
            metrics.append({**m, "curvature_off": curvature_off, "gp_off": off})
            rows.append({"variant": variant, "episode": episode, "front_speed": round(item["front_speed"], 3),
                         "attacker_speed": round(item["attacker_speed"], 3),
                         "initial_gap": round(item["initial_gap"], 3),
                         **{key: value for key, value in m.items()}, "curvature_off": curvature_off,
                         "gp_off": json.dumps(off)})
        leads = [m["first_lead_s"] for m in metrics if m["first_lead_s"] is not None]
        reasons: dict[str, int] = {}
        for m in metrics:
            for key, value in m["gp_off"].items():
                reasons[key] = reasons.get(key, 0) + value
        totals[variant] = {
            "episodes": len(metrics),
            "overtakes": sum(m["first_lead_s"] is not None for m in metrics),
            "ahead_at_end": sum(m["ahead_at_end"] for m in metrics),
            "median_first_lead_s": float(np.median(leads)) if leads else None,
            "collision_steps": sum(m["collision_steps"] for m in metrics),
            "episodes_with_collision": sum(m["collision_steps"] > 0 for m in metrics),
            "target_switches_mean": float(np.mean([m["target_switches"] for m in metrics])),
            "no_feasible": sum(m["no_feasible"] for m in metrics),
            "decisions": sum(m["decisions"] for m in metrics),
            "gp_used": sum(m["gp_used"] for m in metrics),
            "gp_off": dict(sorted(reasons.items())),
            "curvature_off": sum(m["curvature_off"] for m in metrics),
        }
    (HERE / "closed_loop_summary.json").write_text(
        json.dumps({"track": TRACK, "episodes": episodes, "variants": {k: list(v) for k, v in VARIANTS.items()},
                    "totals": totals}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (HERE / "closed_loop_per_episode.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(totals, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run", "summarize"))
    parser.add_argument("variant", nargs="?", choices=tuple(VARIANTS))
    parser.add_argument("--shard", default="0/1")
    arguments = parser.parse_args()
    if arguments.mode == "run":
        if arguments.variant is None:
            parser.error("run requires a variant")
        run(arguments.variant, arguments.shard)
    else:
        summarize()
