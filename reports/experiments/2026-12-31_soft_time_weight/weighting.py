"""時間加權軟懲罰的閉迴路實驗：Oracle 逐條推演，r ∈ {1, 2, 4, 8, 16}，其餘沿用 12/31 rollout_2x2。

只改 RelativeOvertakingConfig.soft_time_ratio。r=1 全部重跑，與 rollout_2x2 的 Oracle 逐條結果逐步核對。
除 rollout_2x2 的紀錄外，每條候選另記軟段的侵入（SOFT_FIELDS）與各 r 下的軟懲罰成本，
可在同一狀態下比較不同 r 會選哪一條（影子評估），也能追蹤成本隨侵入接近的變化。

    python weighting.py drive     105 場，每場一檔寫入 runs/；已完成者跳過
    python weighting.py check     重現、設定與 Oracle 重放核對，寫入 check.json
    python weighting.py timing    五種 r 各一程序跑 main 前 12 s，寫入 timing/（電腦閒置時執行）
    python analysis.py            彙整、成對比較、個案與圖
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-31_rollout_2x2"))

import compare  # noqa: E402
import numpy as np  # noqa: E402

from strategy.collision_check import states_at_times  # noqa: E402
from strategy.responsibility import (  # noqa: E402
    PairPrediction, intrusion, responsibility_constraint, soft_time_weights,
)

ev, sweep, main = compare.ev, compare.sweep, compare.main
RUNS, TIMING = HERE / "runs", HERE / "timing"
GROUP = "oracle_per_candidate"
RATIOS = (1.0, 2.0, 4.0, 8.0, 16.0)
NAMES = tuple(f"r{ratio:g}" for ratio in RATIOS)
RATIO_OF = dict(zip(NAMES, RATIOS))
# 每條候選：軟段第一次侵入的時間（s）、最大侵入 e 與其時間；沒有侵入為 null。之後依序是各 r 的軟懲罰成本。
SOFT_FIELDS = ("first_time", "max_depth", "max_time", *(f"cost_{name}" for name in NAMES))
_probe = compare.probe


def soft_profile(attacker, own, other, candidate, front, responsible: bool) -> list:
    """以攻方自己的設定重算一條可行候選的軟段侵入，並換算各 r 的成本。"""
    config, prediction = attacker.config, candidate.prediction
    times = np.asarray(prediction.times)
    soft = times > config.hard_horizon + 1e-9
    count = len(times) - 1
    if not responsible or not soft.any():
        return [None, None, None, *(0.0 for _ in RATIOS)]
    pair = PairPrediction(other.vehicle_id, other.geometry, states_at_times(front, prediction.times), np.zeros(len(times)))
    depth = intrusion(responsibility_constraint(
        prediction.states, own.geometry, pair, config.responsibility, use_bound=False), config.responsibility)[soft]
    costs = [config.soft_violation_weight * float(np.sum(soft_time_weights(times[soft], ratio) * depth**2)) / count
             for ratio in RATIOS]
    current = costs[RATIOS.index(config.soft_time_ratio)]
    if abs(current - candidate.soft_violation_cost) > 1e-9:
        raise RuntimeError(f"soft cost mismatch: {current} != {candidate.soft_violation_cost}")
    hits = np.flatnonzero(depth > 0.0)
    if not hits.size:
        return [None, None, None, *costs]
    deepest = int(depth.argmax())
    return [round(float(times[soft][hits[0]]), 4), round(float(depth[deepest]), 5),
            round(float(times[soft][deepest]), 4), *(round(cost, 6) for cost in costs)]


def probe(attacker, own, other, track) -> dict:
    result = _probe(attacker, own, other, track)
    rows = []
    for c in attacker.last_candidates:
        if not c.feasible:
            rows.append(None)
            continue
        ours = attacker._candidate_rollouts.get((c.maneuver.target_d, c.speed_limit))
        front = attacker.last_target_prediction if ours is None else ours[0]
        rows.append(soft_profile(attacker, own, other, c, front, result["responsible"]))
    result["soft"] = rows
    return result


def run_one(name: str, scenario: dict) -> dict:
    base_patches = ev.config_patches

    def patches(model: str) -> dict:
        result = base_patches(model)
        paper = result["PAPER_ROLLOUT_OVERTAKING_CONFIG"]
        result["PAPER_ROLLOUT_OVERTAKING_CONFIG"] = replace(
            paper, relative=replace(paper.relative, soft_time_ratio=RATIO_OF[name]))
        return result

    with patch.object(ev, "config_patches", patches), patch.object(compare, "probe", probe):
        return {**compare.run_one(GROUP, scenario), "soft_time_ratio": RATIO_OF[name]}


# ---------- 執行 ----------

def path_of(name: str, episode: str) -> Path:
    return RUNS / name / f"{episode}.json"


def load(name: str) -> dict[str, dict]:
    return compare.read(RUNS / name)


def task(name: str, episode: str) -> tuple[str, str, float]:
    result = run_one(name, ev.scenarios()[episode])
    ev._save(path_of(name, episode), result)
    return name, episode, result["wall_seconds"]


def drive(workers: int = 18) -> None:
    jobs = [(name, episode) for episode in ("main", *(e for e in ev.scenarios() if e != "main")) for name in NAMES]
    jobs = [job for job in jobs if not path_of(*job).exists()]
    started = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(task, *job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            name, episode, wall = future.result()
            print(f"[{done}/{len(jobs)}] {name} {episode} {wall:.0f} s", flush=True)
    print(f"done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def _timing(name: str) -> str:
    with patch.object(main, "SIMULATION_SECONDS", ev.TIMING_SECONDS):
        result = run_one(name, ev.scenarios()["main"])
    ev._save(TIMING / f"{name}.json", result)
    return f"{name}: median {np.median([d['ms'] for d in result['decisions']]):.0f} ms"


def timing() -> None:
    with ProcessPoolExecutor(len(NAMES)) as pool:
        for text in pool.map(_timing, NAMES):
            print(text, flush=True)


# ---------- 核對 ----------

def _replay(name: str, episode: str) -> bool:
    """攻方照紀錄輸出決策、不執行 Oracle，兩車軌跡須逐步相同。"""
    stored = json.loads(path_of(name, episode).read_text(encoding="utf-8"))
    again = ev.run_one("oracle", ev.scenarios()[episode], recorded=stored)
    return again["states"] == stored["states"] and again["body"] == stored["body"]


def check() -> None:
    runs = {name: load(name) for name in NAMES}
    original = compare.load(GROUP)
    report = {"runs": {name: len(items) for name, items in runs.items()}}
    keys = ("t", "target_d", "speed_limit", "mode", "candidates", "plan", "all_candidates")
    same, settings = 0, []
    for episode, old in original.items():
        new = runs["r1"][episode]
        same += bool(old["states"] == new["states"] and old["body"] == new["body"]
                     and [[d[k] for k in keys] for d in old["decisions"]] == [[d[k] for k in keys] for d in new["decisions"]])
        for name in NAMES:
            item = runs[name][episode]
            expected = json.loads(json.dumps(old["settings"]))
            expected["attacker"]["soft_time_ratio"] = RATIO_OF[name]
            scene = all(old[k] == item[k] for k in ("origin", "initial_gap", "front_speed", "attacker_speed", "ellipse"))
            if item["settings"] != expected or not scene:
                settings.append(f"{name}/{episode}")
    report["r1_vs_rollout_2x2"] = {"compared": len(original), "identical": same}
    report["settings_differences"] = settings
    with ProcessPoolExecutor(18) as pool:
        futures = [pool.submit(_replay, name, episode) for name in NAMES for episode in runs[name]]
        results = [future.result() for future in futures]
    report["replay_without_oracle"] = {"compared": len(results), "identical": sum(results)}
    (HERE / "check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    {"drive": drive, "check": check, "timing": timing}[sys.argv[1]]()
