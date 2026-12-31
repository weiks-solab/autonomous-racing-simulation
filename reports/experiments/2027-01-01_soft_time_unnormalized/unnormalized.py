"""非正規化時間加權軟懲罰的閉迴路實驗：γ(t)=r^(1−τ)，最遠點維持 1、最近點為 r；另有等平均的固定權重對照。

A 原版（r=1，w）；B～D 時間加權 r=4／8／16，w 不變；E～G 不加權，w×mean(γ)，依序對應 B～D。
其餘沿用 12/31 soft_time_weight（Oracle 逐條推演）。A 全部重跑，與該實驗的 r=1 逐步核對。
mean(γ) 由設定的預測時域、時間步與硬剔除時間算出，每條候選再以實際時間格點核對。

    python unnormalized.py drive     147 場，每場一檔寫入 runs/；已完成者跳過
    python unnormalized.py check     重現、設定與 Oracle 重放核對，寫入 check.json
    python unnormalized.py timing    七組各一程序跑 main 前 12 s，寫入 timing/（電腦閒置時執行）
    python summary.py                彙整、成對比較、避讓診斷與圖
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-31_soft_time_weight"))

import numpy as np  # noqa: E402
import weighting  # noqa: E402

from strategy.bicycle_prediction import rollout_times  # noqa: E402
from strategy.collision_check import states_at_times  # noqa: E402
from strategy.responsibility import (  # noqa: E402
    PairPrediction, intrusion, responsibility_constraint, soft_time_weights,
)

compare, ev, main = weighting.compare, weighting.ev, weighting.main
RUNS, TIMING = HERE / "runs", HERE / "timing"
SCENARIO_GROUP = weighting.GROUP          # oracle_per_candidate
_probe = compare.probe


@dataclass(frozen=True)
class Group:
    ratio: float                 # 時間加權的首尾倍率；1 為不加權
    equivalent: float = 1.0      # 固定權重乘上這個倍率的 mean(γ)；1 為不放大


GROUPS = {"A": Group(1.0), "B": Group(4.0), "C": Group(8.0), "D": Group(16.0),
          "E": Group(1.0, 4.0), "F": Group(1.0, 8.0), "G": Group(1.0, 16.0)}
NAMES = tuple(GROUPS)
PAIRED = (("B", "E"), ("C", "F"), ("D", "G"))      # 時間加權與等平均固定權重
# 每條候選：軟段第一次侵入的時間（s）、最大侵入 e 與其時間；沒有侵入為 null。之後依序是各組設定下的軟懲罰成本。
SOFT_FIELDS = ("first_time", "max_depth", "max_time", *(f"cost_{name}" for name in NAMES))


def soft_grid(relative) -> np.ndarray:
    """軟段的預測時間點，取自設定的時域、時間步與硬剔除時間。"""
    times = np.asarray(rollout_times(relative.prediction_horizon, main.MODEL_CONFIG.time_step))
    return times[times > relative.hard_horizon + 1e-9]


def mean_weight(grid: np.ndarray, ratio: float) -> float:
    """全部軟段時間點的平均 γ，包含沒有侵入的點。"""
    return float(soft_time_weights(grid, ratio, normalized=False).mean())


def settings_of(name: str, relative) -> dict:
    """某組要覆寫的設定；relative 為原版。"""
    group = GROUPS[name]
    return {"soft_time_ratio": group.ratio, "soft_time_normalized": False,
            "soft_violation_weight": relative.soft_violation_weight * mean_weight(soft_grid(relative), group.equivalent)}


def make_probe(name: str, base):
    """base 為原版設定；每條候選的侵入換算成七組的軟懲罰，並核對本組等於規劃器實際使用的成本。"""
    options = {n: settings_of(n, base) for n in NAMES}

    def costs(times, depth, count) -> list[float]:
        return [o["soft_violation_weight"] * float(np.sum(soft_time_weights(times, o["soft_time_ratio"], False) * depth**2))
                / count for o in options.values()]

    def profile(attacker, own, other, candidate, front, responsible: bool) -> list:
        config, prediction = attacker.config, candidate.prediction
        times = np.asarray(prediction.times)
        soft = times > config.hard_horizon + 1e-9
        if not np.array_equal(times[soft], soft_grid(config)):
            raise RuntimeError("candidate grid differs from the configured grid; mean(gamma) would not match")
        depth = np.zeros(int(soft.sum()))
        if responsible:
            pair = PairPrediction(other.vehicle_id, other.geometry, states_at_times(front, prediction.times), np.zeros(len(times)))
            depth = intrusion(responsibility_constraint(
                prediction.states, own.geometry, pair, config.responsibility, use_bound=False), config.responsibility)[soft]
        values = costs(times[soft], depth, len(times) - 1)
        used = values[NAMES.index(name)]
        if abs(used - candidate.soft_violation_cost) > 1e-9 * max(1.0, abs(used)):
            raise RuntimeError(f"soft cost mismatch: {used} != {candidate.soft_violation_cost}")
        hits = np.flatnonzero(depth > 0.0)
        if not hits.size:
            return [None, None, None, *values]
        deepest = int(depth.argmax())
        return [round(float(times[soft][hits[0]]), 4), round(float(depth[deepest]), 5),
                round(float(times[soft][deepest]), 4), *(round(v, 6) for v in values)]

    def probe(attacker, own, other, track) -> dict:
        result, rows = _probe(attacker, own, other, track), []
        for c in attacker.last_candidates:
            if not c.feasible:
                rows.append(None)
                continue
            ours = attacker._candidate_rollouts.get((c.maneuver.target_d, c.speed_limit))
            front = attacker.last_target_prediction if ours is None else ours[0]
            rows.append(profile(attacker, own, other, c, front, result["responsible"]))
        result["soft"] = rows
        return result

    return probe


def run_one(name: str, scenario: dict) -> dict:
    base_patches = ev.config_patches
    original = base_patches("oracle")["PAPER_ROLLOUT_OVERTAKING_CONFIG"].relative

    def patches(model: str) -> dict:
        result = base_patches(model)
        paper = result["PAPER_ROLLOUT_OVERTAKING_CONFIG"]
        result["PAPER_ROLLOUT_OVERTAKING_CONFIG"] = replace(
            paper, relative=replace(paper.relative, **settings_of(name, paper.relative)))
        return result

    with patch.object(ev, "config_patches", patches), patch.object(compare, "probe", make_probe(name, original)):
        return {**compare.run_one(SCENARIO_GROUP, scenario), "group": name}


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
    original = weighting.load("r1")
    keys = ("t", "target_d", "speed_limit", "mode", "candidates", "plan", "all_candidates")
    same, settings = 0, []
    relative = ev.config_patches("oracle")["PAPER_ROLLOUT_OVERTAKING_CONFIG"].relative
    grid = soft_grid(relative)
    for episode, old in original.items():
        new = runs["A"][episode]
        same += bool(old["states"] == new["states"] and old["body"] == new["body"]
                     and [[d[k] for k in keys] for d in old["decisions"]] == [[d[k] for k in keys] for d in new["decisions"]])
        for name in NAMES:
            item = runs[name][episode]
            expected = json.loads(json.dumps(old["settings"]))
            expected["attacker"].update(settings_of(name, relative))
            scene = all(old[k] == item[k] for k in ("origin", "initial_gap", "front_speed", "attacker_speed", "ellipse"))
            if item["settings"] != expected or not scene:
                settings.append(f"{name}/{episode}")
    report = {"runs": {name: len(items) for name, items in runs.items()},
              "A_vs_soft_time_weight_r1": {"compared": len(original), "identical": same},
              "settings_differences": settings,
              "soft_grid": {"points": len(grid), "first_s": round(float(grid[0]), 4), "last_s": round(float(grid[-1]), 4)},
              "mean_gamma": {f"r{r:g}": round(mean_weight(grid, r), 6) for r in (4.0, 8.0, 16.0)},
              "weights": {name: round(settings_of(name, relative)["soft_violation_weight"], 4) for name in NAMES}}
    with ProcessPoolExecutor(18) as pool:
        futures = [pool.submit(_replay, name, episode) for name in NAMES for episode in runs[name]]
        results = [future.result() for future in futures]
    report["replay_without_oracle"] = {"compared": len(results), "identical": sum(results)}
    (HERE / "check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    {"drive": drive, "check": check, "timing": timing}[sys.argv[1]]()
