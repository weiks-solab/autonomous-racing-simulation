"""攻方避撞橢圓大小的閉迴路敏感度：GP shared 與 Oracle shared 各測三組半軸，其餘沿用 12/31 oracle_shared。

只覆寫攻方 relative.responsibility 的橢圓半軸；守方 DEFENSE_CONFIG 不變，硬剔除與軟懲罰都用同一個橢圓。
原版 0.65／0.45 m 直接讀取 2026-12-31_oracle_shared/runs，另以本腳本重跑 REPEAT 的場次核對。
除 oracle_shared 的紀錄外，另記每次決策的責任狀態與選中候選 0～0.3 s 的預測相對位置，以及守方的決策模式。

    python sweep.py drive     84 場＋核對場次，每場一檔寫入 runs/；已完成者跳過
    python sweep.py check     設定與重現核對，寫入 check.json
    python summarize.py       彙整、成對比較與接觸分析
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "2026-12-31_oracle_shared"
sys.path.insert(0, str(BASELINE))

import evaluate as ev  # noqa: E402  （oracle_shared 的執行腳本，同時設定單執行緒）
import numpy as np  # noqa: E402

import main  # noqa: E402
from core.track_geometry import signed_longitudinal_gap, track_length  # noqa: E402
from strategy.collision_check import states_at_times  # noqa: E402
from strategy.responsibility import body_centers, collision_length  # noqa: E402

RUNS = HERE / "runs"
MODELS = ("oracle", "gp")
SIZES = {"0.65": (0.65, 0.45), "0.72": (0.72, 0.50), "0.75": (0.75, 0.52)}   # 縱向／橫向半軸，m
ORIGINAL = "0.65"
REPEAT = (("oracle", "pv-007"), ("oracle", "pv-013"), ("gp", "pv-006"))      # 原版重跑核對
ATTACKER, DEFENDER = ev.base.ATTACKER, ev.base.DEFENDER
LOG_STEPS = 16                                                              # 0～0.3 s，含 t=0


def run_one(model: str, size: str, scenario: dict) -> dict:
    longitudinal, lateral = SIZES[size]
    base_patches = ev.config_patches
    probes, defender_log = [], []

    def patches(name: str) -> dict:
        result = base_patches(name)
        paper = result["PAPER_ROLLOUT_OVERTAKING_CONFIG"]
        shape = replace(paper.relative.responsibility, ellipse_longitudinal=longitudinal, ellipse_lateral=lateral)
        result["PAPER_ROLLOUT_OVERTAKING_CONFIG"] = replace(paper, relative=replace(paper.relative, responsibility=shape))
        return result

    class Probed(main.StrategyManager):
        def update(self, observations, track, time_seconds):
            result = super().update(observations, track, time_seconds)
            attacker = self.strategies[ATTACKER]
            if attacker.last_evaluation_time == time_seconds:
                own, other = observations[ATTACKER], observations[DEFENDER]
                probes.append(probe(attacker, own, other, track))
            decision = result[DEFENDER]
            entry = [str(decision.mode), decision.target_d]
            if not defender_log or defender_log[-1][1:] != entry:
                defender_log.append([round(time_seconds, 3), *entry])
            return result

    with patch.object(ev, "config_patches", patches), patch.object(main, "StrategyManager", Probed):
        result = ev.run_one(model, scenario)
    if len(probes) != len(result["decisions"]):
        raise RuntimeError("probe log and decision log differ in length")
    for decision, extra in zip(result["decisions"], probes):
        decision.update(extra)
    result.update(ellipse=[longitudinal, lateral], defender_decisions=defender_log)
    return result


def probe(attacker, own, other, track) -> dict:
    """責任狀態與選中候選的預測相對位置（守方車身座標：縱向、橫向、航向差 rad），每 0.02 s 一點。"""
    # 與 responsibility.center_gap_now 相同：後軸 s 差補上中心偏移；> −L̄ 時攻方負責。
    gap = (signed_longitudinal_gap(own.track_position, other.track_position, track_length(track))
           + other.geometry.rear_axle_to_center - own.geometry.rear_axle_to_center)
    half_sum = (collision_length(own.geometry) + collision_length(other.geometry)) / 2.0
    index = next(i for i, c in enumerate(attacker.decision.candidate_snapshot.candidates) if c.selected)
    chosen = attacker.last_candidates[index].prediction
    states = chosen.states[:LOG_STEPS]
    front = states_at_times(attacker.last_target_prediction, chosen.times)[:LOG_STEPS]
    gaps = body_centers(states, own.geometry) - body_centers(front, other.geometry)
    yaw = np.array([state.yaw for state in front])
    along = gaps[:, 0] * np.cos(yaw) + gaps[:, 1] * np.sin(yaw)
    across = -gaps[:, 0] * np.sin(yaw) + gaps[:, 1] * np.cos(yaw)
    turn = [float(np.angle(np.exp(1j * (a.yaw - b.yaw)))) for a, b in zip(states, front)]
    return {"center_gap": round(gap, 4), "responsible": gap > -half_sum,
            "plan": [[round(float(v), 4) for v in row] for row in zip(along, across, turn)]}


def path_of(model: str, size: str, episode: str) -> Path:
    return RUNS / f"{model}_{size}" / f"{episode}.json"


def load(model: str, size: str) -> dict[str, dict]:
    if size == ORIGINAL:
        return ev.load(model)
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((RUNS / f"{model}_{size}").glob("*.json"))}


def task(model: str, size: str, episode: str) -> tuple[str, str, str, float]:
    result = run_one(model, size, ev.scenarios()[episode])
    ev._save(path_of(model, size, episode), result)
    return model, size, episode, result["wall_seconds"]


def drive(gp_workers: int = 7, workers: int = 14) -> None:
    jobs = [(model, ORIGINAL, episode) for model, episode in REPEAT]
    jobs += [(model, size, episode) for size in SIZES if size != ORIGINAL for episode in ev.scenarios() for model in MODELS]
    jobs = [job for job in jobs if not path_of(*job).exists()]
    started = time.perf_counter()
    with ProcessPoolExecutor(gp_workers) as heavy, ProcessPoolExecutor(workers) as light:
        futures = [(heavy if job[0] == "gp" else light).submit(task, *job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            model, size, episode, wall = future.result()
            print(f"[{done}/{len(jobs)}] {model} {size} {episode} {wall:.0f} s", flush=True)
    print(f"done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def check() -> None:
    """原版重跑逐步相同；每場與原版相比，設定只差攻方橢圓半軸，守方、場景與 paper 設定完全相同。"""
    report = {"repeat": {}, "runs": {}, "settings_differences": []}
    for model, episode in REPEAT:
        old = ev.load(model)[episode]
        new = json.loads(path_of(model, ORIGINAL, episode).read_text(encoding="utf-8"))
        keys = ("t", "target_d", "speed_limit", "mode", "candidates")
        report["repeat"][f"{model}/{episode}"] = bool(
            old["states"] == new["states"] and old["body"] == new["body"]
            and [[d[k] for k in keys] for d in old["decisions"]] == [[d[k] for k in keys] for d in new["decisions"]])
    for model in MODELS:
        old = ev.load(model)
        for size, axes in SIZES.items():
            if size == ORIGINAL:
                continue
            runs = load(model, size)
            report["runs"][f"{model}_{size}"] = len(runs)
            for episode, item in runs.items():
                a, b = json.loads(json.dumps(old[episode]["settings"])), item["settings"]
                shape = a["attacker"]["responsibility"]
                shape["ellipse_longitudinal"], shape["ellipse_lateral"] = axes
                same_scene = all(old[episode][k] == item[k] for k in ("origin", "initial_gap", "front_speed", "attacker_speed"))
                if a != b or not same_scene or tuple(item["ellipse"]) != axes:
                    report["settings_differences"].append(f"{model}_{size}/{episode}")
    (HERE / "check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    {"drive": drive, "check": check}[sys.argv[1]]()
