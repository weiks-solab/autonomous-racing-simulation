"""Oracle 前車模型的正確性驗證與計時。

重放 12/29 逐條推演＋分段避撞（own_h0.3_w300）的 100 場（攻方照紀錄輸出決策，不呼叫 GP；見 12/31 replay.py），
每一步都用 capture_opponent 取得前車快照。後車給實際行駛軌跡，Oracle 推演 1 s，逐步與實際的前車比較。
重放途中另外插入 Oracle 推演，整場仍須與原紀錄逐項相同，確認推演不影響真實模擬。
對照：部分起點改用沒有內部狀態的新決策器（其餘相同），確認這個比較分辨得出錯誤的推演。

    python verify.py check [--workers 18] [--limit N]   100 場都跑時寫入 verify.json
    python verify.py timing                             單程序計時，寫入 timing.json（電腦閒置時執行）
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "gp_defense_mismatch_replay", HERE.parent / "2026-12-31_gp_defense_mismatch" / "replay.py")
replay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(replay)   # 同時把 BLAS 限制為單執行緒
base = replay.base

import numpy as np  # noqa: E402

import main  # noqa: E402
import strategy.defending as defending  # noqa: E402
from core.track_geometry import signed_longitudinal_gap, track_length  # noqa: E402
from strategy.bicycle_prediction import BicyclePrediction, predict_bicycle_trajectory  # noqa: E402
from strategy.offset_path import start_or_continue_maneuver  # noqa: E402
from strategy.oracle_prediction import OracleOpponentModel, capture_opponent  # noqa: E402
from strategy.paper_rollout_overtaking import PaperRolloutOvertakingStrategy  # noqa: E402

DT, STEPS = 0.02, 50
STARTS = 10                       # 每場的起點數
INSERTED = 3                      # 每場插入推演的時刻數，每個時刻兩條候選（左右各一）
CONTROLS = 2                      # 每場的對照起點數
COLUMNS = ("x_m", "y_m", "yaw_rad", "velocity_mps", "progress_m", "d_m")
GROUPS = {"gap>=2": (2.0, np.inf), "1~2": (1.0, 2.0), "0.8~1": (0.8, 1.0), "0.6~0.8": (0.6, 0.8),
          "0~0.6": (0.0, 0.6), "-0.6~0": (-0.6, 0.0), "gap<-0.6": (-np.inf, -0.6)}
TIMING_CASES = (("gv-000", 2.5), ("gv-000", 1.5), ("gv-001", 0.9), ("gv-001", 0.5), ("gv-001", -0.3))


def replay_episode(episode: str, insert_at=()) -> dict:
    """重放一場；每一步更新前取得前車快照，並在 insert_at 的步插入 Oracle 推演。"""
    log = {"seen": [], "snapshots": [], "attacker": [], "front": [], "inserted": 0}

    class Probing(main.StrategyManager):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            log["configs"] = kwargs["prediction_configs"]   # 與模擬器同一份車輛、控制器與路徑設定
            log["oracle"] = OracleOpponentModel(log["configs"])

        def update(self, observations, track, time_seconds):
            rear, front = observations[base.ATTACKER], observations[base.DEFENDER]
            log["track"] = track
            log["seen"].append((rear, front))
            log["attacker"].append(self.strategies[base.ATTACKER].decision)
            snapshot = capture_opponent(self.strategies[base.DEFENDER], front, time_seconds)
            log["snapshots"].append(snapshot)
            if len(log["seen"]) - 1 in insert_at:
                config = log["configs"][base.ATTACKER]
                plans = [(predict_bicycle_trajectory(
                    rear, track, start_or_continue_maneuver(None, rear.track_position, d, 3.0, track), config, 1.0), 0.0)
                    for d in (-0.6, 0.6)]
                live = capture_opponent(self.strategies[base.DEFENDER], front, time_seconds)
                log["oracle"].rollouts(live, rear, plans, track)
                log["inserted"] += len(plans)
            result = super().update(observations, track, time_seconds)
            log["front"].append((str(result[base.DEFENDER].mode), result[base.DEFENDER].target_d))
            return result

    with patch.object(main, "StrategyManager", Probing):
        log["out"] = replay.run(episode, with_shadow=False)
    return log


def choose_starts(log: dict, rng) -> dict[int, str]:
    """每個車距組、前車 no_feasible、車身接觸與跨越起終點各取一個（有出現才取），其餘隨機補滿。"""
    out, last = log["out"], len(log["seen"]) - 1 - STEPS
    steps = np.arange(last + 1)
    s = np.array([front.track_position.s for _, front in log["seen"]])
    window = lambda flags: np.array([bool(np.any(flags[j:j + STEPS])) for j in steps])   # noqa: E731
    pools = {name: steps[(out["gap"][:last + 1] >= low) & (out["gap"][:last + 1] < high)]
             for name, (low, high) in GROUPS.items()}
    pools = {"front_no_feasible": steps[window(out["front_no_feasible"])], "body_contact": steps[window(out["body"])],
             "lap_crossing": steps[window(np.append(np.diff(s) < -1.0, False))], **pools}
    chosen: dict[int, str] = {}
    for name, pool in pools.items():
        pool = np.setdiff1d(pool, list(chosen))
        if pool.size and len(chosen) < STARTS:
            chosen[int(rng.choice(pool))] = name
    while len(chosen) < STARTS:
        chosen.setdefault(int(rng.integers(last + 1)), "random")
    return chosen


def without_memory(snapshot):
    """對照用：車輛狀態相同，但決策器是新建的，沒有上次決策、maneuver 與上次決策時間。"""
    algorithm = snapshot.algorithm
    return replace(snapshot, algorithm=defending.CostBasedDefenseStrategy(
        algorithm.config, algorithm.ego_id, algorithm.prediction_config))


def compare(log: dict, start: int, snapshot=None) -> dict:
    """後車給實際軌跡，Oracle 的前車與實際前車逐步比較。"""
    track, seen = log["track"], log["seen"][start:start + STEPS + 1]
    plan = BicyclePrediction(tuple(rear.state for rear, _ in seen), (), tuple(k * DT for k in range(STEPS + 1)),
                             tuple(rear.track_position.d for rear, _ in seen))
    rollout, = log["oracle"].rollouts(snapshot or log["snapshots"][start], seen[0][0], [(plan, 0.0)], track)
    path, length = rollout.prediction, track_length(track)
    front = [item for _, item in seen]
    travelled = np.cumsum([0.0, *(signed_longitudinal_gap(a.track_position, b.track_position, length)
                                  for a, b in zip(front, front[1:]))])
    actual = np.array([(f.state.x, f.state.y, f.state.yaw, f.state.velocity, p, f.track_position.d)
                       for f, p in zip(front, travelled)])
    predicted = np.array([(q.x, q.y, q.yaw, q.velocity, p, d)
                          for q, p, d in zip(path.states, path.progress, path.offsets)])
    difference = np.abs(predicted - actual)
    difference[:, 2] = np.minimum(difference[:, 2], 2.0 * np.pi - difference[:, 2])
    decisions = log["front"][start:start + STEPS]
    mismatches = sum(a != b for a, b in zip(zip(rollout.modes, rollout.target_ds), decisions))
    # 1 s 內前車 d 的最大變化與換目標次數，用來確認樣本中前車確實有動作
    return {"max_abs": difference.max(axis=0).tolist(), "decision_mismatches": mismatches,
            "front_d_change": float(np.abs(actual[:, 5] - actual[0, 5]).max()),
            "target_changes": sum(a[1] != b[1] for a, b in zip(decisions, decisions[1:]))}


def check_episode(episode: str) -> dict:
    started = time.perf_counter()
    rng = np.random.default_rng([20261231, int(episode.split("-")[1])])
    insert_at = set(rng.choice(1050, INSERTED, replace=False).tolist())
    log = replay_episode(episode, insert_at)
    out, rows = log["out"], []
    for start, reason in sorted(choose_starts(log, rng).items()):
        gap = float(out["gap"][start])
        previous = log["snapshots"][start].algorithm.last_evaluation_time
        rows.append({"start": start, "reason": reason, "gap": round(gap, 4),
                     "group": next(name for name, (low, high) in GROUPS.items() if low <= gap < high),
                     # 起點距前車上次決策幾步；3 表示這一步就要決策
                     "steps_since_decision": round(start - previous / DT) if np.isfinite(previous) else None,
                     "front_no_feasible": bool(np.any(out["front_no_feasible"][start:start + STEPS])),
                     "body_contact": bool(np.any(out["body"][start:start + STEPS + 1])),
                     "lap_crossing": bool(np.any(np.diff([f.track_position.s for _, f in
                                                          log["seen"][start:start + STEPS + 1]]) < -1.0)),
                     **compare(log, start)})
    controls = [compare(log, int(start), without_memory(log["snapshots"][start]))["max_abs"]
                for start in rng.choice([row["start"] for row in rows], CONTROLS, replace=False)]
    return {"episode": episode, "controls": controls, "inserted": log["inserted"], "rows": rows,
            "replay": {k: v for k, v in out["check"].items() if k.endswith("identical")},
            "seconds": round(time.perf_counter() - started, 1)}


def check(workers: int, limit: int) -> None:
    started = time.perf_counter()
    with ProcessPoolExecutor(min(workers, limit)) as pool:
        results = list(pool.map(check_episode, [f"gv-{n:03d}" for n in range(limit)]))
    rows = [row for item in results for row in item["rows"]]
    worst = np.array([row["max_abs"] for row in rows])
    exact = (worst == 0.0).all(axis=1) & np.array([row["decision_mismatches"] == 0 for row in rows])
    controls = np.array([value for item in results for value in item["controls"]])
    subsets = {name: np.array([row["group"] == name for row in rows]) for name in GROUPS}
    subsets |= {name: np.array([row[name] for row in rows]) for name in
                ("front_no_feasible", "body_contact", "lap_crossing")}
    report = {
        "episodes": len(results), "starts": len(rows), "steps_compared": len(rows) * STEPS,
        "max_abs_difference": dict(zip(COLUMNS, worst.max(axis=0).tolist())),
        "decision_mismatches": sum(row["decision_mismatches"] for row in rows),
        "starts_identical": int(exact.sum()),
        "by_subset": {name: {"starts": int(mask.sum()), "identical": int(exact[mask].sum())}
                      for name, mask in subsets.items()},
        "steps_since_decision": dict(sorted(Counter(str(row["steps_since_decision"]) for row in rows).items())),
        "front_d_change_m": {"median": round(float(np.median([r["front_d_change"] for r in rows])), 4),
                             "max": round(max(r["front_d_change"] for r in rows), 4)},
        "starts_with_target_change": sum(row["target_changes"] > 0 for row in rows),
        "control_without_memory": {
            "starts": len(controls), "identical": int((controls == 0.0).all(axis=1).sum()),
            "max_d_difference_m": {"median": float(np.median(controls[:, 5])), "max": float(controls[:, 5].max())}},
        "inserted_rollouts": sum(item["inserted"] for item in results),
        "replay_identical_after_insertion": {key: sum(item["replay"][key] for item in results)
                                             for key in results[0]["replay"]},
        "wall_seconds": round(time.perf_counter() - started, 1),
        "slowest_episode_seconds": max(item["seconds"] for item in results),
    }
    if limit == 100:
        (HERE / "verify.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    for row in [row for row, same in zip(rows, exact) if not same][:10]:
        print(row)


def timing() -> None:
    """每個時刻用正式規劃器的全部候選（目標 d × 速度要求）逐條計時，並計算重複的前車自行車推演。"""
    logs = {episode: replay_episode(episode) for episode in dict.fromkeys(name for name, _ in TIMING_CASES)}
    singles, moments = [], []
    real = defending.predict_bicycle_trajectory
    for episode, gap in TIMING_CASES:
        log = logs[episode]
        limit = len(log["seen"]) - 1
        start = int(np.argmin(np.abs(log["out"]["gap"][:limit] - gap)))
        (rear, front), track, now = log["seen"][start], log["track"], start * DT
        config = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
        planner = PaperRolloutOvertakingStrategy(config, log["configs"][base.ATTACKER], log["configs"])
        planner.decision = log["attacker"][start]
        actual_gap = float(log["out"]["gap"][start])
        plans = [(planner._plan_candidate(rear, track, *key)[1], 0.0)
                 for key in planner._candidate_keys(rear, track, front, actual_gap)]
        calls = []

        def counted(vehicle, road, maneuver, *args, **kwargs):
            calls.append((vehicle.state, maneuver))
            return real(vehicle, road, maneuver, *args, **kwargs)

        times = []
        with patch.object(defending, "predict_bicycle_trajectory", counted):
            for plan in plans:
                begun = time.perf_counter()
                log["oracle"].rollouts(log["snapshots"][start], rear, [plan], track)
                times.append(time.perf_counter() - begun)
        singles += times
        moments.append({"episode": episode, "t": round(now, 2), "gap": round(actual_gap, 3), "candidates": len(plans),
                        "total_seconds": round(sum(times), 2), "median_seconds": round(float(np.median(times)), 3),
                        "front_bicycle_rollouts": len(calls), "distinct": len(set(calls))})
    report = {
        "rollouts": len(singles), "steps_per_rollout": STEPS,
        "single_seconds": {"median": round(float(np.median(singles)), 3),
                           "p90": round(float(np.percentile(singles, 90)), 3),
                           "min": round(min(singles), 3), "max": round(max(singles), 3)},
        "front_bicycle_rollouts_repeated": round(1.0 - sum(m["distinct"] for m in moments)
                                                 / sum(m["front_bicycle_rollouts"] for m in moments), 3),
        "moments": moments}
    (HERE / "timing.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "timing"))
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    check(args.workers, args.limit) if args.command == "check" else timing()
