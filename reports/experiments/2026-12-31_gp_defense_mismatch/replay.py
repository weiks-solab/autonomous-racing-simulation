"""重放 12/29 逐條推演＋分段避撞（own_h0.3_w300）的 100 場，補記兩車完整狀態；不呼叫 GP。

12/29 的紀錄只有車距與前車 d。攻方每次決策的目標 d 與速度要求都有原值，橫移規劃只由前一次規劃、目標與當下位置決定，
因此攻方直接照紀錄輸出，守方與車輛模型照常執行，就能還原整場。每場都與原紀錄逐項核對。

同時在每個預測起點另跑「影子守方」：後車照實際軌跡走，前車從同一狀態出發 1 s，
守方設定換成 GP 訓練資料當時的設定（路寬、留距、候選、避碰責任），其餘不變。
部分起點另用目前設定跑一次，必須與實際紀錄完全相同，用來確認影子守方的模擬正確。

    python replay.py [--workers 20] [--limit N]    寫入 states/<episode>.npz（只在本機）與 replay_check.json
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import copy
from dataclasses import replace
import importlib.util
import io
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "2026-12-29_staged_generalization"
_spec = importlib.util.spec_from_file_location("staged_generalization_evaluate", SOURCE / "evaluate.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)
dp, ev, base = gen.dp, gen.ev, gen.base

import numpy as np  # noqa: E402

import main  # noqa: E402
from core.track_geometry import world_to_track  # noqa: E402
from strategy.base import StrategyDecision  # noqa: E402
from strategy.interaction_features import heading_error  # noqa: E402
from strategy.observations import create_vehicle_observation  # noqa: E402
from strategy.offset_path import generate_offset_track, start_or_continue_maneuver  # noqa: E402
from strategy.responsibility import ResponsibilityConfig  # noqa: E402

STRATEGY = "own_h0.3_w300"
STATES = HERE / "states"
DT, STRIDE, HISTORY, HORIZON = 0.02, 5, 20, 50   # 起點每 0.1 s；歷史 0.4 s；推演 1.0 s
GAP_RANGE = (-0.6, 2.0)
VERIFY_EVERY = 25                                # 每 25 個起點用目前設定跑一次影子守方做核對
# 訓練資料三份 metadata.json 的守方設定（三份相同），與目前不同的項目
TRAIN_WIDTH = 2.0
TRAIN_DEFENSE = dict(
    safety_margin=0.1, lateral_target_count=None, candidate_offsets=(-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6),
    responsibility=ResponsibilityConfig(collision_radius=0.6, slope=40.0, offset=4.5, leader_soft=False,
                                        overlap_rule=True, shape="circle"))


class RecordedAttacker:
    """照紀錄輸出決策；橫移規劃與 RelativeOvertakingStrategy._plan_candidate 相同。"""

    def __init__(self, decisions, transition):
        self.queue, self.transition = list(decisions), transition
        self.decision = StrategyDecision("cruise")

    def update(self, vehicle, others, track, time_seconds):
        if self.queue and abs(self.queue[0]["t"] - time_seconds) < 1e-6:
            d = self.queue.pop(0)
            self.decision = StrategyDecision(
                mode=d["mode"], target_d=d["target_d"], speed_limit=d["speed_limit"],
                maneuver=start_or_continue_maneuver(self.decision.maneuver, vehicle.track_position, d["target_d"],
                                                    self.transition, track))
        return self.decision


def wide_track():
    with patch.object(main, "TRACK_WIDTH", TRAIN_WIDTH):
        return main.create_demo_track()


def shadow(algorithm, vehicle, state, maneuver, step, rear_obs, track, path_config, config) -> np.ndarray:
    """前車從 step 的狀態起跑 HORIZON 步，後車用紀錄；回傳每步的 (s, d, 航向誤差, 車速)。"""
    algorithm = copy.copy(algorithm)   # 屬性都是不可變物件，更新時整個換掉
    algorithm.config = config
    rows = []
    for index in range(step, step + HORIZON + 1):
        front = create_vehicle_observation(base.DEFENDER, state, vehicle.geometry, track, maneuver=maneuver)
        rows.append((front.track_position.s, front.track_position.d, heading_error(front, track), state.velocity))
        if index == step + HORIZON:
            break
        maneuver = algorithm.update(front, (rear_obs[index],), track, index * main.MODEL_CONFIG.time_step).maneuver
        path = track if maneuver is None else generate_offset_track(track, front.track_position, maneuver, path_config)
        command, _ = vehicle.controller.compute_command(state, path, vehicle.model.config.wheelbase, speed_limit=None)
        state = vehicle.model.step(state, command)
    return np.array(rows)


def run(episode: str, with_shadow: bool = True) -> dict:
    stored = json.loads((SOURCE / "runs" / STRATEGY / f"{episode}.json").read_text(encoding="utf-8"))
    started = time.perf_counter()
    observed, algorithms, modes, vehicles_seen, box, body = [], [], [], {}, [], []
    original, detect = main.StrategyManager, main.find_vehicle_collisions

    class Replaying(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.strategies[base.ATTACKER] = RecordedAttacker(
                stored["decisions"], stored["settings"]["attacker"]["transition_length"])

        def update(self, observations, track, time_seconds):
            observed.append((observations[base.ATTACKER], observations[base.DEFENDER]))
            algorithms.append(copy.copy(self.strategies[base.DEFENDER].algorithm))   # 更新前的守方狀態
            result = super().update(observations, track, time_seconds)
            modes.append(str(result[base.DEFENDER].mode))
            return result

    def counting(vehicles):
        by_id = {v.vehicle_id: v for v in vehicles}
        vehicles_seen.update(by_id)
        pairs = detect(vehicles)
        box.append(bool(pairs))
        body.append(dp.body_contact(by_id[base.ATTACKER], by_id[base.DEFENDER]))
        return pairs

    patches = {**gen._config_patches(STRATEGY)}
    with patch.multiple(main, **patches):
        patches.update(dp.period_patches(gen.PERIOD))
        with patch.multiple(main, **dp.period_patches(gen.PERIOD)):
            patches.update(ev.weight_patches("paper", stored, 0.0))
    patches.update(StrategyManager=Replaying, find_vehicle_collisions=counting, _load_paper_model=lambda *a: None)
    with patch.multiple(main, **patches), patch("main.SimulationVisualizer") as visualizer, \
            redirect_stdout(io.StringIO()):
        main.run_simulation()
    track = visualizer.call_args.args[0]
    trajectories = visualizer.return_value.update_vehicles.call_args.kwargs["trajectories"]
    rear_t, front_t = trajectories[base.ATTACKER], trajectories[base.DEFENDER]
    gaps = np.array(base.relative_gaps(rear_t, front_t, track, stored["initial_gap"]))
    # observed 沒有最後一個狀態，補上
    observed.append(tuple(create_vehicle_observation(name, states[-1], main.VEHICLE_GEOMETRY, track)
                          for name, states in ((base.ATTACKER, rear_t), (base.DEFENDER, front_t))))

    def table(index):
        return np.array([(o[index].track_position.s, o[index].track_position.d, heading_error(o[index], track),
                          o[index].state.velocity) for o in observed])

    rear, front = table(0), table(1)
    check = {
        "gap_identical": [round(float(g), 5) for g in gaps] == stored["relative_gap"],
        "front_d_identical": [round(float(d), 5) for d in front[:, 1]] == stored["front_d"],
        "box_steps_identical": int(sum(box)) == stored["collision_steps"],
        "body_steps_identical": int(sum(body)) == stored["body_contact_steps"]}
    out = {"rear": rear, "front": front, "gap": gaps,
           # 第 j 個旗標對應狀態 j（t=j·dt）；t=0 未接觸
           "box": np.array([False, *box]), "body": np.array([False, *body]),
           "decision_t": np.array([d["t"] for d in stored["decisions"]]),
           "decision_nf": np.array([d["mode"] == "no_feasible_path" for d in stored["decisions"]]),
           "decision_target": np.array([d["target_d"] for d in stored["decisions"]]),
           "front_no_feasible": np.array([m == "no_feasible_path" for m in modes])}
    if with_shadow:
        out.update(_shadows(out, observed, algorithms, vehicles_seen[base.DEFENDER], track, check))
    check["wall_seconds"] = round(time.perf_counter() - started, 1)
    out["check"] = check
    return out


def _shadows(out, observed, algorithms, vehicle, track, check) -> dict:
    wide = wide_track()
    assert np.array_equal(np.asarray(wide.centerline), np.asarray(track.centerline))
    current = main.DEFENSE_CONFIG
    training = replace(current, **TRAIN_DEFENSE)
    from strategy.common import lateral_targets
    targets = [lateral_targets(c.candidate_offsets, t, main.VEHICLE_GEOMETRY, c.safety_margin, c.lateral_target_count)
               for c, t in ((current, track), (training, wide))]
    check["same_defender_targets"] = targets[0] == targets[1]
    path_config = replace(main.OFFSET_PATH_CONFIG, path_length=max(main.OFFSET_PATH_CONFIG.path_length, 3.0))
    last = len(observed) - 1 - HORIZON
    grid = set(range(HISTORY, last + 1, STRIDE))
    nf = np.flatnonzero(out["decision_nf"])
    if nf.size:   # 首次 no_feasible 前 1 s 的每次決策（含當次）
        end = round(float(out["decision_t"][nf[0]]) / DT)
        grid |= {round(float(t) / DT) for t in out["decision_t"] if end - HORIZON <= round(float(t) / DT) <= end}
    steps = [j for j in sorted(grid) if HISTORY <= j <= last and GAP_RANGE[0] <= out["gap"][j] <= GAP_RANGE[1]]
    rear_obs = [replace(o[0], maneuver=None) for o in observed]

    def go(j, config, road):
        front = observed[j][1]
        return shadow(algorithms[j], vehicle, front.state, front.maneuver, j, rear_obs, road, path_config, config)

    # 車距 ≥ 0.6 m（碰撞框長）時守方不負責避碰，兩種設定的行為相同；只需從第一個 < 0.6 m 的步開始模擬。
    # 同一個開始步的結果可共用。捷徑以每 VERIFY_EVERY 個起點從頭模擬一次核對。
    close = out["gap"] < main.COLLISION_CONFIG.length + 1e-6
    from_step, rows, worst, shortcut_worst, verified = {}, [], 0.0, 0.0, 0
    for number, j in enumerate(steps):
        actual = out["front"][j:j + HORIZON + 1]
        hits = np.flatnonzero(close[j:j + HORIZON + 1])
        row = actual.copy()
        if hits.size:
            k = j + int(hits[0])
            if k not in from_step and k + HORIZON < len(observed):
                from_step[k] = go(k, training, wide)
            row = (np.vstack((actual[:k - j], from_step[k]))[:HORIZON + 1] if k in from_step
                   else go(j, training, wide))
        if number % VERIFY_EVERY == 0:
            worst = max(worst, float(np.abs(go(j, current, track) - actual).max()))
            shortcut_worst = max(shortcut_worst, float(np.abs(go(j, training, wide) - row).max()))
            verified += 1
        rows.append(row[::STRIDE])
    check.update(moments=len(steps), shadow_verified=verified, shadow_current_max_abs_diff=worst,
                 shadow_shortcut_max_abs_diff=shortcut_worst)
    return {"moment_step": np.array(steps, dtype=int), "train_front": np.array(rows).reshape(-1, HORIZON // STRIDE + 1, 4)}


def task(episode: str) -> tuple[str, dict]:
    path = STATES / f"{episode}.npz"
    result = run(episode)
    check = result.pop("check")
    STATES.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **result)
    temporary.replace(path)
    return episode, check


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    episodes = [f"gv-{n:03d}" for n in range(args.limit)]
    started, checks = time.perf_counter(), {}
    with ProcessPoolExecutor(min(args.workers, len(episodes))) as pool:
        for episode, check in pool.map(task, episodes):
            checks[episode] = check
    keys = [k for k in next(iter(checks.values())) if k.endswith("identical") or k.startswith("same_")]
    report = {"strategy": STRATEGY, "episodes": len(checks),
              **{k: sum(bool(c[k]) for c in checks.values()) for k in keys},
              "moments": sum(c["moments"] for c in checks.values()),
              "shadow_verified": sum(c["shadow_verified"] for c in checks.values()),
              "shadow_current_max_abs_diff": max(c["shadow_current_max_abs_diff"] for c in checks.values()),
              "shadow_shortcut_max_abs_diff": max(c["shadow_shortcut_max_abs_diff"] for c in checks.values()),
              "wall_seconds": round(time.perf_counter() - started, 1),
              "slowest_episode_seconds": max(c["wall_seconds"] for c in checks.values())}
    if args.limit == 100:
        (HERE / "replay_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
