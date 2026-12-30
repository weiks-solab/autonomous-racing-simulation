"""兩階段逐條候選推演：每條候選在 T_hard（0.3 s）後分成「維持速度要求」與「降一級速度」兩個分支。

只在 rollout="per_candidate" 且設定 hard_horizon 時使用；以子類別實作，不改 strategy/。

每次 GP 決策：
1. 分支 A：與正式版相同的批次（上一步計畫＋全部候選，1 s），另記下 T_hard 節點的前車 s、d、航向誤差與車速。
   0～T_hard 違反避撞責任者由正式的分段避撞剔除，不產生分支 B。
2. 分支 B：橫向目標與橫移規劃不變，速度要求改為下一個較低等級。自車從 A 在 T_hard 的狀態續算到 1 s；
   前車從 T_hard 節點續推，歷史 d 沿用 A 的前 0.3 s 與實際紀錄。所有存活候選一次批次查 GP。
3. 兩個分支都用正式的 _evaluate_candidate 算完整 1 s 成本，候選取較低者（同分取 A），再依原規則選候選。
   實際送出的是初始候選的目標與速度要求；分支 B 的減速只存在於預測中，下一次決策重新規劃。

速度等級：巡航(0) → 前車速度(1) → 前車速度−1(2) → 前車速度−4(3)。分支 B 用 T_hard 時的 GP 預測前車速度重算，
由原等級往下找第一個嚴格低於原速度要求者；是否有速度候選沿用正式的 _speed_limits（預測已超過前車時沒有）。
"""

from dataclasses import replace
import math
import time

import numpy as np

from core.pure_pursuit import PurePursuitController
from core.track_geometry import signed_longitudinal_gap, track_length, world_to_track
from core.vehicle_model import KinematicBicycleModel
from strategy.bicycle_prediction import BicyclePrediction
from strategy.interaction_features import PAPER_FEATURES, heading_error, paper_feature_rows
from strategy.observations import create_vehicle_observation
from strategy.offset_path import continue_lateral_maneuver, generate_offset_track
from strategy.paper_rollout_overtaking import PaperRollout, PaperRolloutOvertakingStrategy
from strategy.rollout_overtaking import plan_d_at, plan_state_at

MODES = ("none", "same", "decel")   # 只有 A／B 與 A 同速度（核對用）／V1


def continue_bicycle(prediction, split, vehicle_track, maneuver, config, horizon, speed_limit):
    """從 prediction 的第 split 步續算到 horizon；迴圈與 predict_bicycle_trajectory 相同，只換速度要求。"""
    track, dt = vehicle_track, config.model.time_step
    controller, model = PurePursuitController(config.controller), KinematicBicycleModel(config.model)
    length, step_count = track_length(track), math.ceil(horizon / dt)
    states, progress = list(prediction.states[:split + 1]), list(prediction.progress[:split + 1])
    times, offsets = list(prediction.times[:split + 1]), list(prediction.offsets[:split + 1])
    state = states[-1]
    position = world_to_track(state, track)
    for step in range(split, step_count):
        maneuver = continue_lateral_maneuver(maneuver, position.s, length)
        reference = generate_offset_track(track, position, maneuver, config.path)
        command, _ = controller.compute_command(state, reference, config.model.wheelbase, speed_limit=speed_limit)
        active = model
        if step == step_count - 1:
            active = KinematicBicycleModel(replace(config.model, time_step=horizon - step * dt))
        state = active.step(state, command)
        following = world_to_track(state, track)
        progress.append(progress[-1] + signed_longitudinal_gap(position, following, length))
        position = following
        offsets.append(position.d)
        states.append(state)
        times.append(min((step + 1) * dt, horizon))
    return BicyclePrediction(tuple(states), tuple(progress), tuple(times), tuple(offsets))


def speed_level(limit, front_speed, deltas) -> int:
    """速度要求的等級：巡航 0；前車速度減第 k 個差值為 k+1。"""
    if limit is None:
        return 0
    return next(k + 1 for k, delta in enumerate(deltas) if max(0.0, front_speed - delta) == limit)


def next_lower_speed(limit, level, front_speed_split, available, deltas, cruise):
    """(速度要求, 等級)：由下一級開始，第一個在 available 且嚴格低於原速度要求者；沒有則 (None, None)。"""
    current = cruise if limit is None else min(limit, cruise)
    for k in range(level, len(deltas)):
        speed = max(0.0, front_speed_split - deltas[k])
        if speed in available and speed < current:
            return speed, k + 1
    return None, None


class TwoStagePaper(PaperRolloutOvertakingStrategy):
    mode = "none"
    records: list = []   # 每場執行前換成新串列

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.paper_config.rollout != "per_candidate" or self.config.hard_horizon is None:
            raise ValueError("two-stage branching needs rollout='per_candidate' and hard_horizon")
        step, dt = self.model.horizon_seconds, self.prediction_config.model.time_step
        self.split_node = round(self.config.hard_horizon / step)
        self.split_step = round(self.config.hard_horizon / dt)
        if not (math.isclose(self.split_node * step, self.config.hard_horizon)
                and math.isclose(self.split_step * dt, self.config.hard_horizon)):
            raise ValueError("hard_horizon must fall on a GP node and a prediction step")
        self.deltas = (0.0, self.config.speed_candidate_delta, *self.config.extra_speed_candidate_deltas)
        self._timing: dict = {}

    # ---------- 決策流程 ----------
    def update(self, vehicle, others, track, time_seconds):
        before = len(self.records)
        started = time.perf_counter()
        decision = super().update(vehicle, others, track, time_seconds)
        if len(self.records) > before:
            self.records[-1]["ms_total"] = round(1000.0 * (time.perf_counter() - started), 1)
        return decision

    def _select_target(self, vehicle, others, track):
        self._evaluated, self._info, self._split, self._timing = None, {}, None, {}
        return super()._select_target(vehicle, others, track)

    def _rollout_per_candidate(self, vehicle, front, track, now, plan):
        started = time.perf_counter()
        self._front, self._now = front, now
        result = super()._rollout_per_candidate(vehicle, front, track, now, plan)
        self._timing["ms_rollout_a"] = round(1000.0 * (time.perf_counter() - started), 1)
        return result

    def _evaluate_candidate(self, vehicle, track, target_d, gap, obstacles, others=(), speed_limit=None):
        if not self._candidate_rollouts:   # GP 未啟用：與正式版相同，不展開分支
            return super()._evaluate_candidate(vehicle, track, target_d, gap, obstacles, others,
                                               speed_limit=speed_limit)
        if self._evaluated is None:
            self._evaluated = self._evaluate_branches(vehicle, track, gap, obstacles, others)
        return self._evaluated[(target_d, speed_limit)]

    def _evaluate_branches(self, vehicle, track, gap, obstacles, others) -> dict:
        def score(key):
            return PaperRolloutOvertakingStrategy._evaluate_candidate(
                self, vehicle, track, key[0], gap, obstacles, others, speed_limit=key[1])

        started = time.perf_counter()
        keys = list(self._candidate_rollouts)
        result = {key: score(key) for key in keys}
        self._timing["ms_score_a"] = round(1000.0 * (time.perf_counter() - started), 1)
        front_speed = max(0.0, self._front.state.velocity)
        for index, key in enumerate(keys):
            ego, rollout = self._candidate_plans[key][1], self._candidate_rollouts[key][1]
            self._info[key] = {
                "level": speed_level(key[1], front_speed, self.deltas), "A": result[key], "B": None, "branch": "A",
                "front_v_split": float(self._split["speed"][index + 1]),   # 第 0 列是上一步計畫
                "gap_split": gap + float(rollout.progress[0, self.split_node]) - ego.progress[self.split_step],
                "v_b": None, "level_b": None, "ego_a": ego, "ego_b": None}
        if self.mode == "none":
            return result

        # 分支 B：只對 0～T_hard 沒有被剔除的候選。
        started = time.perf_counter()
        chosen, plans = [], []
        for index, key in enumerate(keys):
            info = self._info[key]
            if not result[key].feasible:
                continue
            if self.mode == "same":
                info["v_b"], info["level_b"] = key[1], info["level"]
            else:
                split_front = replace(self._front, state=replace(self._front.state, velocity=info["front_v_split"]))
                info["v_b"], info["level_b"] = next_lower_speed(
                    key[1], info["level"], info["front_v_split"], self._speed_limits(split_front, info["gap_split"]),
                    self.deltas, self.prediction_config.controller.target_speed)
                if info["level_b"] is None:
                    continue
            maneuver, ego = self._candidate_plans[key]
            info["ego_b"] = continue_bicycle(ego, self.split_step, track, maneuver, self.prediction_config,
                                             self.config.prediction_horizon, info["v_b"])
            chosen.append((index, key))
            plans.append((info["ego_b"], 0.0))
        if chosen:
            rows = [index + 1 for index, _ in chosen]
            state = {name: value[rows].copy() for name, value in self._split.items()}
            rollouts, _ = self._advance(vehicle, self._front, track, self._now, plans, self.split_node, state)
            for (_, key), rollout in zip(chosen, rollouts):
                self._try_branch(key, rollout, track, score, result)
        self._timing["ms_branch_b"] = round(1000.0 * (time.perf_counter() - started), 1)
        self._timing["branches"] = len(chosen)
        return result

    def _try_branch(self, key, rollout, track, score, result) -> None:
        """換上分支 B 的自車軌跡與前車預測評分；較低就保留（畫面、紀錄與前車預測都用它），否則還原成 A。"""
        info = self._info[key]
        saved = self._candidate_plans[key], self._candidate_rollouts[key]
        self._candidate_plans[key] = (saved[0][0], info["ego_b"])
        self._candidate_rollouts[key] = (self._mean_prediction(self._front, track, rollout), rollout)
        info["B"], info["rollout_b"], info["rollout_a"] = score(key), rollout, saved[1][1]
        if not info["B"].feasible:
            raise RuntimeError(f"{key}: branch B shares 0~T_hard with A and must stay feasible")
        if info["B"].total_cost < info["A"].total_cost:
            info["branch"], result[key] = "B", info["B"]
        else:
            self._candidate_plans[key], self._candidate_rollouts[key] = saved

    # ---------- GP 批次推演 ----------
    def _mean_rollouts(self, vehicle, front, track, now, plans):
        """取代正式版的批次推演：計算相同，另把 T_hard 節點的狀態存進 self._split。"""
        count, n = round(self.config.prediction_horizon / self.model.horizon_seconds), len(plans)
        state = {"s": np.full(n, front.track_position.s), "d": np.full(n, front.track_position.d),
                 "psi": np.full(n, heading_error(front, track)), "speed": np.full(n, max(0.0, front.state.velocity)),
                 "travelled": np.zeros(n), "progress": np.zeros((n, count + 1)), "offsets": np.zeros((n, count + 1)),
                 "active": np.ones(n, dtype=bool), "exit_steps": np.full(n, -1), "exit_reasons": np.full(n, "", object)}
        state["offsets"][:, 0] = state["d"]
        return self._advance(vehicle, front, track, now, plans, 0, state)

    def _advance(self, vehicle, front, track, now, plans, start, state):
        """由節點 start 推到時域終點；每一步的特徵、範圍檢查與更新同正式版 _mean_rollouts。"""
        model = self.model
        step = model.horizon_seconds
        segment_steps = round(model.segment_seconds / step)
        count = round(self.config.prediction_horizon / step)
        recorded = self._recorded_history(vehicle, front, now)
        if recorded is None:
            return None, "no_history"
        length, n = track_length(track), len(plans)
        s, d, psi, speed, travelled, progress, offsets, active, exit_steps, exit_reasons = (
            state[name] for name in ("s", "d", "psi", "speed", "travelled", "progress", "offsets", "active",
                                     "exit_steps", "exit_reasons"))
        rows = np.empty((n, len(PAPER_FEATURES)))
        for k in range(start, count):
            if start == 0 and k == self.split_node:
                self._split = {name: value.copy() for name, value in (
                    ("s", s), ("d", d), ("psi", psi), ("speed", speed), ("travelled", travelled),
                    ("progress", progress), ("offsets", offsets), ("active", active),
                    ("exit_steps", exit_steps), ("exit_reasons", exit_reasons))}
            for i, (prediction, lag) in enumerate(plans):
                ego = vehicle if k == 0 else create_vehicle_observation(
                    vehicle.vehicle_id, plan_state_at(prediction, lag + k * step, track), vehicle.geometry, track)
                ego_past, front_past = [], np.empty((1, 2))
                for column, back in enumerate((2 * segment_steps, segment_steps)):
                    node = k - back
                    if node < 0:
                        ego_past.append(recorded[vehicle.vehicle_id, node])
                        front_past[0, column] = recorded[front.vehicle_id, node]
                    else:
                        ego_past.append(vehicle.track_position.d if node == 0
                                        else plan_d_at(prediction, lag + node * step))
                        front_past[0, column] = offsets[i, node]
                rows[i] = paper_feature_rows(ego, (ego_past[0], ego_past[1]), s[i:i + 1], d[i:i + 1],
                                             psi[i:i + 1], speed[i:i + 1], front_past, track,
                                             model.curvature_lookahead)[0]
            reasons = model.check_rows(rows)
            if k == 0 and reasons[0] is not None:
                return None, f"out_of_range:{reasons[0]}"
            for index in np.flatnonzero(active):
                if reasons[index] is not None:
                    active[index] = False
                    exit_steps[index], exit_reasons[index] = k, reasons[index]
            delta = np.zeros((n, 4))
            delta[:, 0] = speed * step
            if active.any():
                delta[active] = model.predict_mean(rows[active])
            travelled = travelled + delta[:, 0]
            s = (s + delta[:, 0]) % length
            d = d + delta[:, 1]
            psi = np.remainder(psi + delta[:, 2] + math.pi, 2.0 * math.pi) - math.pi
            speed = np.maximum(speed + delta[:, 3], 0.0)
            progress[:, k + 1], offsets[:, k + 1] = travelled, d
        nodes = tuple(float(k * step) for k in range(count + 1))
        return [PaperRollout(nodes, progress[i:i + 1], offsets[i:i + 1], (int(exit_steps[i]),),
                             (str(exit_reasons[i]),)) for i in range(n)], ""

    # ---------- 紀錄 ----------
    def _snapshot(self, vehicle, time_seconds, best):
        if best is not None and self.target_state is not None:
            self.records.append(self._record(vehicle, time_seconds, best))
        return super()._snapshot(vehicle, time_seconds, best)

    def _record(self, vehicle, time_seconds, best) -> dict:
        key = (best.maneuver.target_d, best.speed_limit)
        record = {"t": round(time_seconds, 3), "gap": round(self.target_state.gap, 5), "v": round(vehicle.state.velocity, 5),
                  "gp": bool(self._info), "chosen": list(key), "feasible": best.feasible, **self._timing}
        if not self._info:
            return record
        # self.decision 仍是上一次決策；只看 A 時依正式的選擇規則重選。
        stay = [info for info in self._info.values() if info["A"].feasible]
        only_a = None if not stay else min((info["A"] for info in stay), key=lambda c: (
            c.total_cost, c.maneuver.target_d != self.decision.target_d, c.speed_limit != self.decision.speed_limit))
        info = self._info[key]

        def speeds(ego):
            return None if ego is None else [round(ego.states[round(t / 0.02)].velocity, 5) for t in (0.3, 0.6, 1.0)]

        def cost(candidate):
            return None if candidate is None or not candidate.feasible else round(candidate.total_cost, 6)

        def soft(candidate):
            return None if candidate is None or not candidate.feasible else round(candidate.soft_violation_cost, 6)

        record.update({
            "previous": [self.decision.target_d, self.decision.speed_limit],
            "front_v": round(self._front.state.velocity, 5), "level": info["level"], "branch": info["branch"],
            "v_b": info["v_b"], "level_b": info["level_b"], "front_v_split": round(info["front_v_split"], 5),
            "only_a": None if only_a is None else [only_a.maneuver.target_d, only_a.speed_limit],
            "only_a_level": None if only_a is None else self._info[(only_a.maneuver.target_d, only_a.speed_limit)]["level"],
            "speeds_a": speeds(info["ego_a"]), "speeds_b": speeds(info["ego_b"]),
            # 每條候選：目標 d、速度要求、等級、J_A、J_B、軟懲罰 A、軟懲罰 B、分支 B 的速度與等級
            "cands": [[k[0], k[1], i["level"], cost(i["A"]), cost(i["B"]), soft(i["A"]), soft(i["B"]), i["v_b"], i["level_b"]]
                      for k, i in self._info.items()]})
        return record
