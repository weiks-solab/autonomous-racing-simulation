"""V1 的減速分支，但分支時間 T_branch 與硬剔除時域 T_hard 分開設定（T_branch ≤ T_hard）。

沿用 2026-12-30_two_stage_decel_branch/two_stage.py 的續算、速度等級與批次推演，只改「誰可以產生 B」與「如何取捨」：
1. A 在 0～T_branch 違反避撞責任：直接剔除，不產生 B（兩分支在這段相同，B 救不了）。
2. 其餘候選從 T_branch 的雙車狀態產生 B。A、B 各自用正式的 _evaluate_candidate 檢查到 T_hard（之後為軟懲罰）。
3. A、B 都可行取成本較低者（同分取 A）；只有一個可行就取它，因此 B 可以挽救在 T_branch～T_hard 違反的 A；
   都不可行則保留 A，全部候選都不可行時的 fallback 與原版相同。
T_branch = T_hard 時與 V1 相同。
"""

from dataclasses import replace
import math
import time

EPS = 1e-9


def make_class(ts, base):
    """ts：two_stage 模組；base：正式的 PaperRolloutOvertakingStrategy。"""

    class BranchTiming(ts.TwoStagePaper):
        t_branch = 0.3
        records: list = []

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            step, dt = self.model.horizon_seconds, self.prediction_config.model.time_step
            self.split_node, self.split_step = round(self.t_branch / step), round(self.t_branch / dt)
            if not (0 < self.t_branch <= self.config.hard_horizon + EPS
                    and math.isclose(self.split_node * step, self.t_branch)
                    and math.isclose(self.split_step * dt, self.t_branch)):
                raise ValueError("t_branch must be a GP node and prediction step within hard_horizon")

        def _evaluate_branches(self, vehicle, track, gap, obstacles, others) -> dict:
            def score(key):
                return base._evaluate_candidate(self, vehicle, track, key[0], gap, obstacles, others, speed_limit=key[1])

            started = time.perf_counter()
            keys = list(self._candidate_rollouts)
            result = {key: score(key) for key in keys}
            self._timing["ms_score_a"] = round(1000.0 * (time.perf_counter() - started), 1)
            front_speed = max(0.0, self._front.state.velocity)
            for index, key in enumerate(keys):
                ego, rollout = self._candidate_plans[key][1], self._candidate_rollouts[key][1]
                self._info[key] = {
                    "level": ts.speed_level(key[1], front_speed, self.deltas), "A": result[key], "B": None, "branch": "A",
                    "front_v_split": float(self._split["speed"][index + 1]),
                    "gap_split": gap + float(rollout.progress[0, self.split_node]) - ego.progress[self.split_step],
                    "v_b": None, "level_b": None, "ego_a": ego, "ego_b": None}
            started = time.perf_counter()
            chosen, plans = [], []
            for index, key in enumerate(keys):
                info, violation = self._info[key], result[key].collision
                if violation is not None and violation.time_seconds <= self.t_branch + EPS:
                    continue
                if self.mode == "same":
                    info["v_b"], info["level_b"] = key[1], info["level"]
                else:
                    split_front = replace(self._front, state=replace(self._front.state, velocity=info["front_v_split"]))
                    info["v_b"], info["level_b"] = ts.next_lower_speed(
                        key[1], info["level"], info["front_v_split"],
                        self._speed_limits(split_front, info["gap_split"]), self.deltas,
                        self.prediction_config.controller.target_speed)
                    if info["level_b"] is None:
                        continue
                maneuver, ego = self._candidate_plans[key]
                info["ego_b"] = ts.continue_bicycle(ego, self.split_step, track, maneuver, self.prediction_config,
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
            info = self._info[key]
            saved = self._candidate_plans[key], self._candidate_rollouts[key]
            self._candidate_plans[key] = (saved[0][0], info["ego_b"])
            self._candidate_rollouts[key] = (self._mean_prediction(self._front, track, rollout), rollout)
            a, b = info["A"], score(key)
            info["B"], info["rollout_b"], info["rollout_a"] = b, rollout, saved[1][1]
            info["front_b"] = self._candidate_rollouts[key][0]
            if b.collision is not None and b.collision.time_seconds <= self.t_branch + EPS:
                raise RuntimeError(f"{key}: B violates before T_branch although A does not")
            if b.feasible and (not a.feasible or b.total_cost < a.total_cost):
                info["branch"], result[key] = "B", b
            else:
                self._candidate_plans[key], self._candidate_rollouts[key] = saved

        def _record(self, vehicle, time_seconds, best) -> dict:
            record = super()._record(vehicle, time_seconds, best)
            if self._info:
                def violation(candidate):
                    return None if candidate is None or candidate.collision is None else round(
                        candidate.collision.time_seconds, 4)
                # 與 cands 同順序：A、B 第一次硬違反的時間（可行或沒有 B 為 None）、B 是否存在
                record["violations"] = [[violation(i["A"]), violation(i["B"]), i["B"] is not None]
                                        for i in self._info.values()]
                info = self._info[(best.maneuver.target_d, best.speed_limit)]
                record["rescued"] = bool(best.feasible and not info["A"].feasible)
            return record

    return BranchTiming
