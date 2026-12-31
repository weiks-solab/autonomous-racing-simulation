"""避撞責任約束：ℓ 的形狀、逐對檢查，以及進攻與防守策略的接入。"""

from dataclasses import replace
import math
import unittest
from unittest.mock import patch

import numpy as np

from core.track import Track
from core.vehicle_geometry import VehicleGeometry
from core.vehicle_state import VehicleState
from strategy.bicycle_prediction import rollout_times
from strategy.collision_check import PredictedCollision
from strategy.defending import CostBasedDefenseStrategy, DefenseConfig
from strategy.defense_conditions import predict_rear
from strategy.relative_overtaking import RelativeOvertakingConfig, RelativeOvertakingStrategy
from core.vehicle_geometry import CollisionConfig
from strategy.responsibility import (
    PairPrediction, PositionUncertainty, ResponsibilityConfig, ResponsibilityResult, body_centers,
    center_gap_now, collision_length, ellipse_clearance, evaluate_responsibility,
    first_responsibility_violation, intrusion, leader_penalty, responsibility_bound, responsibility_constraint,
    soft_time_weights,
)
from tests.test_bicycle_prediction import observation as bicycle_observation, prediction_config
from tests.test_defending_strategy import observation as defense_observation

CONFIG = ResponsibilityConfig()  # r_col=0.6、a=5、b=4.5
SOFT = ResponsibilityConfig(leader_soft=True)  # 當下在前只計懲罰
OVERLAP = ResponsibilityConfig(overlap_rule=True)  # 重疊中兩車負責，脫離後只剩後車
FOLLOWER_LIMIT = 1.0 / (1.0 + math.exp(4.5))  # 後車 ℓ 的上限 ≈ 0.011 m²
GEOMETRY = VehicleGeometry(0.55, 0.3, 0.12)


def straight_states(x: float, y: float, count: int, step: float = 0.0) -> tuple[VehicleState, ...]:
    """沿 +x 的等速狀態；step 為每個時間點前進的距離。"""
    return tuple(VehicleState(x + index * step, y, 0.0, 0.0) for index in range(count))


class ResponsibilityBoundTests(unittest.TestCase):
    def test_zero_when_side_by_side_and_bounded_above_by_a_small_value(self) -> None:
        self.assertEqual(float(responsibility_bound(0.0, CONFIG)), 0.0)
        ahead = responsibility_bound(np.linspace(0.01, 10.0, 50), CONFIG)
        self.assertTrue(np.all(ahead >= 0.0))
        self.assertTrue(np.all(ahead <= FOLLOWER_LIMIT + 1e-12))  # tanh 計算的捨入誤差
        self.assertAlmostEqual(float(responsibility_bound(10.0, CONFIG)), FOLLOWER_LIMIT)

    def test_leader_is_relieved_and_matches_the_paper_figure(self) -> None:
        behind = responsibility_bound(np.linspace(-10.0, -0.01, 50), CONFIG)
        self.assertTrue(np.all(behind <= 0.0))
        self.assertAlmostEqual(float(responsibility_bound(-10.0, CONFIG)), FOLLOWER_LIMIT - 1.0)
        # 手算：Δs=−0.7 → 1/(1+e^4.5) − 1/(1+e^1)
        expected = FOLLOWER_LIMIT - 1.0 / (1.0 + math.e)
        self.assertAlmostEqual(float(responsibility_bound(-0.7, CONFIG)), expected)
        self.assertAlmostEqual(expected, -0.2580, places=4)

    def test_monotonic_and_one_vehicle_of_each_pair_carries_the_responsibility(self) -> None:
        values = np.linspace(-3.0, 3.0, 301)
        bounds = responsibility_bound(values, CONFIG)
        self.assertTrue(np.all(np.diff(bounds) > 0.0))
        mirrored = responsibility_bound(-values, CONFIG)
        self.assertTrue(np.all(bounds * mirrored <= 0.0))

    def test_extreme_values_do_not_overflow_and_invalid_inputs_are_rejected(self) -> None:
        extreme = responsibility_bound((-1e6, 1e6), CONFIG)
        self.assertTrue(np.all(np.isfinite(extreme)))
        with self.assertRaisesRegex(ValueError, "finite"):
            responsibility_bound((0.0, math.nan), CONFIG)
        for kwargs in ({"collision_radius": 0.0}, {"collision_radius": math.inf},
                       {"slope": 0.0}, {"slope": -1.0}, {"offset": math.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ResponsibilityConfig(**kwargs)


class ResponsibilityViolationTests(unittest.TestCase):
    times = (0.0, 0.1, 0.2)

    def pair(self, vehicle_id: str, x: float, y: float, delta_s: float) -> PairPrediction:
        return PairPrediction(vehicle_id, GEOMETRY, straight_states(x, y, 3),
                              np.full(3, delta_s))

    def test_body_centers_use_the_collision_rectangle_center(self) -> None:
        centers = body_centers((VehicleState(1.0, 2.0, math.pi / 2.0, 0.0),), GEOMETRY)
        np.testing.assert_allclose(centers, ((1.0, 2.12),), atol=1e-12)

    def test_same_distance_rejects_the_follower_but_not_the_leader(self) -> None:
        own = straight_states(0.0, 0.0, 3)
        # 中心距離 0.55 m < r_col；後車須保持 r_col，前車領先 0.55 m 已放寬。
        follower = first_responsibility_violation(
            self.times, own, GEOMETRY, (self.pair("front", 0.55, 0.0, 0.55),), CONFIG)
        leader = first_responsibility_violation(
            self.times, own, GEOMETRY, (self.pair("rear", -0.55, 0.0, -0.55),), CONFIG)
        self.assertEqual(follower, PredictedCollision("front", 0.1, kind="responsibility"))
        self.assertIsNone(leader)

    def test_side_by_side_both_vehicles_are_responsible(self) -> None:
        own = straight_states(0.0, 0.0, 3)
        for delta_s in (-0.02, 0.0, 0.02):
            with self.subTest(delta_s=delta_s):
                result = first_responsibility_violation(
                    self.times, own, GEOMETRY, (self.pair("side", 0.0, 0.55, delta_s),), CONFIG)
                self.assertIsNotNone(result)

    def test_current_time_is_not_checked(self) -> None:
        own = straight_states(0.0, 0.0, 3)
        # 只有 t=0 太近，之後拉開。
        other = PairPrediction("side", GEOMETRY,
                               (VehicleState(0.0, 0.3, 0.0, 0.0),) + straight_states(0.0, 1.0, 2),
                               np.zeros(3))
        values = responsibility_constraint(own, GEOMETRY, other, CONFIG)
        self.assertLess(values[0], 0.0)
        self.assertIsNone(first_responsibility_violation(self.times, own, GEOMETRY, (other,), CONFIG))

    def test_pairs_are_checked_independently_and_the_earliest_violation_wins(self) -> None:
        own = straight_states(0.0, 0.0, 3)
        far_behind = self.pair("behind", -3.0, 0.0, -3.0)
        # 前車 t=0.1 仍遠、t=0.2 才進入 r_col。
        closing = PairPrediction("ahead", GEOMETRY, straight_states(1.5, 0.0, 3, -0.5),
                                 np.array((1.5, 1.0, 0.5)))
        side = self.pair("beside", 0.0, 0.5, 0.0)
        result = first_responsibility_violation(
            self.times, own, GEOMETRY, (far_behind, closing), CONFIG)
        self.assertEqual(result, PredictedCollision("ahead", 0.2, kind="responsibility"))
        both = first_responsibility_violation(
            self.times, own, GEOMETRY, (closing, side, far_behind), CONFIG)
        self.assertEqual(both.vehicle_id, "beside")
        self.assertEqual(both.time_seconds, 0.1)
        self.assertIn("responsibility violation with beside", both.reason)
        with self.assertRaisesRegex(ValueError, "same sample times"):
            responsibility_constraint(own[:2], GEOMETRY, side, CONFIG)


class LeaderSoftTests(unittest.TestCase):
    times = (0.0, 0.1, 0.2)

    def pair(self, vehicle_id: str, x: float, delta_s) -> PairPrediction:
        return PairPrediction(vehicle_id, GEOMETRY, straight_states(x, 0.0, 3),
                              np.broadcast_to(np.asarray(delta_s, dtype=float), (3,)).copy())

    def test_disabled_matches_the_hard_constraint(self) -> None:
        own = straight_states(0.0, 0.0, 3)
        others = (self.pair("rear", -0.4, -0.4), self.pair("front", 0.4, 0.4))
        self.assertEqual(
            evaluate_responsibility(self.times, own, GEOMETRY, others, CONFIG),
            ResponsibilityResult(first_responsibility_violation(
                self.times, own, GEOMETRY, others, CONFIG)),
        )
        # 原本的硬約束下，前車在 0.4 m 內也會被剔除。
        leader_only = evaluate_responsibility(self.times, own, GEOMETRY, others[:1], CONFIG)
        self.assertIsNotNone(leader_only.violation)

    def test_leader_is_penalized_instead_of_rejected(self) -> None:
        own = straight_states(0.0, 0.0, 3)
        result = evaluate_responsibility(
            self.times, own, GEOMETRY, (self.pair("rear", -0.4, -0.4),), SOFT)
        self.assertIsNone(result.violation)
        # 中心距離 0.4 m，不足 0.2 m；k=1、2 平均 0.2² = 0.04 m²。
        self.assertAlmostEqual(result.leader_penalty, 0.04)
        clear = evaluate_responsibility(
            self.times, own, GEOMETRY, (self.pair("rear", -1.0, -1.0),), SOFT)
        self.assertEqual(clear, ResponsibilityResult(None, 0.0))

    def test_follower_and_side_by_side_stay_hard(self) -> None:
        own = straight_states(0.0, 0.0, 3)
        for name, x, delta_s in (("front", 0.4, 0.4), ("side", 0.0, 0.0)):
            with self.subTest(name=name):
                result = evaluate_responsibility(
                    self.times, own, GEOMETRY, (self.pair(name, x, delta_s),), SOFT)
                self.assertEqual(result.violation.vehicle_id, name)
                self.assertEqual(result.leader_penalty, 0.0)

    def test_role_uses_the_current_gap_and_pairs_are_split(self) -> None:
        own = straight_states(0.0, 0.0, 3)
        # 預測中對方會超前，但決策當下自車在前，因此整段只計懲罰。
        passing = self.pair("passing", -0.4, (-0.4, 0.1, 0.5))
        result = evaluate_responsibility(self.times, own, GEOMETRY, (passing,), SOFT)
        self.assertIsNone(result.violation)
        self.assertGreater(result.leader_penalty, 0.0)
        mixed = evaluate_responsibility(
            self.times, own, GEOMETRY, (passing, self.pair("front", 0.4, 0.4)), SOFT)
        self.assertEqual(mixed.violation.vehicle_id, "front")
        self.assertAlmostEqual(mixed.leader_penalty, result.leader_penalty)
        self.assertEqual(leader_penalty(own[:1], GEOMETRY, PairPrediction(
            "x", GEOMETRY, own[:1], np.zeros(1)), SOFT), 0.0)

    def test_invalid_leader_soft_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "leader_soft"):
            ResponsibilityConfig(leader_soft="yes")


class OverlapRuleTests(unittest.TestCase):
    """GEOMETRY 沒有另設碰撞框，L̄ = 車長 0.55 m。"""

    times = (0.0, 0.1, 0.2)

    def test_overlapping_leader_is_responsible_without_bound_relief(self) -> None:
        own = straight_states(0.0, 0.0, 3)
        # 當下領先 0.3 m（重疊中），預測再拉開到 0.5 m，中心距離仍小於 r_col。
        other = PairPrediction("rear", GEOMETRY, straight_states(-0.3, 0.0, 3, -0.1),
                               np.array((-0.3, -0.4, -0.5)))
        result = evaluate_responsibility(self.times, own, GEOMETRY, (other,), OVERLAP)
        self.assertEqual(result.violation, PredictedCollision("rear", 0.1, kind="responsibility"))
        # 對照：a=40 的 ℓ 與 leader_soft 都會讓前車免責。
        steep = ResponsibilityConfig(slope=40.0)
        self.assertIsNone(evaluate_responsibility(self.times, own, GEOMETRY, (other,), steep).violation)
        self.assertIsNone(evaluate_responsibility(self.times, own, GEOMETRY, (other,), SOFT).violation)

    def test_clear_leader_is_free_even_if_predicted_to_be_caught(self) -> None:
        own = straight_states(0.0, 0.0, 3)
        # 當下領先 0.7 m（已脫離），預測中對方追到 0.36 m 內。
        catching = PairPrediction(
            "rear", GEOMETRY,
            (VehicleState(-0.7, 0.2, 0.0, 0.0), VehicleState(-0.3, 0.2, 0.0, 0.0),
             VehicleState(0.0, 0.2, 0.0, 0.0)),
            np.array((-0.7, -0.3, 0.0)))
        result = evaluate_responsibility(self.times, own, GEOMETRY, (catching,), OVERLAP)
        self.assertIsNone(result.violation)
        self.assertGreater(result.leader_penalty, 0.0)  # 策略權重為 0 時不影響成本

    def test_clear_follower_is_responsible(self) -> None:
        own = straight_states(0.0, 0.0, 3, 0.3)
        front = PairPrediction("front", GEOMETRY, straight_states(0.7, 0.0, 3),
                               np.array((0.7, 0.4, 0.1)))
        result = evaluate_responsibility(self.times, own, GEOMETRY, (front,), OVERLAP)
        self.assertEqual(result.violation, PredictedCollision("front", 0.1, kind="responsibility"))
        self.assertEqual(result.leader_penalty, 0.0)

    def test_overlap_length_uses_collision_boxes_and_body_centers(self) -> None:
        long_box = VehicleGeometry(0.55, 0.3, 0.12, collision=CollisionConfig(1.0, 0.4))
        self.assertEqual(collision_length(GEOMETRY), 0.55)
        self.assertEqual(collision_length(long_box), 1.0)
        own = straight_states(0.0, 0.0, 3)
        other_states = straight_states(-0.8, 0.0, 3)
        short = PairPrediction("rear", GEOMETRY, other_states, np.full(3, -0.8))
        long = PairPrediction("rear", long_box, other_states, np.full(3, -0.8))
        # r_col=1.0 時中心距離 0.8 m 不足；0.8 m 超過 0.55 m 框長而免責，換成 1.0 m 碰撞框時仍重疊而負責。
        wide = ResponsibilityConfig(collision_radius=1.0, overlap_rule=True)
        free = evaluate_responsibility(self.times, own, GEOMETRY, (short,), wide)
        self.assertIsNone(free.violation)
        self.assertGreater(free.leader_penalty, 0.0)
        self.assertIsNotNone(evaluate_responsibility(self.times, own, long_box, (long,), wide).violation)
        # 後軸差 −0.65 m，但對方中心比後軸多前移 0.15 m，中心差 −0.5 m 仍重疊。
        forward_center = VehicleGeometry(0.55, 0.3, 0.27)
        shifted = PairPrediction("rear", forward_center, straight_states(-0.65, 0.0, 3),
                                 np.full(3, -0.65))
        self.assertAlmostEqual(center_gap_now(GEOMETRY, shifted), -0.5)
        self.assertIsNotNone(
            evaluate_responsibility(self.times, own, GEOMETRY, (shifted,), OVERLAP).violation)

    def test_invalid_overlap_settings_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "overlap_rule must be a bool"):
            ResponsibilityConfig(overlap_rule="yes")
        with self.assertRaisesRegex(ValueError, "cannot both"):
            ResponsibilityConfig(leader_soft=True, overlap_rule=True)


class StagedResponsibilityTests(unittest.TestCase):
    """分段避撞：hard_horizon 內硬剔除，之後累計侵入平方（circle：r_col=0.6，GEOMETRY 無碰撞框）。"""

    times = (0.0, 0.1, 0.2, 0.3, 0.4)

    def closing(self) -> PairPrediction:
        # 前車中心距離依序 1.5、1.0、0.9、0.48、0.3 m（同一條線，自車在後、須負責）。
        xs = (1.5, 1.0, 0.9, 0.48, 0.3)
        return PairPrediction("front", GEOMETRY, tuple(VehicleState(x, 0.0, 0.0, 0.0) for x in xs),
                              np.array(xs))

    def test_late_violation_becomes_a_squared_intrusion_penalty(self) -> None:
        own = straight_states(0.0, 0.0, 5)
        hard = evaluate_responsibility(self.times, own, GEOMETRY, (self.closing(),), OVERLAP)
        self.assertEqual(hard, ResponsibilityResult(PredictedCollision("front", 0.3, kind="responsibility")))
        staged = evaluate_responsibility(self.times, own, GEOMETRY, (self.closing(),), OVERLAP, hard_horizon=0.2)
        self.assertIsNone(staged.violation)
        # 手算：ρ = 0.48/0.6 = 0.8、0.3/0.6 = 0.5 → e = 0.2、0.5；(0.04 + 0.25)/4 個未來點 = 0.0725。
        self.assertAlmostEqual(staged.soft_penalty, 0.0725)
        # 邊界包含在硬段內：0.3 s 的違反仍剔除。
        boundary = evaluate_responsibility(self.times, own, GEOMETRY, (self.closing(),), OVERLAP, hard_horizon=0.3)
        self.assertEqual(boundary.violation, PredictedCollision("front", 0.3, kind="responsibility"))
        # 時域內都硬剔除時與原本相同。
        self.assertEqual(
            evaluate_responsibility(self.times, own, GEOMETRY, (self.closing(),), OVERLAP, hard_horizon=0.4), hard)

    def test_intrusion_uses_the_ellipse_lateral_axis(self) -> None:
        ellipse = ResponsibilityConfig(overlap_rule=True, shape="ellipse", ellipse_longitudinal=0.65,
                                       ellipse_lateral=0.45)
        own = (VehicleState(0.0, 0.40, 0.0, 0.0),)
        other = PairPrediction("side", GEOMETRY, (VehicleState(0.0, 0.0, 0.0, 0.0),), np.zeros(1))
        values = responsibility_constraint(own, GEOMETRY, other, ellipse, use_bound=False)
        np.testing.assert_allclose(intrusion(values, ellipse), (1.0 - 0.40 / 0.45,))
        in_line = PairPrediction("front", GEOMETRY, (VehicleState(0.60, 0.40, 0.0, 0.0),), np.zeros(1))
        values = responsibility_constraint(own, GEOMETRY, in_line, ellipse, use_bound=False)
        np.testing.assert_allclose(intrusion(values, ellipse), (1.0 - 0.60 / 0.65,))
        clear = PairPrediction("far", GEOMETRY, (VehicleState(2.0, 0.40, 0.0, 0.0),), np.zeros(1))
        self.assertEqual(float(intrusion(responsibility_constraint(own, GEOMETRY, clear, ellipse,
                                                                   use_bound=False), ellipse)[0]), 0.0)

    def test_free_leader_keeps_only_the_leader_penalty(self) -> None:
        own = straight_states(0.0, 0.0, 5)
        catching = PairPrediction("rear", GEOMETRY, straight_states(-0.7, 0.2, 5, 0.15),
                                  np.array((-0.7, -0.55, -0.4, -0.25, -0.1)))
        staged = evaluate_responsibility(self.times, own, GEOMETRY, (catching,), OVERLAP, hard_horizon=0.1)
        plain = evaluate_responsibility(self.times, own, GEOMETRY, (catching,), OVERLAP)
        self.assertEqual(staged, ResponsibilityResult(None, plain.leader_penalty, 0.0))
        self.assertGreater(staged.leader_penalty, 0.0)

    def test_hard_horizon_requires_the_overlap_rule(self) -> None:
        own = straight_states(0.0, 0.0, 5)
        with self.assertRaisesRegex(ValueError, "overlap_rule"):
            evaluate_responsibility(self.times, own, GEOMETRY, (self.closing(),), CONFIG, hard_horizon=0.2)


class SoftTimeWeightTests(unittest.TestCase):
    """軟懲罰的時間加權：γ(t) = r^(−τ) / mean(r^(−τ))，平均為 1、首尾倍率為 r、遞減。"""

    # (預測時域, 時間步, 硬剔除時間)；含不能整除的時域（最後一步較短）。
    GRIDS = ((1.0, 0.02, 0.3), (1.5, 0.05, 0.3), (0.8, 0.02, 0.5), (0.9, 0.03, 0.2), (1.0, 0.03, 0.3), (2.0, 0.1, 0.75))
    RATIOS = (1.0, 2.0, 4.0, 8.0, 16.0)

    @staticmethod
    def constant_intrusion(times, ratio, hard_horizon, center_gap=0.48) -> ResponsibilityResult:
        """整段中心距離固定（ρ=0.8，e=0.2）；硬段另外拉開，避免被剔除。"""
        gaps = [2.0 if time <= hard_horizon + 1e-9 else center_gap for time in times]
        other = PairPrediction("front", GEOMETRY, tuple(VehicleState(x, 0.0, 0.0, 0.0) for x in gaps), np.array(gaps))
        return evaluate_responsibility(times, straight_states(0.0, 0.0, len(times)), GEOMETRY, (other,), OVERLAP,
                                       hard_horizon=hard_horizon, soft_time_ratio=ratio)

    def test_mean_is_one_and_the_ends_differ_by_the_ratio(self) -> None:
        for horizon, step, hard in self.GRIDS:
            soft = np.array([time for time in rollout_times(horizon, step) if time > hard + 1e-9])
            for ratio in self.RATIOS:
                with self.subTest(horizon=horizon, step=step, hard=hard, ratio=ratio):
                    weights = soft_time_weights(soft, ratio)
                    self.assertAlmostEqual(float(weights.mean()), 1.0, places=12)
                    self.assertAlmostEqual(float(weights[0] / weights[-1]), ratio, places=9)
                    if ratio == 1.0:
                        self.assertTrue(np.all(weights == 1.0))
                    else:
                        self.assertTrue(np.all(np.diff(weights) < 0.0))
                        # 指數形式：每過相同時間，權重乘上相同倍率。
                        np.testing.assert_allclose(np.diff(np.log(weights)) / np.diff(soft),
                                                   -math.log(ratio) / (soft[-1] - soft[0]))

    def test_uneven_last_step_uses_the_actual_times(self) -> None:
        # 手算：τ = 0、0.8、1，r = 4。
        weights = soft_time_weights((0.4, 0.8, 0.9), 4.0)
        raw = np.array((1.0, 4.0**-0.8, 0.25))
        np.testing.assert_allclose(weights, raw / raw.mean())

    def test_no_soft_points_or_a_single_one(self) -> None:
        self.assertEqual(soft_time_weights((), 8.0).shape, (0,))
        np.testing.assert_array_equal(soft_time_weights((0.7,), 8.0), (1.0,))
        times = (0.0, 0.1, 0.2, 0.3, 0.4)
        # 硬段涵蓋整個時域：沒有軟段，懲罰為 0。
        self.assertEqual(self.constant_intrusion(times, 8.0, 0.4), ResponsibilityResult(None))
        # 軟段只剩一點：各倍率都等於原本的 e²/N。
        for ratio in self.RATIOS:
            self.assertAlmostEqual(self.constant_intrusion(times, ratio, 0.3).soft_penalty, 0.2**2 / 4)

    def test_constant_intrusion_keeps_the_original_total(self) -> None:
        for horizon, step, hard in self.GRIDS:
            times = rollout_times(horizon, step)
            plain = self.constant_intrusion(times, 1.0, hard).soft_penalty
            self.assertGreater(plain, 0.0)
            for ratio in self.RATIOS:
                with self.subTest(horizon=horizon, step=step, hard=hard, ratio=ratio):
                    self.assertAlmostEqual(self.constant_intrusion(times, ratio, hard).soft_penalty, plain, places=12)

    def test_the_same_intrusion_costs_more_when_it_is_closer(self) -> None:
        times = rollout_times(1.0, 0.02)

        def penalty(center: float, ratio: float) -> float:
            """在 center 前後 0.05 s 內侵入（e=0.2），其餘時間淨空。"""
            gaps = [0.48 if abs(time - center) <= 0.05 + 1e-9 else 2.0 for time in times]
            other = PairPrediction("front", GEOMETRY, tuple(VehicleState(x, 0.0, 0.0, 0.0) for x in gaps), np.array(gaps))
            return evaluate_responsibility(times, straight_states(0.0, 0.0, len(times)), GEOMETRY, (other,), OVERLAP,
                                           hard_horizon=0.3, soft_time_ratio=ratio).soft_penalty

        centers = (0.9, 0.7, 0.5, 0.4)
        plain = [penalty(center, 1.0) for center in centers]
        np.testing.assert_allclose(plain, plain[0])
        for ratio in self.RATIOS[1:]:
            weighted = [penalty(center, ratio) for center in centers]
            self.assertTrue(all(b > a for a, b in zip(weighted, weighted[1:])))
            self.assertLess(weighted[0], plain[0])     # 遠期比原版輕
            self.assertGreater(weighted[-1], plain[-1])  # 近期比原版重

    def test_ratio_does_not_change_the_hard_part_and_defaults_to_the_original(self) -> None:
        times = (0.0, 0.1, 0.2, 0.3, 0.4)
        xs = (1.5, 1.0, 0.9, 0.48, 0.3)
        other = PairPrediction("front", GEOMETRY, tuple(VehicleState(x, 0.0, 0.0, 0.0) for x in xs), np.array(xs))
        own = straight_states(0.0, 0.0, 5)
        for hard in (None, 0.2, 0.3):
            default = evaluate_responsibility(times, own, GEOMETRY, (other,), OVERLAP, hard_horizon=hard)
            self.assertEqual(default, evaluate_responsibility(times, own, GEOMETRY, (other,), OVERLAP,
                                                              hard_horizon=hard, soft_time_ratio=1.0))
            weighted = evaluate_responsibility(times, own, GEOMETRY, (other,), OVERLAP, hard_horizon=hard,
                                               soft_time_ratio=4.0)
            self.assertEqual(weighted.violation, default.violation)
        # 手算：軟段兩點 t=0.3、0.4，γ = (1.6, 0.4)；(1.6·0.04 + 0.4·0.25)/4 = 0.041。
        staged = evaluate_responsibility(times, own, GEOMETRY, (other,), OVERLAP, hard_horizon=0.2, soft_time_ratio=4.0)
        self.assertAlmostEqual(staged.soft_penalty, 0.041)

    def test_unnormalized_weights_keep_the_far_end_at_one(self) -> None:
        for horizon, step, hard in self.GRIDS:
            soft = np.array([time for time in rollout_times(horizon, step) if time > hard + 1e-9])
            for ratio in self.RATIOS:
                with self.subTest(horizon=horizon, step=step, hard=hard, ratio=ratio):
                    weights = soft_time_weights(soft, ratio, normalized=False)
                    self.assertAlmostEqual(float(weights[0]), ratio, places=12)
                    self.assertEqual(float(weights[-1]), 1.0)
                    if ratio == 1.0:
                        self.assertTrue(np.all(weights == 1.0))
                        continue
                    self.assertTrue(np.all(np.diff(weights) < 0.0))
                    # 與正規化形式只差一個常數倍：自己的平均。
                    np.testing.assert_allclose(weights, soft_time_weights(soft, ratio) * weights.mean())
        # 手算：τ = 0、0.8、1，r = 4；單一時間點與沒有軟段同正規化形式。
        np.testing.assert_allclose(soft_time_weights((0.4, 0.8, 0.9), 4.0, False), (4.0, 4.0**0.2, 1.0))
        self.assertEqual(soft_time_weights((), 8.0, False).shape, (0,))
        np.testing.assert_array_equal(soft_time_weights((0.7,), 8.0, False), (1.0,))

    def test_unnormalized_penalty_never_drops_below_the_original(self) -> None:
        # 硬段拉開；軟段只在一點侵入，最遠點與原版相同，越近越重。
        times = rollout_times(1.0, 0.1)

        def result(hit: int, ratio: float, normalized: bool = False) -> ResponsibilityResult:
            gaps = np.full(len(times), 2.0)
            gaps[hit] = 0.48                       # ρ=0.8，e=0.2
            other = PairPrediction("front", GEOMETRY, tuple(VehicleState(x, 0.0, 0.0, 0.0) for x in gaps), gaps)
            return evaluate_responsibility(times, straight_states(0.0, 0.0, len(times)), GEOMETRY, (other,), OVERLAP,
                                           hard_horizon=0.3, soft_time_ratio=ratio, soft_time_normalized=normalized)

        plain = 0.2**2 / (len(times) - 1)
        for ratio in self.RATIOS:
            with self.subTest(ratio=ratio):
                penalties = [result(hit, ratio).soft_penalty for hit in range(4, len(times))]
                self.assertAlmostEqual(penalties[-1], plain)
                self.assertAlmostEqual(penalties[0], ratio * plain)
                self.assertTrue(all(value >= plain - 1e-15 for value in penalties))
                # 硬段不受影響。
                self.assertEqual(result(2, ratio), result(2, 1.0, True))
                self.assertIsNotNone(result(2, ratio).violation)
        # r=1 兩種形式都與沒有時間加權完全相同。
        for hit in range(4, len(times)):
            self.assertEqual(result(hit, 1.0, False), result(hit, 1.0, True))

    def test_constant_intrusion_equals_the_mean_scaled_fixed_weight(self) -> None:
        # 整段同樣侵入時，非正規化的總懲罰＝固定權重 × 平均 γ（實驗的等平均對照組）。
        for horizon, step, hard in self.GRIDS:
            times = rollout_times(horizon, step)
            soft = np.array([time for time in times if time > hard + 1e-9])
            other = PairPrediction("front", GEOMETRY, tuple(
                VehicleState(2.0 if time <= hard + 1e-9 else 0.48, 0.0, 0.0, 0.0) for time in times), np.ones(len(times)))
            values = [evaluate_responsibility(times, straight_states(0.0, 0.0, len(times)), GEOMETRY, (other,), OVERLAP,
                                              hard_horizon=hard, soft_time_ratio=ratio, soft_time_normalized=False).soft_penalty
                      for ratio in (1.0, 8.0)]
            with self.subTest(horizon=horizon, step=step, hard=hard):
                self.assertAlmostEqual(values[1], values[0] * float(soft_time_weights(soft, 8.0, False).mean()))

    def test_invalid_inputs_are_rejected(self) -> None:
        for value in (1, None, "yes"):
            with self.subTest(normalized=value), self.assertRaises(ValueError):
                RelativeOvertakingConfig(soft_time_normalized=value)
        for ratio in (0.0, 0.5, -2.0, math.nan, math.inf):
            with self.subTest(ratio=ratio):
                with self.assertRaises(ValueError):
                    soft_time_weights((0.4, 0.5), ratio)
                with self.assertRaises(ValueError):
                    soft_time_weights((0.4, 0.5), ratio, normalized=False)
                with self.assertRaises(ValueError):
                    RelativeOvertakingConfig(soft_time_ratio=ratio)
        for times in ((0.5, 0.4), (0.4, 0.4), ((0.4, 0.5),)):
            with self.subTest(times=times), self.assertRaises(ValueError):
                soft_time_weights(times, 2.0)


class RelativeOvertakingResponsibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.track = Track(np.array(((0, 0), (100, 0), (100, 100), (0, 100))), width=2.0)
        self.base = RelativeOvertakingConfig(prediction_horizon=1.0)
        self.config = replace(self.base, responsibility=CONFIG)

    def strategy(self, config: RelativeOvertakingConfig) -> RelativeOvertakingStrategy:
        return RelativeOvertakingStrategy(
            config, prediction_config(),
            {name: prediction_config(5.0) for name in ("front", "behind")},
        )

    def test_disabled_keeps_the_rectangle_filter(self) -> None:
        ego = bicycle_observation(self.track, "ego", 20.0, 0.0, 6.0)
        front = bicycle_observation(self.track, "front", 22.0, -0.6, 3.0)
        with patch("strategy.relative_overtaking.evaluate_responsibility") as check:
            self.strategy(self.base).update(ego, (front,), self.track, 0.0)
        check.assert_not_called()
        with patch("strategy.relative_overtaking.first_predicted_collision") as overlap:
            self.strategy(self.config).update(ego, (front,), self.track, 0.0)
        overlap.assert_not_called()

    def test_attacker_behind_must_keep_clear_of_the_front_vehicle(self) -> None:
        ego = bicycle_observation(self.track, "ego", 20.0, 0.0, 6.0)
        front = bicycle_observation(self.track, "front", 21.0, -0.6, 3.0)
        strategy = self.strategy(self.config)
        decision = strategy.update(ego, (front,), self.track, 0.0)
        cut_in = next(item for item in strategy.last_candidates if item.maneuver.target_d == -0.6)
        self.assertFalse(cut_in.feasible)
        self.assertEqual(cut_in.collision.kind, "responsibility")
        self.assertEqual(cut_in.collision.vehicle_id, "front")
        self.assertEqual(decision.mode, "attack")
        self.assertTrue(any(item.feasible for item in strategy.last_candidates))

    def test_attacker_ahead_is_relieved_but_the_same_gap_behind_is_rejected(self) -> None:
        # 同車道、同速、後軸相距 0.55 m：矩形剛好接觸，中心距離小於 r_col。
        ego = bicycle_observation(self.track, "ego", 20.0, 0.0, 6.0)
        behind = bicycle_observation(self.track, "behind", 19.45, 0.0, 6.0)
        leader = self.strategy(self.config)
        leader.update(ego, (behind,), self.track, 0.0)
        center = next(item for item in leader.last_candidates if item.maneuver.target_d == 0.0)
        self.assertTrue(center.feasible)
        rectangle = self.strategy(self.base)
        rectangle.update(ego, (behind,), self.track, 0.0)
        self.assertTrue(all(not item.feasible for item in rectangle.last_candidates))

        follower_ego = bicycle_observation(self.track, "ego", 19.45, 0.0, 6.0)
        front = bicycle_observation(self.track, "front", 20.0, 0.0, 6.0)
        follower = self.strategy(self.config)
        follower.update(follower_ego, (front,), self.track, 0.0)
        center = next(item for item in follower.last_candidates if item.maneuver.target_d == 0.0)
        self.assertFalse(center.feasible)
        self.assertEqual(center.collision.kind, "responsibility")

    def test_invalid_responsibility_setting_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RelativeOvertakingConfig(responsibility=0.6)
        for weight in (-1.0, math.nan):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                RelativeOvertakingConfig(leader_penalty_weight=weight)

    def test_leading_attacker_pays_a_penalty_instead_of_rejection(self) -> None:
        ego = bicycle_observation(self.track, "ego", 20.0, 0.0, 6.0)
        behind = bicycle_observation(self.track, "behind", 19.5, 0.0, 6.0)
        hard = self.strategy(self.config)
        hard.update(ego, (behind,), self.track, 0.0)
        hard_center = next(item for item in hard.last_candidates if item.maneuver.target_d == 0.0)
        self.assertFalse(hard_center.feasible)  # a=5 時領先 0.5 m 仍要負責
        soft = self.strategy(replace(self.config, responsibility=SOFT, leader_penalty_weight=10.0))
        decision = soft.update(ego, (behind,), self.track, 0.0)
        center = next(item for item in soft.last_candidates if item.maneuver.target_d == 0.0)
        self.assertTrue(center.feasible)
        self.assertGreater(center.leader_cost, 0.0)
        self.assertAlmostEqual(
            center.total_cost,
            center.relative_cost + center.safety_cost + center.deviation_cost + center.leader_cost,
        )
        terms = dict(next(item for item in decision.candidate_snapshot.candidates
                          if item.maneuver.target_d == 0.0).cost_terms)
        self.assertAlmostEqual(terms["leader"], center.leader_cost)
        free = self.strategy(replace(self.config, responsibility=SOFT))
        free.update(ego, (behind,), self.track, 0.0)
        self.assertTrue(all(item.leader_cost == 0.0 for item in free.last_candidates))

    def test_overlap_rule_makes_an_overlapping_leader_avoid_the_car_behind(self) -> None:
        ego = bicycle_observation(self.track, "ego", 20.0, 0.0, 6.0)
        config = replace(self.config, responsibility=OVERLAP)
        for behind_s, expected in ((19.7, False), (19.2, True)):
            with self.subTest(behind_s=behind_s):
                behind = bicycle_observation(self.track, "behind", behind_s, -0.55, 6.0)
                strategy = self.strategy(config)
                strategy.update(ego, (behind,), self.track, 0.0)
                toward = next(item for item in strategy.last_candidates
                              if item.maneuver.target_d == -0.6)
                center = next(item for item in strategy.last_candidates
                              if item.maneuver.target_d == 0.0)
                # 領先 0.3 m 仍重疊，切向後車被剔除；領先 0.8 m 已脫離，不受限。
                self.assertEqual(toward.feasible, expected)
                self.assertTrue(center.feasible)
                if not expected:
                    self.assertEqual(toward.collision.kind, "responsibility")

    def test_staged_avoidance_keeps_a_late_violation_as_a_cost(self) -> None:
        # 前車慢 3 m/s、相距 2.5 m：中心線候選在 0.64 s 違反，全段硬剔除時不可行。
        ego = bicycle_observation(self.track, "ego", 20.0, 0.0, 6.0)
        front = bicycle_observation(self.track, "front", 22.5, 0.0, 3.0)
        config = replace(self.config, responsibility=OVERLAP)

        def center(strategy):
            decision = strategy.update(ego, (front,), self.track, 0.0)
            return decision, next(item for item in strategy.last_candidates if item.maneuver.target_d == 0.0)

        _, hard = center(self.strategy(config))
        self.assertFalse(hard.feasible)
        self.assertGreater(hard.collision.time_seconds, 0.6)
        # 只在 0～0.3 s 硬剔除：仍可行，成本多一項 w·P。
        staged_strategy = self.strategy(replace(config, hard_horizon=0.3, soft_violation_weight=10.0))
        decision, staged = center(staged_strategy)
        self.assertTrue(staged.feasible)
        self.assertGreater(staged.soft_violation_cost, 0.0)
        result = staged_strategy._responsibility_result(ego, staged.prediction, (front,), self.track)
        self.assertAlmostEqual(staged.soft_violation_cost, 10.0 * result.soft_penalty)
        self.assertAlmostEqual(staged.total_cost, staged.weighted_gap + staged.soft_violation_cost)
        terms = dict(next(item for item in decision.candidate_snapshot.candidates
                          if item.maneuver.target_d == 0.0 and item.speed_limit is None).cost_terms)
        self.assertAlmostEqual(terms["soft_violation"], staged.soft_violation_cost)
        self.assertTrue(any(text.startswith("soft=") for text in decision.details))
        # 硬段涵蓋違反時間時仍剔除；權重 0 時可行但不加成本。
        _, late = center(self.strategy(replace(config, hard_horizon=0.7, soft_violation_weight=10.0)))
        self.assertFalse(late.feasible)
        _, free = center(self.strategy(replace(config, hard_horizon=0.3)))
        self.assertTrue(free.feasible)
        self.assertEqual(free.soft_violation_cost, 0.0)

    def test_soft_time_ratio_follows_the_configured_horizon(self) -> None:
        ego = bicycle_observation(self.track, "ego", 20.0, 0.0, 6.0)
        front = bicycle_observation(self.track, "front", 22.5, 0.0, 3.0)
        config = replace(self.config, responsibility=OVERLAP, soft_violation_weight=10.0)
        self.assertEqual(config.soft_time_ratio, 1.0)
        for horizon, hard in ((0.8, 0.3), (1.0, 0.45), (0.95, 0.2)):
            with self.subTest(horizon=horizon, hard=hard):
                costs = {}
                for ratio in (None, 1.0, 8.0):
                    extra = {} if ratio is None else {"soft_time_ratio": ratio}
                    strategy = self.strategy(replace(config, prediction_horizon=horizon, hard_horizon=hard, **extra))
                    strategy.update(ego, (front,), self.track, 0.0)
                    center = next(item for item in strategy.last_candidates if item.maneuver.target_d == 0.0)
                    self.assertTrue(center.feasible)
                    costs[ratio] = center.soft_violation_cost
                self.assertEqual(costs[None], costs[1.0])
                plain = self.strategy(replace(config, prediction_horizon=horizon, hard_horizon=hard, soft_time_ratio=8.0,
                                              soft_time_normalized=False))
                plain.update(ego, (front,), self.track, 0.0)
                unnormalized = next(item for item in plain.last_candidates if item.maneuver.target_d == 0.0)
                grid = np.asarray(unnormalized.prediction.times)
                mean = soft_time_weights(grid[grid > hard + 1e-9], 8.0, normalized=False).mean()
                self.assertAlmostEqual(unnormalized.soft_violation_cost, costs[8.0] * float(mean))
                self.assertGreater(unnormalized.soft_violation_cost, costs[1.0])
                # 前車越來越近，侵入集中在時域後段：加權後比原版輕，但不為 0。
                self.assertGreater(costs[8.0], 0.0)
                self.assertLess(costs[8.0], costs[1.0])
                times = np.asarray(center.prediction.times)
                pair = PairPrediction(
                    "front", front.geometry, strategy.last_other_predictions["front"].states,
                    strategy._relative_progress(ego, front, center.prediction, 400.0))
                depth = intrusion(responsibility_constraint(
                    center.prediction.states, ego.geometry, pair, OVERLAP, use_bound=False), OVERLAP)
                soft = times > hard + 1e-9
                expected = 10.0 * np.sum(soft_time_weights(times[soft], 8.0) * depth[soft]**2) / (len(times) - 1)
                self.assertAlmostEqual(costs[8.0], float(expected))

    def test_staged_avoidance_settings_are_validated(self) -> None:
        for kwargs in ({"hard_horizon": 0.0}, {"hard_horizon": -0.3}, {"hard_horizon": math.nan},
                       {"soft_violation_weight": -1.0}, {"soft_violation_weight": math.inf}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RelativeOvertakingConfig(**kwargs)
        # 設定本身可以建立；建立策略時才要求 overlap_rule（責任約束關閉時其他場景仍可執行）。
        for responsibility in (None, CONFIG):
            config = RelativeOvertakingConfig(hard_horizon=0.3, responsibility=responsibility)
            with self.subTest(responsibility=responsibility), self.assertRaisesRegex(ValueError, "overlap_rule"):
                self.strategy(config)
        self.assertIsNotNone(self.strategy(replace(self.base, responsibility=OVERLAP, hard_horizon=0.3)))

    def test_following_attacker_is_still_rejected_with_leader_soft(self) -> None:
        ego = bicycle_observation(self.track, "ego", 19.45, 0.0, 6.0)
        front = bicycle_observation(self.track, "front", 20.0, 0.0, 6.0)
        strategy = self.strategy(replace(self.config, responsibility=SOFT, leader_penalty_weight=10.0))
        strategy.update(ego, (front,), self.track, 0.0)
        center = next(item for item in strategy.last_candidates if item.maneuver.target_d == 0.0)
        self.assertFalse(center.feasible)
        self.assertEqual(center.collision.kind, "responsibility")


class DefenseResponsibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.track = Track(np.array(((0, 0), (100, 0), (100, 100), (0, 100))), width=2.0)
        self.config = DefenseConfig(
            collision_check_enabled=False, q_block=1e6, collision_horizon=1.0,
            responsibility=CONFIG,
        )
        self.defender = defense_observation("front", 20.0, 0.0, 3.0, self.track)

    def candidate(self, strategy: CostBasedDefenseStrategy, target_d: float):
        return next(item for item in strategy.last_candidates if item.target_d == target_d)

    def test_alongside_attacker_blocks_the_cut_across_candidate(self) -> None:
        alongside = defense_observation("rear", 19.9, 0.6, 3.0, self.track)
        strategy = CostBasedDefenseStrategy(self.config, "rear")
        decision = strategy.update(self.defender, (alongside,), self.track, 0.0)
        cut = self.candidate(strategy, 0.6)
        self.assertFalse(cut.feasible)
        self.assertEqual(cut.collision.kind, "responsibility")
        self.assertTrue(self.candidate(strategy, 0.0).feasible)
        self.assertLess(decision.target_d, 0.6)
        # 原本設定（守方無碰撞條件）會直接對齊攻方。
        free = CostBasedDefenseStrategy(replace(self.config, responsibility=None), "rear")
        self.assertEqual(free.update(self.defender, (alongside,), self.track, 0.0).target_d, 0.6)

    def test_attacker_clearly_behind_does_not_restrict_blocking(self) -> None:
        behind = defense_observation("rear", 18.0, 0.6, 3.0, self.track)
        strategy = CostBasedDefenseStrategy(self.config, "rear")
        decision = strategy.update(self.defender, (behind,), self.track, 0.0)
        self.assertTrue(all(item.feasible for item in strategy.last_candidates))
        self.assertEqual(decision.target_d, 0.6)

    def test_leading_defender_is_relieved_within_the_collision_radius(self) -> None:
        # 同車道、後車中心落後 0.55 m：距離小於 r_col，但守方在前而放寬。
        close = defense_observation("rear", 19.45, 0.0, 3.0, self.track)
        strategy = CostBasedDefenseStrategy(self.config, "rear")
        strategy.update(self.defender, (close,), self.track, 0.0)
        self.assertTrue(self.candidate(strategy, 0.0).feasible)

    def test_every_other_vehicle_is_checked_and_the_front_one_binds(self) -> None:
        attacker = defense_observation("rear", 15.0, 0.6, 3.0, self.track)
        third = defense_observation("third", 20.5, 0.0, 3.0, self.track)
        strategy = CostBasedDefenseStrategy(self.config, "rear")
        strategy.update(self.defender, (attacker, third), self.track, 0.0)
        self.assertEqual(len(strategy.last_other_predictions), 2)
        self.assertEqual(strategy.last_other_gaps, (-5.0, 0.5))
        center = self.candidate(strategy, 0.0)
        self.assertFalse(center.feasible)
        self.assertEqual(center.collision.vehicle_id, "third")

    def test_bicycle_rollout_uses_the_same_check_times(self) -> None:
        alongside = defense_observation("rear", 19.9, 0.6, 3.0, self.track)
        strategy = CostBasedDefenseStrategy(self.config, "rear", prediction_config(3.0))
        strategy.update(self.defender, (alongside,), self.track, 0.0)
        self.assertFalse(self.candidate(strategy, 0.6).feasible)
        self.assertTrue(self.candidate(strategy, 0.0).feasible)

    def test_disabled_responsibility_keeps_the_original_rectangle_condition(self) -> None:
        config = replace(self.config, responsibility=None, collision_check_enabled=True)
        strategy = CostBasedDefenseStrategy(config, "rear")
        strategy.update(self.defender, (defense_observation("rear", 18.0, 0.6, 3.0, self.track),),
                        self.track, 0.0)
        self.assertEqual(strategy.last_other_predictions, ())
        self.assertIsNotNone(strategy.last_rear_prediction)

    def test_predicted_pass_no_longer_forces_the_leading_defender_to_yield(self) -> None:
        # 攻方落後 2 m、快 3 m/s，等速預測約 0.67 s 後穿過守方。
        faster = defense_observation("rear", 18.0, 0.6, 6.0, self.track)
        base = replace(self.config, q_block=15.0)
        hard = CostBasedDefenseStrategy(base, "rear")
        hard.update(self.defender, (faster,), self.track, 0.0)
        self.assertFalse(self.candidate(hard, 0.6).feasible)

        free = CostBasedDefenseStrategy(replace(base, responsibility=SOFT), "rear")
        decision = free.update(self.defender, (faster,), self.track, 0.0)
        self.assertTrue(all(item.feasible for item in free.last_candidates))
        self.assertEqual(decision.target_d, 0.6)
        self.assertEqual(self.candidate(free, 0.6).leader_cost, 0.0)

        weighted = CostBasedDefenseStrategy(
            replace(base, responsibility=SOFT, leader_penalty_weight=1e4), "rear")
        decision = weighted.update(self.defender, (faster,), self.track, 0.0)
        blocking = self.candidate(weighted, 0.6)
        self.assertTrue(blocking.feasible)
        self.assertGreater(blocking.leader_cost, 0.0)
        self.assertAlmostEqual(blocking.race_cost - self.candidate(free, 0.6).race_cost,
                               blocking.leader_cost)
        self.assertLess(decision.target_d, 0.6)

    def test_overlap_rule_for_the_defender(self) -> None:
        config = replace(self.config, responsibility=OVERLAP)
        # 攻方落後 0.3 m 並排（重疊中）：守方不能切向攻方。
        alongside = defense_observation("rear", 19.7, 0.6, 3.0, self.track)
        strategy = CostBasedDefenseStrategy(config, "rear")
        strategy.update(self.defender, (alongside,), self.track, 0.0)
        self.assertFalse(self.candidate(strategy, 0.6).feasible)
        self.assertEqual(self.candidate(strategy, 0.6).collision.kind, "responsibility")
        self.assertTrue(self.candidate(strategy, 0.0).feasible)
        soft = CostBasedDefenseStrategy(replace(config, responsibility=SOFT), "rear")
        soft.update(self.defender, (alongside,), self.track, 0.0)
        self.assertTrue(self.candidate(soft, 0.6).feasible)  # leader_soft 下守方免責
        # 攻方落後 0.8 m、快 3 m/s（預測會超越）：尚未重疊，守方仍可阻擋。
        faster = defense_observation("rear", 19.2, 0.6, 6.0, self.track)
        blocking = CostBasedDefenseStrategy(config, "rear")
        decision = blocking.update(self.defender, (faster,), self.track, 0.0)
        self.assertTrue(all(item.feasible for item in blocking.last_candidates))
        self.assertEqual(decision.target_d, 0.6)

    def test_leader_soft_keeps_the_front_vehicle_hard_for_the_defender(self) -> None:
        attacker = defense_observation("rear", 19.6, 0.0, 3.0, self.track)
        # 前車在前 0.9 m、慢 1 m/s：留在中心約 0.34 s 後進入 r_col，橫移到 −0.6 則可避開。
        third = defense_observation("third", 20.9, 0.2, 2.0, self.track)
        config = replace(self.config, responsibility=SOFT, leader_penalty_weight=100.0,
                         transition_length=1.0)
        strategy = CostBasedDefenseStrategy(config, "rear")
        strategy.update(self.defender, (attacker, third), self.track, 0.0)
        center = self.candidate(strategy, 0.0)
        self.assertFalse(center.feasible)
        self.assertEqual(center.collision.vehicle_id, "third")
        away = self.candidate(strategy, -0.6)
        self.assertTrue(away.feasible)
        self.assertGreater(away.leader_cost, 0.0)  # 與後方 0.4 m 的攻方仍在 r_col 內

    def test_rear_prediction_records_progress_and_invalid_setting_is_rejected(self) -> None:
        rear = defense_observation("rear", 18.0, 0.6, 3.0, self.track)
        prediction = predict_rear(rear, self.track, 1.0, 0.1)
        self.assertEqual(len(prediction.progress), len(prediction.times))
        self.assertAlmostEqual(prediction.progress[-1], 3.0)
        with self.assertRaises(ValueError):
            DefenseConfig(responsibility="on")
        with self.assertRaises(ValueError):
            DefenseConfig(leader_penalty_weight=-1.0)


class UncertaintyEllipseTests(unittest.TestCase):
    """對方帶有位置不確定性時，圓 r_col 改成沿賽道 r_col+along、橫向 r_col+across 的橢圓。"""

    times = (0.0, 0.1, 0.2)

    def pair(self, x: float, y: float, uncertainty: PositionUncertainty | None, delta_s: float = 1.0):
        return PairPrediction("other", GEOMETRY, straight_states(x, y, 3), np.full(3, delta_s), uncertainty)

    @staticmethod
    def ellipse(tangent: float, along: float, across: float) -> PositionUncertainty:
        return PositionUncertainty(np.full(3, tangent), np.full(3, along), np.full(3, across))

    def test_zero_increments_match_the_circle(self) -> None:
        own = straight_states(0.0, 0.0, 3, step=0.1)
        for x, y in ((0.5, 0.2), (-0.3, 0.7), (1.2, -0.4)):
            for use_bound in (True, False):
                with self.subTest(x=x, y=y, use_bound=use_bound):
                    circle = responsibility_constraint(own, GEOMETRY, self.pair(x, y, None), CONFIG, use_bound)
                    ellipse = responsibility_constraint(
                        own, GEOMETRY, self.pair(x, y, self.ellipse(0.7, 0.0, 0.0)), CONFIG, use_bound)
                    np.testing.assert_allclose(ellipse, circle, rtol=0.0, atol=1e-12)

    def test_axes_follow_the_track_tangent(self) -> None:
        behind = straight_states(-0.9, 0.0, 3)   # 對方在原點；自車沿 x 相距 0.9 m
        beside = straight_states(0.0, 0.9, 3)    # 沿 y 相距 0.9 m
        circle_values = [responsibility_constraint(own, GEOMETRY, self.pair(0.0, 0.0, None), OVERLAP, False)
                         for own in (behind, beside)]
        self.assertTrue(all(np.all(values > 0.0) for values in circle_values))   # 0.9 > r_col，圓形不違反
        # 切線沿 +x：沿賽道半軸 1.1、橫向 0.6 → 後方 0.9 m 落在橢圓內，側邊 0.9 m 不受影響。
        along_x = self.pair(0.0, 0.0, self.ellipse(0.0, 0.5, 0.0))
        self.assertTrue(np.all(responsibility_constraint(behind, GEOMETRY, along_x, OVERLAP, False) < 0.0))
        self.assertTrue(np.all(responsibility_constraint(beside, GEOMETRY, along_x, OVERLAP, False) > 0.0))
        # 切線沿 +y：兩軸對調。
        along_y = self.pair(0.0, 0.0, self.ellipse(math.pi / 2.0, 0.5, 0.0))
        self.assertTrue(np.all(responsibility_constraint(behind, GEOMETRY, along_y, OVERLAP, False) > 0.0))
        self.assertTrue(np.all(responsibility_constraint(beside, GEOMETRY, along_y, OVERLAP, False) < 0.0))
        # 手算：Δt=−0.9、半軸 1.1 → r²·(0.9/1.1)² − r²。
        expected = 0.36 * (0.9 / 1.1) ** 2 - 0.36
        np.testing.assert_allclose(
            ellipse_clearance(np.array(((-0.9, 0.0),)), PositionUncertainty([0.0], [0.5], [0.0]), 0.6),
            [expected], atol=1e-12)

    def test_responsibility_roles_are_unchanged(self) -> None:
        # overlap_rule：自車在後須避開橢圓；自車完全在前不負責，懲罰仍用圓形距離。
        stretched = self.ellipse(0.0, 0.5, 0.0)
        follower = straight_states(-0.9, 0.0, 3)
        result = evaluate_responsibility(self.times, follower, GEOMETRY,
                                         (self.pair(0.0, 0.0, stretched, delta_s=0.9),), OVERLAP)
        self.assertEqual(result.violation, PredictedCollision("other", 0.1, kind="responsibility"))
        leader = straight_states(0.9, 0.0, 3)
        result = evaluate_responsibility(self.times, leader, GEOMETRY,
                                         (self.pair(0.0, 0.0, stretched, delta_s=-0.9),), OVERLAP)
        self.assertIsNone(result.violation)
        self.assertEqual(result.leader_penalty, 0.0)

    def test_invalid_uncertainty_is_rejected(self) -> None:
        for tangent, along, across in (([0.0, 0.0], [0.0], [0.0]), ([0.0], [-0.1], [0.0]),
                                       ([math.nan], [0.0], [0.0]), (np.zeros((1, 1)), [0.0], [0.0])):
            with self.subTest(tangent=tangent, along=along, across=across), self.assertRaises(ValueError):
                PositionUncertainty(tangent, along, across)
        short = PositionUncertainty([0.0, 0.0], [0.1, 0.1], [0.1, 0.1])
        with self.assertRaises(ValueError):
            responsibility_constraint(straight_states(0.0, 0.0, 3), GEOMETRY, self.pair(1.0, 0.0, short), CONFIG)


class EllipseShapeTests(unittest.TestCase):
    """shape="ellipse"：對方車身座標下縱向 0.6、橫向 0.45 的橢圓，取代 r_col 的圓。"""

    ellipse_config = ResponsibilityConfig(overlap_rule=True, shape="ellipse",
                                          ellipse_longitudinal=0.6, ellipse_lateral=0.45)
    circle_config = ResponsibilityConfig(collision_radius=0.5, overlap_rule=True)

    @staticmethod
    def other(yaw: float = 0.0, uncertainty: PositionUncertainty | None = None) -> PairPrediction:
        # 對方碰撞框中心固定在原點：後軸往車尾方向退 rear_axle_to_center。
        offset = GEOMETRY.rear_axle_to_center
        state = VehicleState(-offset * math.cos(yaw), -offset * math.sin(yaw), yaw, 0.0)
        return PairPrediction("other", GEOMETRY, (state, state), np.full(2, 1.0), uncertainty)

    @staticmethod
    def own_at(x: float, y: float) -> tuple[VehicleState, ...]:
        """自車碰撞框中心在 (x, y)、車頭沿 +x。"""
        state = VehicleState(x - GEOMETRY.rear_axle_to_center, y, 0.0, 0.0)
        return (state, state)

    def values(self, x: float, y: float, other: PairPrediction, config: ResponsibilityConfig) -> np.ndarray:
        return responsibility_constraint(self.own_at(x, y), GEOMETRY, other, config, use_bound=False)

    def test_in_line_needs_the_longitudinal_axis_and_beside_needs_the_lateral_axis(self) -> None:
        other = self.other()
        for x, y, violated in ((-0.59, 0.0, True), (-0.61, 0.0, False), (0.59, 0.0, True),
                               (0.0, 0.44, True), (0.0, 0.46, False), (0.0, -0.46, False)):
            with self.subTest(x=x, y=y):
                self.assertEqual(bool(np.all(self.values(x, y, other, self.ellipse_config) < 0.0)), violated)
        # 對照：圓 r=0.5 時並排 0.46 m 違反，同一條線 0.55 m 卻不違反。
        self.assertTrue(np.all(self.values(0.0, 0.46, other, self.circle_config) < 0.0))
        self.assertTrue(np.all(self.values(-0.55, 0.0, other, self.circle_config) > 0.0))
        # 手算：Δt=−0.3、Δn=0.3 → 0.45²·[(0.3/0.6)² + (0.3/0.45)²] − 0.45²。
        expected = 0.2025 * (0.25 + (0.3 / 0.45) ** 2) - 0.2025
        np.testing.assert_allclose(self.values(-0.3, 0.3, other, self.ellipse_config), expected, atol=1e-12)

    def test_axes_follow_the_other_vehicle_heading(self) -> None:
        turned = self.other(yaw=math.pi / 2.0)
        # 對方車頭沿 +y：沿 y 相距 0.55 m 違反，沿 x 相距 0.55 m 不違反。
        self.assertTrue(np.all(self.values(0.0, 0.55, turned, self.ellipse_config) < 0.0))
        self.assertTrue(np.all(self.values(0.55, 0.0, turned, self.ellipse_config) > 0.0))

    def test_uncertainty_enlarges_the_axes_along_its_tangent(self) -> None:
        # 不確定性的切線沿 +y，忽略對方 yaw；半軸 0.6+0.2、0.45+0.1。
        stretched = self.other(yaw=0.0, uncertainty=PositionUncertainty([math.pi / 2.0] * 2, [0.2] * 2, [0.1] * 2))
        self.assertTrue(np.all(self.values(0.0, 0.75, stretched, self.ellipse_config) < 0.0))
        self.assertTrue(np.all(self.values(0.0, 0.85, stretched, self.ellipse_config) > 0.0))
        self.assertTrue(np.all(self.values(0.5, 0.0, stretched, self.ellipse_config) < 0.0))
        self.assertTrue(np.all(self.values(0.6, 0.0, stretched, self.ellipse_config) > 0.0))

    def test_responsibility_roles_are_unchanged(self) -> None:
        times = (0.0, 0.1, 0.2)
        other = PairPrediction("other", GEOMETRY, straight_states(0.0, 0.0, 3), np.full(3, 0.5))
        follower = straight_states(-0.5, 0.0, 3)   # 同一條線、中心相距 0.5 m < 0.6
        result = evaluate_responsibility(times, follower, GEOMETRY, (other,), self.ellipse_config)
        self.assertEqual(result.violation, PredictedCollision("other", 0.1, kind="responsibility"))
        beside = straight_states(0.0, 0.5, 3)      # 並排相距 0.5 m > 0.45，圓 r=0.5 也剛好不違反
        self.assertIsNone(evaluate_responsibility(times, beside, GEOMETRY, (other,), self.ellipse_config).violation)
        ahead = PairPrediction("other", GEOMETRY, straight_states(0.0, 0.0, 3), np.full(3, -0.7))
        leader = straight_states(0.7, 0.0, 3)      # 自車完全在前，不負責
        result = evaluate_responsibility(times, leader, GEOMETRY, (ahead,), self.ellipse_config)
        self.assertIsNone(result.violation)
        self.assertEqual(result.leader_penalty, 0.0)

    def test_default_shape_is_the_circle_and_invalid_settings_are_rejected(self) -> None:
        self.assertEqual(ResponsibilityConfig().shape, "circle")
        for kwargs in ({"shape": "square"}, {"ellipse_longitudinal": 0.0}, {"ellipse_lateral": -0.1},
                       {"ellipse_lateral": math.inf}, {"ellipse_longitudinal": math.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ResponsibilityConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
