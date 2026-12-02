"""橫向目標：固定 candidate_offsets，或依當下路寬等距取 lateral_target_count 個。"""

from dataclasses import replace
import unittest

from core.track import Track
from core.vehicle_geometry import VehicleGeometry
from strategy.common import evenly_spaced_targets, lateral_targets
from strategy.defending import DefenseConfig
from strategy.relative_overtaking import RelativeOvertakingConfig

GEOMETRY = VehicleGeometry(0.55, 0.30, 0.12)  # 半車寬 0.15


def straight(width: float) -> Track:
    return Track(((0.0, 0.0), (10.0, 0.0), (20.0, 0.0)), closed=False, width=width)


class LateralTargetCountTests(unittest.TestCase):
    def test_targets_span_the_reachable_width_evenly(self) -> None:
        # 路寬 1.5、留距 0：上限 0.75 − 0.15 = 0.6。
        self.assertEqual(lateral_targets((), straight(1.5), GEOMETRY, 0.0, 7),
                         (0.0, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6))
        # 路寬 2.0、留距 0.1：上限 0.75。
        self.assertEqual(lateral_targets((), straight(2.0), GEOMETRY, 0.1, 5),
                         (0.0, -0.75, -0.375, 0.375, 0.75))

    def test_even_counts_still_keep_the_centerline(self) -> None:
        targets = lateral_targets((), straight(1.5), GEOMETRY, 0.0, 4)
        self.assertEqual(targets, (0.0, -0.6, -0.2, 0.2, 0.6))
        self.assertEqual(lateral_targets((), straight(1.5), GEOMETRY, 0.0, 1), (0.0,))

    def test_count_overrides_offsets_and_none_keeps_them(self) -> None:
        offsets = (-0.3, 0.0, 0.3)
        self.assertEqual(lateral_targets(offsets, straight(1.5), GEOMETRY, 0.0), (0.0, -0.3, 0.3))
        self.assertEqual(lateral_targets(offsets, straight(1.5), GEOMETRY, 0.0, 3), (0.0, -0.6, 0.6))

    def test_edges_are_never_dropped_by_rounding(self) -> None:
        for width in (1.37, 1.5, 1.73, 2.0, 2.4):
            for count in range(2, 12):
                with self.subTest(width=width, count=count):
                    targets = lateral_targets((), straight(width), GEOMETRY, 0.0, count)
                    self.assertEqual(len(targets), count + (count % 2 == 0))
                    self.assertAlmostEqual(max(targets), width / 2.0 - 0.15, places=12)
                    self.assertAlmostEqual(min(targets), -(width / 2.0 - 0.15), places=12)

    def test_invalid_counts_are_rejected(self) -> None:
        for count in (0, -1, 2.5, True):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    evenly_spaced_targets(0.6, count)
                with self.assertRaises(ValueError):
                    RelativeOvertakingConfig(lateral_target_count=count)
                with self.assertRaises(ValueError):
                    DefenseConfig(lateral_target_count=count)

    def test_defaults_keep_fixed_offsets(self) -> None:
        self.assertIsNone(RelativeOvertakingConfig().lateral_target_count)
        self.assertIsNone(DefenseConfig().lateral_target_count)
        self.assertEqual(replace(RelativeOvertakingConfig(), lateral_target_count=5).lateral_target_count, 5)


class StrategyWiringTests(unittest.TestCase):
    """攻守策略實際比較的候選，依當下路寬等距分配。"""

    def test_relative_overtake_candidates_follow_the_count(self) -> None:
        from tests.test_bicycle_prediction import observation, prediction_config
        from strategy.relative_overtaking import RelativeOvertakingStrategy
        import numpy as np
        track = Track(np.array(((0, 0), (100, 0), (100, 100), (0, 100))), width=1.5)
        config = RelativeOvertakingConfig(candidate_offsets=(0.0, 0.45), lateral_target_count=5,
                                          safety_margin=0.0, prediction_horizon=0.1)
        strategy = RelativeOvertakingStrategy(config, prediction_config(), {"front": prediction_config(5.0)})
        strategy.update(observation(track, "ego", 20.0, 0.0, 6.0),
                        (observation(track, "front", 22.5, 0.0, 3.0),), track, 0.0)
        self.assertEqual(sorted({item.maneuver.target_d for item in strategy.last_candidates}),
                         [-0.6, -0.3, 0.0, 0.3, 0.6])

    def test_defend_candidates_follow_the_count(self) -> None:
        from tests.test_defending_strategy import observation
        from strategy.defending import CostBasedDefenseStrategy
        import numpy as np
        track = Track(np.array(((0, 0), (100, 0), (100, 100), (0, 100))), width=2.0)
        config = DefenseConfig(collision_check_enabled=False, lateral_target_count=3, safety_margin=0.0)
        strategy = CostBasedDefenseStrategy(config, "ego")
        strategy.update(observation("defender", 20.0, 0.0, 3.0, track),
                        (observation("ego", 14.0, 0.6, 5.0, track),), track, 0.0)
        self.assertEqual(sorted(item.target_d for item in strategy.last_candidates), [-0.85, 0.0, 0.85])


if __name__ == "__main__":
    unittest.main()
