"""曲率三元組的分類與涵蓋比例。"""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from core.track_factory import TrackConfig, create_track
from strategy.interaction_features import CURVATURE_LOOKAHEAD, centerline_curvature
from training_data.curvature_coverage import (
    box_fraction, classify, coverage_table, curvature_profile, summary_table, support_fraction,
)


class ClassifyTests(unittest.TestCase):
    def test_straight_entry_steady_exit_and_reversal(self) -> None:
        rows = [
            (0.0, 0.01, -0.02),       # 直道
            (0.0, 0.0, 0.33),         # 進入中等左彎
            (0.5, 0.5, 0.5),          # 急左彎內
            (-0.125, -0.125, 0.0),    # 離開緩右彎
            (0.2, 0.0, -0.2),         # 左右換向
        ]
        self.assertEqual(classify(rows), [
            "straight", "entry_left_medium", "steady_left_tight", "exit_right_gentle", "reversal",
        ])

    def test_tables(self) -> None:
        labels = ["straight", "straight", "steady_left_medium", "entry_right_tight", "reversal"]
        self.assertEqual(coverage_table(labels), {
            "entry_right_tight": 0.2, "reversal": 0.2, "steady_left_medium": 0.2, "straight": 0.4})
        self.assertEqual(summary_table(labels), {"straight": 0.4, "left": 0.2, "right": 0.2, "reversal": 0.2})
        with self.assertRaises(ValueError):
            coverage_table([])


class SupportTests(unittest.TestCase):
    def test_support_and_box_fractions(self) -> None:
        reference = np.array([(0.0, 0.0, 0.0), (0.33, 0.33, 0.33), (0.0, 0.0, 0.33)])
        self.assertEqual(support_fraction(reference, reference, 0.0), 1.0)
        self.assertEqual(support_fraction(reference, -reference[1:], 0.05), 0.0)
        query = np.array([(0.0, 0.0, 0.02), (0.2, 0.2, 0.2)])
        self.assertEqual(support_fraction(reference, query, 0.05), 0.5)
        # 逐欄範圍：(0.2, 0.2, 0.2) 在盒內但離任何參考點都遠。
        self.assertEqual(box_fraction(reference, query), 1.0)
        self.assertEqual(box_fraction(reference, -reference[1:]), 0.0)
        with self.assertRaises(ValueError):
            support_fraction(reference, query, -1.0)


class ProfileTests(unittest.TestCase):
    def test_profile_matches_the_online_feature_definition(self) -> None:
        track = create_track(TrackConfig(name="kmdkl", width=1.5))
        s, triples = curvature_profile(track, step=1.3)
        self.assertEqual(triples.shape, (len(s), 3))
        for index in range(0, len(s), 7):
            for k in range(3):
                self.assertEqual(triples[index, k],
                                 centerline_curvature(track, float(s[index]) + k * CURVATURE_LOOKAHEAD))

    def test_mirror_swaps_left_and_right_shares(self) -> None:
        config = TrackConfig(name="coverage", width=1.5)
        forward = summary_table(classify(curvature_profile(create_track(config), step=0.5)[1]))
        mirrored = summary_table(classify(curvature_profile(create_track(replace(config, mirror=True)), step=0.5)[1]))
        self.assertAlmostEqual(forward["left"], mirrored["right"], delta=0.01)
        self.assertAlmostEqual(forward["right"], mirrored["left"], delta=0.01)
        self.assertGreater(forward["right"], 0.1)
        self.assertGreater(forward["reversal"], 0.0)


class CollectTrackTests(unittest.TestCase):
    def test_collect_builds_the_requested_track(self) -> None:
        from pathlib import Path
        import interaction_gp
        import main

        class Stop(Exception):
            pass

        original = main.create_demo_track
        calls = []

        def record(*args):
            # _demo_settings 先以預設賽道建立設定；collect 指定賽道的那一次呼叫才中止。
            if not args:
                return original()
            calls.append(args)
            raise Stop

        for kwargs, expected in (({"track_name": "coverage", "mirror": True}, ("coverage", True)),
                                 ({}, ("rounded_rectangle", False))):
            calls.clear()
            with self.subTest(kwargs=kwargs), patch("main.create_demo_track", side_effect=record):
                with self.assertRaises(Stop):
                    interaction_gp.collect(Path("unused"), 5, 1.0, 0, **kwargs)
                self.assertEqual(calls, [expected])

if __name__ == "__main__":
    unittest.main()
