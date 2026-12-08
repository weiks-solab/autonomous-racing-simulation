"""Check the actual shape and coordinate queries of interchangeable tracks."""

from dataclasses import replace
import math
import unittest

import numpy as np

from core.track import Track
from core.track_factory import TrackConfig, create_track
from core.track_geometry import track_length, track_to_world, world_to_track
from core.vehicle_state import VehicleState
from strategy.interaction_features import centerline_curvature


class TrackFactoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = TrackConfig()
        self.track = create_track(self.config)

    def test_four_straights_and_four_circular_corners_form_one_closed_loop(self) -> None:
        points = self.track.centerline
        self.assertTrue(self.track.closed)
        self.assertEqual(points.shape, (500, 2))
        np.testing.assert_allclose(points.min(axis=0), (-10.0, -6.0))
        np.testing.assert_allclose(points.max(axis=0), (10.0, 6.0))
        np.testing.assert_allclose(points[0], (-7.0, -6.0))
        self.assertFalse(np.array_equal(points[0], points[-1]))

        # 每點到內側 14 x 6 矩形的距離為 3 m；也涵蓋四個圓弧。
        corner_offsets = np.maximum(np.abs(points) - (7.0, 3.0), 0.0)
        np.testing.assert_allclose(np.linalg.norm(corner_offsets, axis=1), 3.0, atol=1e-12)
        for axis, value in ((0, -10.0), (0, 10.0), (1, -6.0), (1, 6.0)):
            self.assertGreater(np.count_nonzero(np.isclose(points[:, axis], value)), 20)

    def test_uniform_sampling_closes_without_a_heading_jump(self) -> None:
        segments = np.roll(self.track.centerline, -1, axis=0) - self.track.centerline
        lengths = np.linalg.norm(segments, axis=1)
        expected_length = 2 * (20.0 + 12.0 - 4 * 3.0) + 2 * math.pi * 3.0
        self.assertAlmostEqual(track_length(self.track), expected_length, delta=0.003)
        self.assertGreater(float(lengths.min() / lengths.max()), 0.999)
        headings = np.arctan2(segments[:, 1], segments[:, 0])
        turns = (np.roll(headings, -1) - headings + math.pi) % (2 * math.pi) - math.pi
        self.assertGreaterEqual(float(turns.min()), -1e-12)
        self.assertLess(float(turns.max()), 0.05)

    def test_track_coordinates_round_trip_on_straights_and_corners(self) -> None:
        lengths = np.linalg.norm(np.roll(self.track.centerline, -1, axis=0)
                                 - self.track.centerline, axis=1)
        starts = np.concatenate(([0.0], np.cumsum(lengths)))
        for index in range(0, len(lengths), 17):
            s = float(starts[index] + lengths[index] / 2.0)
            for d in (-0.6, 0.0, 0.6):
                with self.subTest(index=index, d=d):
                    point = track_to_world(s, d, self.track)
                    position = world_to_track(VehicleState(*point, 0.0, 0.0), self.track)
                    self.assertAlmostEqual(position.s, s, places=7)
                    self.assertAlmostEqual(position.d, d, places=7)

    def test_oval_selection_preserves_the_existing_generator(self) -> None:
        config = replace(self.config, name="oval", semi_major_axis=8.0,
                         semi_minor_axis=4.0, point_count=120, width=1.5)
        expected = Track.create_oval(8.0, 4.0, 120, width=1.5)
        actual = create_track(config)
        np.testing.assert_array_equal(actual.centerline, expected.centerline)
        self.assertEqual(actual.width, expected.width)

    def test_custom_dimensions_change_the_geometry(self) -> None:
        config = replace(self.config, rectangle_length=30.0, rectangle_height=14.0,
                         corner_radius=4.0, point_count=600, width=1.5)
        track = create_track(config)
        self.assertEqual(track.centerline.shape, (600, 2))
        self.assertEqual(track.width, 1.5)
        np.testing.assert_allclose(track.centerline.min(axis=0), (-15.0, -7.0))
        np.testing.assert_allclose(track.centerline.max(axis=0), (15.0, 7.0))
        offsets = np.maximum(np.abs(track.centerline) - (11.0, 3.0), 0.0)
        np.testing.assert_allclose(np.linalg.norm(offsets, axis=1), 4.0, atol=1e-12)

    def test_invalid_shapes_are_rejected(self) -> None:
        changes = (
            {"name": "unknown"}, {"rectangle_length": 0.0},
            {"rectangle_height": float("nan")}, {"corner_radius": float("inf")},
            {"corner_radius": 0.0}, {"corner_radius": 6.0},
            {"rectangle_length": 5.0}, {"width": 6.0}, {"width": -1.0},
            {"point_count": 15},
        )
        for values in changes:
            with self.subTest(values=values), self.assertRaises(ValueError):
                create_track(replace(self.config, **values))
        for count in (True, 40.5):
            with self.subTest(count=count), self.assertRaises(TypeError):
                create_track(replace(self.config, point_count=count))


class KmdklTrackTests(unittest.TestCase):
    """論文（KMDKL）賽道：直線與半徑 1 的圓弧組成一圈，含一個右彎；預設放大 3 倍。"""

    def setUp(self) -> None:
        self.config = TrackConfig(name="kmdkl")
        self.track = create_track(self.config)

    def test_closed_uniform_loop_with_the_expected_length(self) -> None:
        points = self.track.centerline
        self.assertTrue(self.track.closed)
        self.assertEqual(points.shape, (500, 2))
        np.testing.assert_array_equal(points[0], (0.0, 0.0))
        lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        self.assertGreater(float(lengths.min() / lengths.max()), 0.999)
        # 3×(2.3+2.3+2.0+2.0) 的直線，加 3×3π 的圓弧（兩個 180°、兩個 90°，半徑 3）。
        self.assertAlmostEqual(track_length(self.track), 3.0 * (8.6 + 3.0 * math.pi), delta=0.003)
        np.testing.assert_allclose(points.min(axis=0), (-9.0, 0.0), atol=1e-9)
        np.testing.assert_allclose(points.max(axis=0), (9.9, 12.0), atol=1e-3)

    def test_passes_the_scaled_key_points_and_contains_one_right_turn(self) -> None:
        points = self.track.centerline
        spacing = track_length(self.track) / len(points)
        for key in ((6.9, 0.0), (6.9, 6.0), (0.0, 6.0), (-3.0, 9.0), (-9.0, 9.0), (-9.0, 3.0), (-6.0, 0.0)):
            with self.subTest(key=key):
                self.assertLess(float(np.min(np.linalg.norm(points - key, axis=1))), spacing)
        segments = np.roll(points, -1, axis=0) - points
        headings = np.arctan2(segments[:, 1], segments[:, 0])
        turns = (np.roll(headings, -1) - headings + math.pi) % (2 * math.pi) - math.pi
        self.assertAlmostEqual(float(turns.sum()), 2 * math.pi, places=9)
        # 右彎 90°、半徑 3：約 4.71 m 的負轉向。
        right = turns < -1e-9
        self.assertAlmostEqual(float(-turns[right].sum()), math.pi / 2, delta=0.05)

    def test_points_between_the_parallel_straights_project_to_their_own_straight(self) -> None:
        # 兩條平行直線：y=0 朝 +x、y=6 朝 −x（x 介於 0～6.9），路寬 2.0；d 以行進方向左側為正。
        for y, expected_d in ((0.9, 0.9), (-0.9, -0.9), (5.1, 0.9), (6.9, -0.9)):
            with self.subTest(y=y):
                position = world_to_track(VehicleState(3.0, y, 0.0, 0.0), self.track)
                self.assertAlmostEqual(position.d, expected_d, places=9)
        lengths = np.linalg.norm(np.roll(self.track.centerline, -1, axis=0) - self.track.centerline, axis=1)
        starts = np.concatenate(([0.0], np.cumsum(lengths)))
        for index in range(0, len(lengths), 13):
            s = float(starts[index] + lengths[index] / 2.0)
            for d in (-0.6, 0.0, 0.6):
                with self.subTest(index=index, d=d):
                    point = track_to_world(s, d, self.track)
                    position = world_to_track(VehicleState(*point, 0.0, 0.0), self.track)
                    self.assertAlmostEqual(position.s, s, places=7)
                    self.assertAlmostEqual(position.d, d, places=7)

    def test_original_scale_and_invalid_settings(self) -> None:
        original = create_track(replace(self.config, kmdkl_scale=1.0, width=1.7))
        self.assertAlmostEqual(track_length(original), 8.6 + 3.0 * math.pi, delta=0.002)
        for values in ({"kmdkl_scale": 0.0}, {"kmdkl_scale": float("nan")},
                       {"kmdkl_scale": 1.0, "width": 2.0},   # 兩條直線之間的牆厚為 0
                       {"kmdkl_scale": 0.8, "width": 1.7},   # 牆厚為負，半路寬也超過彎道半徑 0.8
                       {"width": 0.0}, {"point_count": 15}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                create_track(replace(self.config, **values))
        with self.assertRaises(TypeError):
            create_track(replace(self.config, point_count=40.5))


class CoverageTrackTests(unittest.TestCase):
    """曲率涵蓋賽道：左右彎、半徑 2／3／5／8 m、髮夾彎、兩種順序的 S 彎；鏡像後左右互換。"""

    def setUp(self) -> None:
        self.config = TrackConfig(name="coverage", width=1.5)
        self.track = create_track(self.config)

    def test_closed_uniform_loop_with_the_expected_length_and_key_points(self) -> None:
        points = self.track.centerline
        self.assertEqual(points.shape, (500, 2))
        np.testing.assert_array_equal(points[0], (0.0, 0.0))
        lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        self.assertGreater(float(lengths.min() / lengths.max()), 0.999)
        expected = 43.0 + 5.0 * math.sqrt(3.0) + 52.0 / 3.0 * math.pi
        self.assertAlmostEqual(track_length(self.track), expected, delta=0.01)
        top = 19.0 + 5.0 * math.sqrt(3.0)
        spacing = track_length(self.track) / len(points)
        for key in ((12.0, 0.0), (17.0, 5.0), (17.0, 9.0), (20.0, 12.0), (23.0, 15.0), (23.0, top),
                    (19.0, top), (17.0, top - 4.0), (0.0, top - 4.0), (-8.0, top - 12.0), (-3.0, 3.0)):
            with self.subTest(key=key):
                self.assertLess(float(np.min(np.linalg.norm(points - key, axis=1))), spacing)

    def test_turns_cover_both_sides_and_all_four_radii(self) -> None:
        points = self.track.centerline
        segments = np.roll(points, -1, axis=0) - points
        headings = np.arctan2(segments[:, 1], segments[:, 0])
        turns = (np.roll(headings, -1) - headings + math.pi) % (2 * math.pi) - math.pi
        self.assertAlmostEqual(float(turns.sum()), 2 * math.pi, places=9)
        # 左轉 90+90+180+90+60+90=600°，右轉 90+90+60=240°。
        self.assertAlmostEqual(float(turns[turns > 1e-9].sum()), math.radians(600.0), delta=0.05)
        self.assertAlmostEqual(float(-turns[turns < -1e-9].sum()), math.radians(240.0), delta=0.05)
        for mirror in (False, True):
            track = create_track(replace(self.config, mirror=mirror))
            curvature = np.array([centerline_curvature(track, s)
                                  for s in np.arange(0.0, track_length(track), 0.1)])
            for radius, sides in ((2.0, (1, -1)), (3.0, (1, -1)), (5.0, (1, -1)), (8.0, (-1,) if mirror else (1,))):
                for side in sides:
                    with self.subTest(mirror=mirror, radius=radius, side=side):
                        near = np.abs(curvature - side / radius) < 0.03
                        self.assertGreater(int(np.count_nonzero(near)), 20)

    def test_sections_are_separated_by_a_wall_and_project_to_themselves(self) -> None:
        points = self.track.centerline
        length = track_length(self.track)
        s = np.linspace(0.0, length, len(points), endpoint=False)
        minimum = math.inf
        for index in range(len(points)):
            along = np.abs(s - s[index])
            far = np.minimum(along, length - along) > 8.0
            minimum = min(minimum, float(np.linalg.norm(points[far] - points[index], axis=1).min()))
        self.assertGreaterEqual(minimum, self.track.width + 1.0)
        self.assertAlmostEqual(minimum, 4.0, delta=0.01)
        # 髮夾兩側：x=23 朝北、x=19 朝南（y 約 25.7～27.7），兩側內緣的點都在行進方向左側，仍投影到自己那段。
        for x, expected_d in ((22.3, 0.7), (19.7, 0.7)):
            with self.subTest(x=x):
                position = world_to_track(VehicleState(x, 26.5, 0.0, 0.0), self.track)
                self.assertAlmostEqual(position.d, expected_d, places=9)
        # 線段中點的往返在彎道上也是精確的（頂點處的偏移會落在相鄰線段的夾角內）。
        lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        starts = np.concatenate(([0.0], np.cumsum(lengths)))
        for index in range(0, len(points), 11):
            middle = float(starts[index] + lengths[index] / 2.0)
            for d in (-0.6, 0.6):
                with self.subTest(index=index, d=d):
                    point = track_to_world(middle, d, self.track)
                    position = world_to_track(VehicleState(*point, 0.0, 0.0), self.track)
                    self.assertAlmostEqual(position.s, middle, places=7)
                    self.assertAlmostEqual(position.d, d, places=7)

    def test_invalid_widths_are_rejected(self) -> None:
        create_track(replace(self.config, width=3.0))
        for width in (3.01, 0.0, float("nan")):
            with self.subTest(width=width), self.assertRaises(ValueError):
                create_track(replace(self.config, width=width))


class MirrorTrackTests(unittest.TestCase):
    def test_mirror_swaps_turn_direction_and_keeps_geometry(self) -> None:
        config = TrackConfig()
        track = create_track(config)
        mirrored = create_track(replace(config, mirror=True))
        np.testing.assert_array_equal(mirrored.centerline[:, 0], track.centerline[:, 0])
        np.testing.assert_array_equal(mirrored.centerline[:, 1], -track.centerline[:, 1])
        self.assertEqual(mirrored.width, track.width)
        self.assertAlmostEqual(track_length(mirrored), track_length(track), places=9)
        for s in np.arange(0.0, track_length(track), 0.7):
            with self.subTest(s=s):
                self.assertAlmostEqual(centerline_curvature(mirrored, s), -centerline_curvature(track, s), places=9)
        lengths = np.linalg.norm(np.roll(mirrored.centerline, -1, axis=0) - mirrored.centerline, axis=1)
        starts = np.concatenate(([0.0], np.cumsum(lengths)))
        for index in range(0, len(lengths), 17):
            middle = float(starts[index] + lengths[index] / 2.0)
            for d in (-0.6, 0.6):
                with self.subTest(index=index, d=d):
                    point = track_to_world(middle, d, mirrored)
                    position = world_to_track(VehicleState(*point, 0.0, 0.0), mirrored)
                    self.assertAlmostEqual(position.s, middle, places=7)
                    self.assertAlmostEqual(position.d, d, places=7)

    def test_mirror_must_be_a_bool(self) -> None:
        with self.assertRaises(TypeError):
            create_track(TrackConfig(mirror=1))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
