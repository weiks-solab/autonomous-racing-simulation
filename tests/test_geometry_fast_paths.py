"""幾何熱點加速後的逐位元核對：以修改前的實作（照抄）為基準，結果必須完全相同。"""

import math
import unittest

import numpy as np

from core.track import Track
from core.track_geometry import (
    TrackPosition,
    track_length,
    track_to_world_points,
    track_to_world_points_unchecked,
    world_to_track,
)
from core.vehicle_state import VehicleState
from strategy.offset_path import LateralManeuver, OffsetPathConfig, generate_offset_track


# ---- 修改前的實作，只供比對 ----

def old_forward_point_index(track: Track, start_index: int, distance: float) -> int:
    current = track._normalize_index(start_index)
    if distance == 0.0:
        return current
    travelled = 0.0
    maximum_segments = len(track.centerline) if track.closed else len(track.centerline) - 1
    for _ in range(maximum_segments):
        next_index = current + 1
        if next_index == len(track.centerline):
            if not track.closed:
                return current
            next_index = 0
        travelled += float(np.linalg.norm(track.centerline[next_index] - track.centerline[current]))
        current = next_index
        if travelled >= distance:
            return current
    return current


def old_track_to_world_points(s, d, track: Track):
    distances = np.asarray(s, dtype=float)
    offsets = np.asarray(d, dtype=float)
    segments = track.segments
    starts, vectors, lengths = segments.starts, segments.vectors, segments.lengths
    cumulative = segments.cumulative
    if track.closed:
        distances = distances % cumulative[-1]
    indices = np.searchsorted(cumulative, distances, side="right") - 1
    indices = np.clip(indices, 0, len(lengths) - 1)
    ratios = (distances - cumulative[indices]) / lengths[indices]
    tangents = vectors[indices] / lengths[indices, np.newaxis]
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    return (starts[indices] + ratios[:, np.newaxis] * vectors[indices]
            + offsets[:, np.newaxis] * normals)


def old_world_to_track(state: VehicleState, track: Track) -> TrackPosition:
    segments = track.segments
    starts, vectors, lengths = segments.starts, segments.vectors, segments.lengths
    point = np.array((state.x, state.y), dtype=float)
    offsets = point - starts
    parameters = np.einsum("ij,ij->i", offsets, vectors) / (lengths * lengths)
    parameters = np.clip(parameters, 0.0, 1.0)
    projections = starts + parameters[:, np.newaxis] * vectors
    differences = point - projections
    squared_distances = np.einsum("ij,ij->i", differences, differences)
    segment_index = int(np.argmin(squared_distances))
    cumulative_lengths = segments.cumulative
    s = float(cumulative_lengths[segment_index] + parameters[segment_index] * lengths[segment_index])
    if track.closed:
        s %= float(cumulative_lengths[-1])
    tangent = vectors[segment_index] / lengths[segment_index]
    left_normal = np.array((-tangent[1], tangent[0]))
    d = float(np.dot(differences[segment_index], left_normal))
    return TrackPosition(s=s, d=d, centerline_index=segment_index)


def old_generate_offset_points(base_track, current_position, maneuver, config):
    base_length = track_length(base_track)
    progress = (current_position.s - maneuver.start_s) % base_length
    distances = np.arange(0.0, config.path_length, config.sample_spacing)
    distances = np.append(distances, config.path_length)
    fraction = np.clip((progress + distances) / maneuver.transition_length, 0.0, 1.0)
    offsets = maneuver.start_d + (maneuver.target_d - maneuver.start_d) * (
        3.0 * fraction**2 - 2.0 * fraction**3)
    return old_track_to_world_points(current_position.s + distances, offsets, base_track)


def random_closed_track(rng: np.random.Generator, count: int) -> Track:
    """不規則半徑的封閉曲線，相鄰點間距不均。"""
    angles = np.sort(rng.uniform(0.0, 2.0 * math.pi, count))
    radius = 10.0 + rng.uniform(-2.0, 2.0, count)
    return Track(np.column_stack((radius * np.cos(angles) * 1.7, radius * np.sin(angles))), width=2.0)


class GeometryFastPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(20261202)
        self.tracks = [random_closed_track(self.rng, n) for n in (5, 40, 300)]
        self.tracks.append(Track.create_oval(12.0, 6.0, 500))

    def test_forward_point_index_matches_segment_loop(self) -> None:
        for track in self.tracks:
            open_track = Track(track.centerline[: len(track.centerline) // 2 + 2], closed=False)
            for candidate in (track, open_track):
                total = track_length(candidate)
                count = len(candidate.centerline)
                for _ in range(300):
                    start = int(self.rng.integers(0, count))
                    distance = float(self.rng.choice((0.0, self.rng.uniform(0.0, 1.3 * total))))
                    self.assertEqual(candidate.forward_point_index(start, distance),
                                     old_forward_point_index(candidate, start, distance))
                # 剛好等於累積長度、超過一圈、最後一點
                self.assertEqual(candidate.forward_point_index(count - 1, 1.0),
                                 old_forward_point_index(candidate, count - 1, 1.0))
                exact = float(np.linalg.norm(candidate.centerline[1] - candidate.centerline[0]))
                self.assertEqual(candidate.forward_point_index(0, exact),
                                 old_forward_point_index(candidate, 0, exact))
                self.assertEqual(candidate.forward_point_index(0, 2.0 * total),
                                 old_forward_point_index(candidate, 0, 2.0 * total))

    def test_world_to_track_is_bitwise_identical(self) -> None:
        for track in self.tracks:
            points = self.rng.uniform(-25.0, 25.0, size=(400, 2))
            for x, y in points:
                state = VehicleState(float(x), float(y), 0.0, 1.0)
                self.assertEqual(world_to_track(state, track), old_world_to_track(state, track))

    def test_track_to_world_points_is_bitwise_identical(self) -> None:
        for track in self.tracks:
            s = self.rng.uniform(-5.0, 3.0 * track_length(track), 500)
            d = self.rng.uniform(-1.0, 1.0, 500)
            expected = old_track_to_world_points(s, d, track)
            np.testing.assert_array_equal(track_to_world_points(s, d, track), expected)
            np.testing.assert_array_equal(track_to_world_points_unchecked(s, d, track), expected)

    def test_generated_offset_path_is_bitwise_identical_and_read_only(self) -> None:
        config = OffsetPathConfig(sample_spacing=0.2, path_length=4.0)
        for track in self.tracks:
            length = track_length(track)
            for _ in range(50):
                position = TrackPosition(float(self.rng.uniform(0.0, length)),
                                         float(self.rng.uniform(-0.5, 0.5)), 0)
                maneuver = LateralManeuver(float(self.rng.uniform(0.0, length)),
                                           float(self.rng.uniform(-0.6, 0.6)),
                                           float(self.rng.uniform(-0.6, 0.6)), 3.0)
                path = generate_offset_track(track, position, maneuver, config)
                np.testing.assert_array_equal(
                    path.centerline, old_generate_offset_points(track, position, maneuver, config))
                self.assertFalse(path.closed)
                self.assertEqual(path.width, track.width)
                self.assertFalse(path.centerline.flags.writeable)

    def test_open_path_from_points_still_rejects_repeated_neighbours(self) -> None:
        points = np.array(((0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (2.0, 0.0)))
        with self.assertRaisesRegex(ValueError, "distinct"):
            Track.open_path_from_points(points, 2.0)
        with self.assertRaisesRegex(ValueError, "distinct"):
            Track(points.copy(), closed=False)

    def test_cached_segment_fields_match_on_the_fly_values(self) -> None:
        for track in self.tracks:
            segments = track.segments
            np.testing.assert_array_equal(segments.squared_lengths, segments.lengths * segments.lengths)
            tangents = segments.vectors / segments.lengths[:, np.newaxis]
            np.testing.assert_array_equal(segments.unit_tangents, tangents)
            np.testing.assert_array_equal(segments.left_normals,
                                          np.column_stack((-tangents[:, 1], tangents[:, 0])))


if __name__ == "__main__":
    unittest.main()
