"""Track-relative geometry for discretized centerlines."""

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np
from numpy.typing import NDArray

from core.track import Track
from core.vehicle_state import VehicleState


@dataclass(frozen=True)
class TrackPosition:
    """Position relative to the ordered track centerline.

    ``s`` is wrapped longitudinal distance from ``centerline[0]`` in the
    centerline index direction. ``d`` is positive to the left of that
    direction and negative to the right. ``centerline_index`` is the start
    index of the segment onto which the world position was projected.
    """

    s: float
    d: float
    centerline_index: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.s) or self.s < 0.0:
            raise ValueError("s must be non-negative and finite")
        if not math.isfinite(self.d):
            raise ValueError("d must be finite")
        if isinstance(self.centerline_index, bool) or not isinstance(
            self.centerline_index, (int, np.integer)
        ):
            raise TypeError("centerline_index must be an integer")
        if self.centerline_index < 0:
            raise ValueError("centerline_index must be non-negative")


@dataclass(frozen=True)
class RelativeTrackPosition:
    """Wrapped pairwise separation from a reference to another position."""

    longitudinal_gap: float
    lateral_gap: float

    @property
    def is_ahead(self) -> bool:
        return self.longitudinal_gap > 0.0

    @property
    def is_behind(self) -> bool:
        return self.longitudinal_gap < 0.0


class TrackBoundaryStatus(Enum):
    INSIDE = "inside"
    OUTSIDE_LEFT = "outside_left"
    OUTSIDE_RIGHT = "outside_right"


def _segments(
    track: Track,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    # 線段資料由 Track 快取；每一步預測都會呼叫，不再重算整條中心線。
    segments = track.segments
    return segments.starts, segments.vectors, segments.lengths


def track_length(track: Track) -> float:
    """Return centerline polyline length in metres."""
    return track.segments.total_length


def world_to_track(state: VehicleState, track: Track) -> TrackPosition:
    """Project a rear-axle reference point onto the nearest track segment."""
    segments = track.segments
    starts, vectors, lengths = segments.starts, segments.vectors, segments.lengths
    point = np.array((state.x, state.y), dtype=float)
    offsets = point - starts
    parameters = np.einsum("ij,ij->i", offsets, vectors) / segments.squared_lengths
    parameters = parameters.clip(0.0, 1.0)
    projections = starts + parameters[:, np.newaxis] * vectors
    differences = point - projections
    squared_distances = np.einsum("ij,ij->i", differences, differences)
    segment_index = int(squared_distances.argmin())

    cumulative_lengths = segments.cumulative
    s = float(
        cumulative_lengths[segment_index]
        + parameters[segment_index] * lengths[segment_index]
    )
    total_length = float(cumulative_lengths[-1])
    if track.closed:
        s %= total_length

    d = float(np.dot(differences[segment_index], segments.left_normals[segment_index]))
    return TrackPosition(s=s, d=d, centerline_index=segment_index)


def track_to_world(s: float, d: float, track: Track) -> NDArray[np.float64]:
    """Convert generic track-relative coordinates to an x/y world point."""
    if not math.isfinite(s) or not math.isfinite(d):
        raise ValueError("s and d must be finite")
    starts, vectors, lengths = _segments(track)
    cumulative_lengths = track.segments.cumulative
    total_length = float(cumulative_lengths[-1])
    if track.closed:
        normalized_s = s % total_length
    else:
        if not 0.0 <= s <= total_length:
            raise ValueError("s must lie within an open track")
        normalized_s = s

    segment_index = int(
        np.searchsorted(cumulative_lengths, normalized_s, side="right") - 1
    )
    segment_index = min(max(segment_index, 0), len(lengths) - 1)
    distance_on_segment = normalized_s - cumulative_lengths[segment_index]
    ratio = distance_on_segment / lengths[segment_index]
    center_point = starts[segment_index] + ratio * vectors[segment_index]
    tangent = vectors[segment_index] / lengths[segment_index]
    left_normal = np.array((-tangent[1], tangent[0]))
    return center_point + d * left_normal


def track_tangent_angle(s: float, track: Track) -> float:
    """Return the world heading of the centerline segment containing ``s``, in radians."""
    if not math.isfinite(s):
        raise ValueError("s must be finite")
    _, vectors, lengths = _segments(track)
    cumulative_lengths = track.segments.cumulative
    total_length = float(cumulative_lengths[-1])
    if track.closed:
        normalized_s = s % total_length
    else:
        if not 0.0 <= s <= total_length:
            raise ValueError("s must lie within an open track")
        normalized_s = s
    # 與 track_to_world 相同的線段查找，切線方向即 s 增加的方向。
    segment_index = int(
        np.searchsorted(cumulative_lengths, normalized_s, side="right") - 1
    )
    segment_index = min(max(segment_index, 0), len(lengths) - 1)
    vector = vectors[segment_index]
    return float(math.atan2(vector[1], vector[0]))


def track_to_world_points(
    s: NDArray[np.float64],
    d: NDArray[np.float64],
    track: Track,
) -> NDArray[np.float64]:
    """Convert a batch of track coordinates without repeating track preparation."""
    distances = np.asarray(s, dtype=float)
    offsets = np.asarray(d, dtype=float)
    if distances.ndim != 1 or offsets.shape != distances.shape:
        raise ValueError("s and d must be matching one-dimensional arrays")
    if not np.all(np.isfinite(distances)) or not np.all(np.isfinite(offsets)):
        raise ValueError("s and d must be finite")
    if not track.closed and np.any((distances < 0.0) | (distances > track.segments.cumulative[-1])):
        raise ValueError("s must lie within an open track")
    return track_to_world_points_unchecked(distances, offsets, track)


def track_to_world_points_unchecked(
    s: NDArray[np.float64],
    d: NDArray[np.float64],
    track: Track,
) -> NDArray[np.float64]:
    """track_to_world_points 去掉輸入檢查的版本，數值完全相同。

    只給已確定輸入合法的內部呼叫使用：s、d 為相同長度的一維有限 float 陣列；開放賽道時 s 在範圍內。
    """
    segments = track.segments
    cumulative = segments.cumulative
    distances = s % cumulative[-1] if track.closed else s
    indices = cumulative.searchsorted(distances, side="right") - 1
    indices = np.minimum(np.maximum(indices, 0), len(segments.lengths) - 1)   # 整數索引，與 clip 相同
    ratios = (distances - cumulative[indices]) / segments.lengths[indices]
    return (segments.starts[indices] + ratios[:, np.newaxis] * segments.vectors[indices]
            + d[:, np.newaxis] * segments.left_normals[indices])


def signed_longitudinal_gap(
    reference: TrackPosition,
    other: TrackPosition,
    centerline_length: float,
) -> float:
    """Return the shortest wrapped gap from reference to other.

    The result lies in ``[-L/2, L/2)``. Positive means ``other`` is ahead in
    the centerline direction. Exactly half a lap is inherently ambiguous and
    maps to ``-L/2`` by this interval convention.
    """
    if not math.isfinite(centerline_length) or centerline_length <= 0.0:
        raise ValueError("centerline_length must be positive and finite")
    half_length = centerline_length / 2.0
    return (other.s - reference.s + half_length) % centerline_length - half_length


def relative_track_position(
    reference: TrackPosition,
    other: TrackPosition,
    centerline_length: float,
) -> RelativeTrackPosition:
    """Compare any two track positions without assigning vehicle roles."""
    return RelativeTrackPosition(
        longitudinal_gap=signed_longitudinal_gap(
            reference, other, centerline_length
        ),
        lateral_gap=other.d - reference.d,
    )


def classify_reference_point_boundary(
    position: TrackPosition,
    track: Track,
) -> TrackBoundaryStatus:
    """Classify only the state reference point, not the whole vehicle body."""
    half_width = track.width / 2.0
    if position.d > half_width:
        return TrackBoundaryStatus.OUTSIDE_LEFT
    if position.d < -half_width:
        return TrackBoundaryStatus.OUTSIDE_RIGHT
    return TrackBoundaryStatus.INSIDE


def track_boundaries(
    track: Track,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Generate sampled left and right boundaries at the configured width."""
    _, vectors, lengths = _segments(track)
    unit_tangents = vectors / lengths[:, np.newaxis]
    if track.closed:
        incoming = np.roll(unit_tangents, 1, axis=0)
        outgoing = unit_tangents
    else:
        incoming = np.vstack((unit_tangents[0], unit_tangents))
        outgoing = np.vstack((unit_tangents, unit_tangents[-1]))

    vertex_tangents = incoming + outgoing
    tangent_norms = np.linalg.norm(vertex_tangents, axis=1)
    degenerate = tangent_norms < 1e-12
    vertex_tangents[degenerate] = outgoing[degenerate]
    tangent_norms[degenerate] = 1.0
    vertex_tangents /= tangent_norms[:, np.newaxis]
    left_normals = np.column_stack(
        (-vertex_tangents[:, 1], vertex_tangents[:, 0])
    )
    offset = left_normals * (track.width / 2.0)
    return track.centerline + offset, track.centerline - offset
