"""Smooth track-relative transitions converted into temporary paths."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from numpy.typing import NDArray

from core.track import Track
from core.track_geometry import TrackPosition, track_length, track_to_world_points_unchecked
from core.validation import require_positive


@dataclass(frozen=True)
class LateralManeuver:
    """A lateral transition fixed to one origin on the base track."""

    start_s: float
    start_d: float
    target_d: float
    transition_length: float

    def __post_init__(self) -> None:
        values = (
            self.start_s,
            self.start_d,
            self.target_d,
            self.transition_length,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("lateral maneuver values must be finite")
        if self.start_s < 0.0:
            raise ValueError("start_s must be non-negative")
        if self.transition_length <= 0.0:
            raise ValueError("transition_length must be positive")


@dataclass(frozen=True)
class OffsetPathConfig:
    sample_spacing: float = 0.2
    path_length: float = 18.0

    def __post_init__(self) -> None:
        require_positive(self, "sample_spacing", "path_length")


def smoothstep(xi: float) -> float:
    """Cubic transition with zero slope at both clamped endpoints."""
    if not math.isfinite(xi):
        raise ValueError("xi must be finite")
    clamped = min(max(xi, 0.0), 1.0)
    return 3.0 * clamped**2 - 2.0 * clamped**3


def lateral_offset_at_distance(
    forward_distance: float,
    d_start: float,
    d_target: float,
    transition_length: float,
) -> float:
    """Evaluate the prescribed smooth lateral profile."""
    values = (forward_distance, d_start, d_target, transition_length)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("lateral profile values must be finite")
    if forward_distance < 0.0:
        raise ValueError("forward_distance must be non-negative")
    if transition_length <= 0.0:
        raise ValueError("transition_length must be positive")
    return d_start + (d_target - d_start) * smoothstep(
        forward_distance / transition_length
    )


def wrapped_forward_distance(
    start_s: float,
    current_s: float,
    centerline_length: float,
) -> float:
    """Return forward progress from a fixed origin on a closed track."""
    values = (start_s, current_s, centerline_length)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("track distances must be finite")
    if start_s < 0.0 or current_s < 0.0:
        raise ValueError("track positions must be non-negative")
    if centerline_length <= 0.0:
        raise ValueError("centerline_length must be positive")
    return (current_s - start_s) % centerline_length


def continue_lateral_maneuver(
    maneuver: LateralManeuver, current_s: float, centerline_length: float,
) -> LateralManeuver:
    """完成橫移後保留等偏移參考線，避免繞下一圈時重新開始過渡。"""
    if maneuver.start_d == maneuver.target_d:
        return maneuver
    progress = wrapped_forward_distance(maneuver.start_s, current_s, centerline_length)
    if progress < maneuver.transition_length:
        return maneuver
    return LateralManeuver(
        current_s, maneuver.target_d, maneuver.target_d, maneuver.transition_length,
    )


def start_or_continue_maneuver(
    previous: LateralManeuver | None,
    position: TrackPosition,
    target_d: float,
    transition_length: float,
    track: Track,
) -> LateralManeuver:
    """目標相同時沿用原動作起點；目標不同時從目前位置開始新的橫移。"""
    if previous is None or previous.target_d != target_d:
        return LateralManeuver(position.s, position.d, target_d, transition_length)
    return continue_lateral_maneuver(previous, position.s, track_length(track))


def generate_offset_track(
    base_track: Track,
    current_position: TrackPosition,
    maneuver: LateralManeuver,
    config: OffsetPathConfig,
) -> Track:
    """Generate an open path from progress along a fixed lateral maneuver."""
    if not base_track.closed:
        raise ValueError("offset path generation requires a closed base track")
    base_length = track_length(base_track)
    if config.path_length >= base_length:
        raise ValueError("temporary path must be shorter than one base-track lap")
    if maneuver.transition_length >= base_length:
        raise ValueError("transition must be shorter than one base-track lap")
    if config.path_length < maneuver.transition_length:
        raise ValueError("path_length must cover the complete transition")

    progress = wrapped_forward_distance(
        maneuver.start_s,
        current_position.s,
        base_length,
    )

    distances = _sample_distances(config.path_length, config.sample_spacing)
    fraction = ((progress + distances) / maneuver.transition_length).clip(0.0, 1.0)
    offsets = maneuver.start_d + (maneuver.target_d - maneuver.start_d) * (
        3.0 * fraction**2 - 2.0 * fraction**3
    )
    # 預測時每 0.02 s 就產生一次，所以跳過已確定成立的檢查：
    # s、d 由已驗證的位置、動作與設定算出，必為有限值；基準賽道是封閉的，不需範圍檢查。
    points = track_to_world_points_unchecked(
        current_position.s + distances, offsets, base_track,
    )
    return Track.open_path_from_points(points, base_track.width)


@lru_cache(maxsize=32)
def _sample_distances(path_length: float, sample_spacing: float) -> NDArray[np.float64]:
    """臨時路徑各點距目前位置的縱向距離；同一設定每次都相同，只算一次（唯讀）。"""
    distances = np.arange(0.0, path_length, sample_spacing)
    distances = np.append(distances, path_length)
    distances.setflags(write=False)
    return distances
