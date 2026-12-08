"""Build interchangeable tracks without depending on the simulation runtime."""

from dataclasses import dataclass
import math

import numpy as np

from core.track import Track
from core.track_loader import DEFAULT_MAP_ROOT, available_maps, find_centerline, load_centerline

BUILTIN_TRACKS = ("oval", "rounded_rectangle", "kmdkl", "coverage")  # 其他名稱都視為 map_root 下的下載圖

# Lee et al., RA-L 2024（HMCL-UNIST/OpponentPredictionWithKMDKL，MIT）racepkg/path_generator.py 的一圈：
# (長度, 帶號半徑)，正值左轉、負值右轉、None 為直線（原始碼以 r=999 近似直線）。
# 起點 (0, 0) 朝 +x，依序到 (2.3,0)、(2.3,2)、(0,2)、(−1,3)、(−3,3)、(−3,1)、(−2,0) 後回到起點；
# 第 4 段右彎形成中間的窄縫。原始寬度 1.7、一圈 8.6+3π≈18.0（皆為 scale=1 的值）。
KMDKL_SEGMENTS = (
    (2.3, None), (math.pi, 1.0), (2.3, None), (0.5 * math.pi, -1.0),
    (math.pi, 1.0), (2.0, None), (0.5 * math.pi, 1.0), (2.0, None),
)
KMDKL_STRAIGHT_SEPARATION = 2.0  # 兩條平行直線（y=0 與 y=2）的中心距，scale=1

# 曲率涵蓋賽道：供 GP 訓練資料涵蓋左右彎、四種半徑（2／3／5／8 m）、髮夾彎、兩種順序的 S 彎與 2～17 m 直道。
# 起點 (0, 0) 朝 +x、逆時針，一圈 43+5√3 m 直線加 (52/3)π m 圓弧 ≈ 106.11 m。
# 依序經過 (12,0)、(17,5)、(17,9)、(20,12)、(23,15)、(23,19+5√3)、(19,19+5√3)…；第 6、10 段直線長度由閉合條件解出。
# 非相鄰路段中心線最近 4.0 m（髮夾兩側），需大於路寬加牆厚 COVERAGE_MIN_WALL。
COVERAGE_SEGMENTS = (
    (12.0, None), (5.0 * math.pi / 2, 5.0), (4.0, None),
    (3.0 * math.pi / 2, -3.0), (3.0 * math.pi / 2, 3.0),            # S 彎：右→左
    (4.0 + 5.0 * math.sqrt(3.0), None), (2.0 * math.pi, 2.0),       # 長直道、髮夾彎
    (2.0, None), (2.0 * math.pi / 2, -2.0), (17.0, None),           # 急右彎、最長直道
    (8.0 * math.pi / 2, 8.0), (2.0, None),
    (5.0 * math.pi / 3, 5.0), (5.0 * math.pi / 3, -5.0),            # S 彎：左→右
    (2.0, None), (3.0 * math.pi / 2, 3.0),
)
COVERAGE_SECTION_SEPARATION = 4.0  # 非相鄰路段中心線的最小距離（髮夾兩側），m
COVERAGE_MIN_WALL = 1.0            # 兩路段之間至少保留的牆厚，m


@dataclass(frozen=True)
class TrackConfig:
    """All dimensions are centreline dimensions in metres, excluding road width."""

    name: str = "rounded_rectangle"
    point_count: int = 500
    width: float = 2.0
    rectangle_length: float = 20.0
    rectangle_height: float = 12.0
    corner_radius: float = 3.0
    semi_major_axis: float = 10.0
    semi_minor_axis: float = 5.0
    map_root: str = DEFAULT_MAP_ROOT
    sample_spacing: float = 0.4
    kmdkl_scale: float = 3.0  # kmdkl 專用：論文賽道整體放大倍數（彎道半徑＝scale m）
    mirror: bool = False      # True 時沿 x 軸鏡像（y 取負）：左右彎互換、改為順時針，起點與起始方向不變


def create_track(config: TrackConfig) -> Track:
    """Select a track shape while keeping the same Track interface."""
    if not isinstance(config.mirror, bool):
        raise TypeError("mirror must be a bool")
    track = _create_unmirrored(config)
    if not config.mirror:
        return track
    return Track(track.centerline * np.array((1.0, -1.0)), closed=track.closed, width=track.width)


def _create_unmirrored(config: TrackConfig) -> Track:
    if config.name == "oval":
        return Track.create_oval(
            config.semi_major_axis, config.semi_minor_axis,
            config.point_count, config.width,
        )
    if config.name == "rounded_rectangle":
        return _rounded_rectangle(config)
    if config.name == "kmdkl":
        return _kmdkl(config)
    if config.name == "coverage":
        return _coverage(config)
    try:
        path = find_centerline(config.name, config.map_root)
    except ValueError as error:
        downloaded = ", ".join(available_maps(config.map_root)) or "none"
        raise ValueError(
            f"{error}. Built-in tracks: {', '.join(BUILTIN_TRACKS)}; "
            f"downloaded tracks in {config.map_root}: {downloaded}"
        ) from error
    return load_centerline(path, config.sample_spacing)


def _rounded_rectangle(config: TrackConfig) -> Track:
    """Sample four tangent-connected straights and quarter circles by arc length.

    The track is centred on the origin and runs counterclockwise, starting
    at the left end of the bottom straight. The closing point is not repeated.
    """
    dimensions = (config.rectangle_length, config.rectangle_height,
                  config.corner_radius, config.width)
    if any(not math.isfinite(value) or value <= 0.0 for value in dimensions):
        raise ValueError("rectangle dimensions, radius and track width must be positive and finite")
    if isinstance(config.point_count, bool) or not isinstance(config.point_count, int):
        raise TypeError("point_count must be an integer")
    if config.point_count < 16:
        raise ValueError("rounded rectangle point_count must be at least 16")
    radius = config.corner_radius
    if 2.0 * radius >= min(config.rectangle_length, config.rectangle_height):
        raise ValueError("corner diameter must be smaller than both rectangle dimensions")
    if radius <= config.width / 2.0:
        raise ValueError("corner radius must exceed half the track width")

    half_length = config.rectangle_length / 2.0
    half_height = config.rectangle_height / 2.0
    a, b = half_length - radius, half_height - radius
    straight_starts = np.array(((-a, -half_height), (half_length, -b),
                                (a, half_height), (-half_length, b)))
    directions = np.array(((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)))
    corner_centres = np.array(((a, -b), (a, b), (-a, b), (-a, -b)))
    quarter_circle = math.pi * radius / 2.0
    lengths = np.array((2.0 * a, quarter_circle, 2.0 * b, quarter_circle) * 2)
    boundaries = np.concatenate(([0.0], np.cumsum(lengths)))
    distances = np.linspace(0.0, boundaries[-1], config.point_count, endpoint=False)
    points = np.empty((config.point_count, 2), dtype=float)

    for side in range(4):
        start, bend, end = boundaries[2 * side:2 * side + 3]
        straight = (distances >= start) & (distances < bend)
        points[straight] = (straight_starts[side]
                            + (distances[straight] - start)[:, np.newaxis] * directions[side])
        arc = (distances >= bend) & (distances < end)
        angles = (distances[arc] - bend) / radius + (side - 1) * math.pi / 2.0
        points[arc] = corner_centres[side] + radius * np.column_stack(
            (np.cos(angles), np.sin(angles))
        )
    return Track(points, closed=True, width=config.width)


def _kmdkl(config: TrackConfig) -> Track:
    """論文賽道依 kmdkl_scale 放大；路寬不放大，需小於兩條平行直線的中心距（保留中間的牆）。"""
    scale = config.kmdkl_scale
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("kmdkl_scale must be positive and finite")
    if not math.isfinite(config.width) or config.width <= 0.0:
        raise ValueError("track width must be positive and finite")
    # 兩條平行直線的中心距＝2×彎道半徑，所以這一項同時保證半路寬小於彎道半徑。
    if config.width >= KMDKL_STRAIGHT_SEPARATION * scale:
        raise ValueError("kmdkl track width must be smaller than the gap between its parallel straights "
                         f"({KMDKL_STRAIGHT_SEPARATION * scale:g} m at this scale)")
    segments = tuple((length * scale, None if radius is None else radius * scale)
                     for length, radius in KMDKL_SEGMENTS)
    return _segment_loop(segments, config.point_count, config.width)


def _coverage(config: TrackConfig) -> Track:
    """曲率涵蓋賽道，尺寸固定（不放大）；路寬需在最近的兩路段之間留下 COVERAGE_MIN_WALL 的牆。"""
    if not math.isfinite(config.width) or config.width <= 0.0:
        raise ValueError("track width must be positive and finite")
    # 最小半徑 2 m 的兩倍也是 4 m，所以這一項同時保證半路寬小於彎道半徑。
    limit = COVERAGE_SECTION_SEPARATION - COVERAGE_MIN_WALL
    if config.width > limit:
        raise ValueError(f"coverage track width must not exceed {limit:g} m")
    return _segment_loop(COVERAGE_SEGMENTS, config.point_count, config.width)


def _segment_loop(
    segments: tuple[tuple[float, float | None], ...], point_count: int, width: float,
) -> Track:
    """直線與圓弧首尾相切的封閉賽道，依弧長等距取 point_count 點；起點 (0, 0) 朝 +x，最後一點不重複起點。"""
    if isinstance(point_count, bool) or not isinstance(point_count, int):
        raise TypeError("point_count must be an integer")
    if point_count < 16:
        raise ValueError("segment loop point_count must be at least 16")
    # 每段起點的位置與方向。
    starts, headings = [np.zeros(2)], [0.0]
    for length, radius in segments:
        position, heading = starts[-1], headings[-1]
        if radius is None:
            end = position + length * np.array((math.cos(heading), math.sin(heading)))
            turn = 0.0
        else:
            turn = length / radius
            centre = position + radius * np.array((-math.sin(heading), math.cos(heading)))
            end = centre + radius * np.array((math.sin(heading + turn), -math.cos(heading + turn)))
        starts.append(end)
        headings.append(heading + turn)
    if np.linalg.norm(starts[-1]) > 1e-9 or abs(headings[-1] - 2.0 * math.pi) > 1e-9:
        raise ValueError("segments must close into one counterclockwise loop")

    lengths = np.array([length for length, _ in segments])
    boundaries = np.concatenate(([0.0], np.cumsum(lengths)))
    distances = np.linspace(0.0, boundaries[-1], point_count, endpoint=False)
    points = np.empty((point_count, 2), dtype=float)
    for index, (length, radius) in enumerate(segments):
        inside = (distances >= boundaries[index]) & (distances < boundaries[index + 1])
        along = distances[inside] - boundaries[index]
        position, heading = starts[index], headings[index]
        if radius is None:
            points[inside] = position + along[:, np.newaxis] * np.array((math.cos(heading), math.sin(heading)))
        else:
            centre = position + radius * np.array((-math.sin(heading), math.cos(heading)))
            angles = heading + along / radius
            points[inside] = centre + radius * np.column_stack((np.sin(angles), -np.cos(angles)))
    return Track(points, closed=True, width=width)
