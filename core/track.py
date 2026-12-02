"""Closed centerline track representation and geometry queries."""

from dataclasses import dataclass
from functools import cached_property
import math

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TrackSegments:
    """中心線各段的起點、向量、長度與累積長度；每條賽道只計算一次。"""

    starts: NDArray[np.float64]
    vectors: NDArray[np.float64]
    lengths: NDArray[np.float64]
    cumulative: NDArray[np.float64]  # 長度為段數＋1，首項為 0
    total_length: float              # np.sum(lengths)，與原本 track_length 的算法相同
    # 以下由上面的欄位逐元素算出，與各函式原本當場計算的數值逐位元相同，只是不必每次重算。
    squared_lengths: NDArray[np.float64]  # lengths * lengths
    unit_tangents: NDArray[np.float64]    # vectors / lengths
    left_normals: NDArray[np.float64]     # 切線逆時針轉 90°：(-t_y, t_x)


@dataclass(frozen=True)
class Track:
    centerline: NDArray[np.float64]
    closed: bool = True
    width: float = 2.0

    def __post_init__(self) -> None:
        points = np.asarray(self.centerline, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("centerline must have shape (N, 2)")
        minimum_points = 3 if self.closed else 2
        if len(points) < minimum_points:
            raise ValueError(f"centerline must contain at least {minimum_points} points")
        if not np.all(np.isfinite(points)):
            raise ValueError("centerline points must be finite")
        _require_distinct_neighbours(points)
        if self.closed and np.linalg.norm(points[-1] - points[0]) == 0.0:
            raise ValueError("closed centerline must not repeat its first point")
        if not math.isfinite(self.width) or self.width <= 0.0:
            raise ValueError("track width must be positive and finite")
        points = points.copy()
        points.setflags(write=False)
        object.__setattr__(self, "centerline", points)

    @classmethod
    def open_path_from_points(cls, points: NDArray[np.float64], width: float) -> "Track":
        """內部產生的開放路徑（例如每步的臨時參考路徑）專用的快速建構。

        呼叫端保證 points 是新建立、形狀 (N≥2, 2)、全為有限值的 float 陣列，width 取自已驗證的賽道。
        只保留這種輸入仍可能違反的「相鄰點不可重合」檢查；不複製，直接把 points 設為唯讀。
        """
        _require_distinct_neighbours(points)
        points.setflags(write=False)
        track = object.__new__(cls)
        object.__setattr__(track, "centerline", points)
        object.__setattr__(track, "closed", False)
        object.__setattr__(track, "width", width)
        return track

    @cached_property
    def segments(self) -> TrackSegments:
        """座標轉換共用的線段資料。centerline 唯讀，所以快取不會過期。"""
        points = self.centerline
        if self.closed:
            starts = points
            ends = np.roll(points, -1, axis=0)
        else:
            starts = points[:-1]
            ends = points[1:]
        vectors = ends - starts
        lengths = np.linalg.norm(vectors, axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
        squared_lengths = lengths * lengths
        unit_tangents = vectors / lengths[:, np.newaxis]
        left_normals = np.column_stack((-unit_tangents[:, 1], unit_tangents[:, 0]))
        for array in (vectors, lengths, cumulative, squared_lengths, unit_tangents, left_normals):
            array.setflags(write=False)
        return TrackSegments(starts, vectors, lengths, cumulative, float(np.sum(lengths)),
                             squared_lengths, unit_tangents, left_normals)

    @classmethod
    def create_oval(
        cls,
        semi_major_axis: float,
        semi_minor_axis: float,
        point_count: int,
        width: float = 2.0,
    ) -> "Track":
        """Create a true ellipse sampled uniformly by parameter angle."""
        if not math.isfinite(semi_major_axis) or semi_major_axis <= 0.0:
            raise ValueError("semi_major_axis must be positive and finite")
        if not math.isfinite(semi_minor_axis) or semi_minor_axis <= 0.0:
            raise ValueError("semi_minor_axis must be positive and finite")
        if isinstance(point_count, bool) or not isinstance(point_count, int):
            raise TypeError("point_count must be an integer")
        if point_count < 3:
            raise ValueError("point_count must be at least 3")
        angles = np.linspace(0.0, 2.0 * np.pi, point_count, endpoint=False)
        points = np.column_stack(
            (semi_major_axis * np.cos(angles), semi_minor_axis * np.sin(angles))
        )
        return cls(points, closed=True, width=width)

    def point(self, index: int) -> NDArray[np.float64]:
        return self.centerline[self._normalize_index(index)].copy()

    def nearest_point_index(self, x: float, y: float) -> int:
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("query position must be finite")
        offsets = self.centerline - np.array((x, y))
        return int(np.einsum("ij,ij->i", offsets, offsets).argmin())

    def forward_point_index(self, start_index: int, distance: float) -> int:
        """Find the first sampled point at least distance forward by arc length."""
        if not math.isfinite(distance) or distance < 0.0:
            raise ValueError("distance must be non-negative and finite")
        current = self._normalize_index(start_index)
        if distance == 0.0:
            return current

        # 自 current 起依序累加段長，取第一個累積長度 ≥ distance 的終點。
        # 原本逐段迴圈以 np.linalg.norm(單一向量) 加總；向量化的段長與它逐位元相同（測試另以舊迴圈核對），
        # cumsum 也是依序相加，所以回傳的索引與原本一致。
        count = len(self.centerline)
        if self.closed:
            lengths = self.segments.lengths   # 第 i 段：點 i → 點 (i+1) % count，最多走一圈
            ordered = np.concatenate((lengths[current:], lengths[:current]))
        else:
            ordered = np.sqrt(_squared_segment_lengths(self.centerline[current:]))
        travelled = ordered.cumsum()
        step = int(travelled.searchsorted(distance, side="left"))
        if step == len(travelled):
            # 開放路徑停在最後一點；封閉賽道走完一圈仍不足時回到起點。
            return current if self.closed else count - 1
        return (current + step + 1) % count

    def _normalize_index(self, index: int) -> int:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError("index must be an integer")
        if self.closed:
            return int(index) % len(self.centerline)
        if not 0 <= index < len(self.centerline):
            raise IndexError("track index out of range")
        return int(index)


def _squared_segment_lengths(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """相鄰點距離的平方。

    np.linalg.norm(v, axis=1) 對實數陣列就是 sqrt(add.reduce(v * v, axis=1))，
    這裡寫出同樣的運算，省去 norm 的 Python 包裝開銷，數值逐位元相同。
    """
    vectors = points[1:] - points[:-1]   # 與 np.diff(points, axis=0) 相同
    return np.add.reduce(vectors * vectors, axis=1)


def _require_distinct_neighbours(points: NDArray[np.float64]) -> None:
    # norm == 0 與平方和 == 0 等價（sqrt(s) 只在 s == 0 時為 0），不需開根號。
    if (_squared_segment_lengths(points) == 0.0).any():
        raise ValueError("adjacent centerline points must be distinct")
