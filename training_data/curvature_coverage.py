"""賽道與訓練樣本的曲率涵蓋率：分類前車前方 (κ0, κ1, κ2) 三元組，並計算一組三元組被另一組涵蓋的比例。

三元組與 paper GP 的 front_curvature_0／1／2 同定義：中心線 s、s+ζ、s+2ζ 處的有號曲率（左彎為正）。
"""

from collections import Counter
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from core.track import Track
from core.track_geometry import track_length
from strategy.interaction_features import CURVATURE_LOOKAHEAD, centerline_curvature
from strategy.interaction_gp import RANGE_TOLERANCE

STRAIGHT_THRESHOLD = 0.05             # |κ| 低於此值視為直道，1/m（半徑 >20 m）
MAGNITUDE_EDGES = (0.17, 0.4)         # |κ| 等級分界：緩（R>5.9 m）／中／急（R<2.5 m），1/m
MAGNITUDE_NAMES = ("gentle", "medium", "tight")
SHAPES = ("straight", "entry", "steady", "exit", "reversal")


def curvature_profile(
    track: Track, step: float = 0.1, zeta: float = CURVATURE_LOOKAHEAD,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """沿中心線每 step 公尺取一次 (κ(s), κ(s+ζ), κ(s+2ζ))；回傳 s 與 (N, 3) 三元組。"""
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be positive and finite")
    s = np.arange(0.0, track_length(track), step)
    triples = np.array([[centerline_curvature(track, float(value) + k * zeta) for k in range(3)]
                        for value in s], dtype=float).reshape(len(s), 3)
    return s, triples


def _signs(values: NDArray[np.float64], threshold: float) -> NDArray[np.int64]:
    return np.where(values > threshold, 1, np.where(values < -threshold, -1, 0))


def classify(triples: ArrayLike, straight: float = STRAIGHT_THRESHOLD) -> list[str]:
    """每列 (κ0, κ1, κ2) 的類別，例如 "straight"、"entry_left_medium"、"reversal"。

    - straight：三點都是直道。
    - reversal：三點中同時出現左彎與右彎（S 彎的換向處）。
    - entry：κ0 為直道、後方進入彎道；exit：κ0 在彎內、後方回到直道；steady：三點都在同向彎內。
    彎道類別附上方向與 |κ| 等級，等級取三點中 |κ| 最大者。
    """
    values = np.asarray(triples, dtype=float).reshape(-1, 3)
    signs = _signs(values, straight)
    labels = []
    for row, sign in zip(values, signs):
        if not sign.any():
            labels.append("straight")
            continue
        if (sign > 0).any() and (sign < 0).any():
            labels.append("reversal")
            continue
        if sign[0] == 0:
            shape = "entry"
        elif (sign == 0).any():
            shape = "exit"
        else:
            shape = "steady"
        side = "left" if sign.sum() > 0 else "right"
        level = MAGNITUDE_NAMES[int(np.searchsorted(MAGNITUDE_EDGES, np.abs(row).max()))]
        labels.append(f"{shape}_{side}_{level}")
    return labels


def coverage_table(labels: Iterable[str]) -> dict[str, float]:
    """各類別所佔比例，依類別名稱排序。"""
    counts = Counter(labels)
    total = sum(counts.values())
    if total == 0:
        raise ValueError("labels must not be empty")
    return {label: counts[label] / total for label in sorted(counts)}


def summary_table(labels: Iterable[str]) -> dict[str, float]:
    """粗分類比例：直道、左彎、右彎與換向，方便和整體比例對照。"""
    groups = Counter()
    labels = list(labels)
    for label in labels:
        if label in ("straight", "reversal"):
            groups[label] += 1
        else:
            groups[label.split("_")[1]] += 1
    return {name: groups[name] / len(labels) for name in ("straight", "left", "right", "reversal")}


def support_fraction(reference: ArrayLike, query: ArrayLike, radius: float = 0.05) -> float:
    """query 各列與 reference 最近一列的歐氏距離（1/m）小於等於 radius 的比例。"""
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("radius must be non-negative and finite")
    ref = np.asarray(reference, dtype=float).reshape(-1, 3)
    points = np.asarray(query, dtype=float).reshape(-1, 3)
    if len(ref) == 0 or len(points) == 0:
        raise ValueError("reference and query must not be empty")
    # 只有三維、每組數千列，分塊計算即可，不需要額外的空間索引套件。
    inside = 0
    for start in range(0, len(points), 512):
        block = points[start:start + 512]
        distances = np.linalg.norm(block[:, None, :] - ref[None, :, :], axis=2).min(axis=1)
        inside += int(np.count_nonzero(distances <= radius))
    return inside / len(points)


def box_fraction(reference: ArrayLike, query: ArrayLike) -> float:
    """query 各列三欄都落在 reference 逐欄 [min, max]（含 RANGE_TOLERANCE）內的比例，同 PaperGpModel 的逐欄範圍檢查。"""
    ref = np.asarray(reference, dtype=float).reshape(-1, 3)
    points = np.asarray(query, dtype=float).reshape(-1, 3)
    if len(ref) == 0 or len(points) == 0:
        raise ValueError("reference and query must not be empty")
    inside = np.all((points >= ref.min(axis=0) - RANGE_TOLERANCE)
                    & (points <= ref.max(axis=0) + RANGE_TOLERANCE), axis=1)
    return float(inside.mean())
