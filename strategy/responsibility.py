"""避撞責任約束：依兩車相對縱向位置，決定自車要負多少避撞責任。

依使用者提供的論文截圖（Fig. 2 與其公式），對每台其他車 j、每個預測時間點 k≥1：

    g_k = ‖c_i − c_j‖² − r_col² − ℓ(Δs_k) ≥ 0,   Δs_k = s_j − s_i（對方減自車，m）
    ℓ(Δs) = 1/(1+e^b) − 1/(1+e^{aΔs+b})

- 自車在後（Δs>0）：0 ≤ ℓ ≤ 1/(1+e^b)，約束略嚴，主要由後車負責避撞。
- 並排（Δs≈0）：ℓ≈0，兩車都要保持 r_col。
- 自車在前（Δs<0）：ℓ 逐漸降到約 1/(1+e^b) − 1，約束放寬，甚至不再限制。

截圖印出的 ℓ1、ℓ2 正負號與 Fig. 2 及內文「後車負責」相反；這裡依圖與內文的語意實作。
c 是碰撞矩形中心，距離用圓形（歐氏距離），與模擬中的 SAT 矩形判定不同。

leader_soft=True 時，依決策當下的 Δs₀ 判定每一對車的角色：
- Δs₀ ≥ 0（自車在後或完全並排）：維持上述硬約束。
- Δs₀ < 0（自車在前）：不剔除，改回傳懲罰 mean_k max(0, r_col − ‖Δc_k‖)²，由策略乘上權重加入成本。

overlap_rule=True 時，依決策當下兩車中心的縱向差 Δs₀ᶜ 與碰撞框長半和 L̄ 判定：
- |Δs₀ᶜ| < L̄（縱向重疊中）：兩車都負責。
- Δs₀ᶜ ≥ L̄（對方完全在前）：自車是後車，負責。
- Δs₀ᶜ ≤ −L̄（自車完全在前，已脫離重疊）：自車不負責，只計 leader 懲罰（權重 0 即不限制）。
負責時要求 ‖Δc_k‖ ≥ r_col，不套 ℓ，避免重疊期間因預測領先而被放寬。

對方預測帶有位置不確定性（PositionUncertainty）時，圓改成橢圓（參照 Lee et al., RA-L 2024 依預測變異放大橢圓的作法）：
以對方中心為圓心，沿賽道切線的半軸 r_col+along、法向的半軸 r_col+across；
    g_k = r_col²·[(Δt_k/(r_col+along_k))² + (Δn_k/(r_col+across_k))²] − r_col² − ℓ(Δs_k)
Δt、Δn 是兩車中心差在對方位置切線、法向的分量。增量為 0 時與圓形約束相同；責任分配規則不變。

shape="ellipse" 時，基本形狀改為對方車身座標下的橢圓（縱向半軸 a、橫向半軸 b），取代半徑 r_col 的圓：
    g_k = b²·[(Δt_k/a)² + (Δn_k/b)²] − b² − ℓ(Δs_k)
Δt、Δn 是兩車中心差在對方車頭方向（預測狀態的 yaw）與其法向的分量；並排時 g≈Δn²−b²。
用來貼近碰撞框：同一條線上要相距 a，並排只需 b，不像圓形兩方向都用 r_col。
對方帶有不確定性時，軸向改用其賽道切線，半軸為 a+along、b+across。
leader 懲罰不分形狀，仍以 r_col 的圓計算。

分段檢查（hard_horizon，只用於 overlap_rule）：負責的對象只在 0 < t_k ≤ hard_horizon 硬剔除；
之後的點改算侵入 e_k = max(0, 1 − ρ_k)，ρ_k 是以避撞範圍正規化的中心距離（g_k = c²(ρ_k² − 1)，
c 為 shape="ellipse" 的 b 或圓形的 r_col）。回傳未加權的 soft_penalty = (1/N)·Σ_{t_k>hard_horizon} e_k²，
N 為 k≥1 的點數，等於 ∫e²dt / T；由策略乘上權重加入成本。

時間加權（soft_time_ratio = r，預設 1 為上式）：soft_penalty = (1/N)·Σ γ(t_k)·e_k²，越接近當下的侵入權重越大。
    τ_k = (t_k − t_first)/(t_last − t_first)，γ(t_k) = r^(−τ_k) / mean(r^(−τ))
t_first、t_last 是軟段實際的第一個與最後一個時間點，平均取整個軟段（含未侵入的點），所以 γ 的平均為 1、
首尾倍率為 r，整段都同樣侵入時總懲罰與 r=1 相同。
soft_time_normalized=False 時不除以平均：γ(t_k) = r^(1−τ_k)，最遠點維持 1、最近點為 r，只加重近期；
總懲罰因此不小於 r=1。r=1 時兩種形式都與原式相同。
"""

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from core.validation import require_finite, require_positive
from core.vehicle_geometry import VehicleGeometry
from core.vehicle_state import VehicleState
from strategy.collision_check import PredictedCollision


SHAPES = ("circle", "ellipse")


@dataclass(frozen=True)
class ResponsibilityConfig:
    collision_radius: float = 0.6  # r_col：兩車中心的最小距離，m
    slope: float = 5.0             # a：並排過渡區的斜率，1/m
    offset: float = 4.5            # b：決定過渡區位置與後車的額外留距
    leader_soft: bool = False      # True：當下在前的車改為成本懲罰，後車仍為硬約束
    overlap_rule: bool = False     # True：重疊中兩車都負責，脫離後只剩後車；不使用 a、b
    shape: str = "circle"          # "circle"：半徑 r_col；"ellipse"：對方車身座標下的橢圓
    ellipse_longitudinal: float = 0.6  # 橢圓沿對方車頭方向的半軸（中心距離），m
    ellipse_lateral: float = 0.45      # 橢圓橫向半軸（中心距離），m

    def __post_init__(self) -> None:
        if self.shape not in SHAPES:
            raise ValueError(f"ResponsibilityConfig.shape must be one of {SHAPES} (got {self.shape!r})")
        if not isinstance(self.leader_soft, bool):
            raise ValueError("leader_soft must be a bool")
        if not isinstance(self.overlap_rule, bool):
            raise ValueError("overlap_rule must be a bool")
        if self.leader_soft and self.overlap_rule:
            raise ValueError("leader_soft and overlap_rule cannot both be enabled")
        require_positive(self, "collision_radius", "slope", "ellipse_longitudinal", "ellipse_lateral")
        require_finite(self, "offset")


@dataclass(frozen=True)
class PositionUncertainty:
    """對方各檢查時間點的不確定性橢圓：賽道切線角（rad），以及沿切線、法向的半軸增量（m，已乘 k）。"""

    tangent: NDArray[np.float64]
    along: NDArray[np.float64]
    across: NDArray[np.float64]

    def __post_init__(self) -> None:
        arrays = [np.asarray(getattr(self, name), dtype=float) for name in ("tangent", "along", "across")]
        if any(array.ndim != 1 for array in arrays) or len({len(array) for array in arrays}) != 1:
            raise ValueError("uncertainty arrays must be one-dimensional with the same length")
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("uncertainty arrays must be finite")
        if np.any(arrays[1] < 0.0) or np.any(arrays[2] < 0.0):
            raise ValueError("uncertainty axis increments must be non-negative")
        for name, array in zip(("tangent", "along", "across"), arrays):
            object.__setattr__(self, name, array)


@dataclass(frozen=True)
class PairPrediction:
    """對方在自車檢查時間點上的預測狀態，與對應的 Δs（對方 s 減自車 s）。

    uncertainty 為 None 時使用半徑 r_col 的圓；否則改用依不確定性放大的橢圓。
    """

    vehicle_id: str
    geometry: VehicleGeometry
    states: tuple[VehicleState, ...]
    delta_s: NDArray[np.float64]
    uncertainty: PositionUncertainty | None = None


@dataclass(frozen=True)
class ResponsibilityResult:
    violation: PredictedCollision | None  # 後車角色的硬約束；非 None 表示剔除候選
    leader_penalty: float = 0.0           # 前車角色的未加權懲罰，m²
    soft_penalty: float = 0.0             # 分段檢查時，軟段侵入的未加權懲罰（無單位）


def _inverse_logistic(values: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """1/(1+e^x)，以 tanh 計算避免大數值溢位。"""
    return 0.5 * (1.0 - np.tanh(0.5 * np.asarray(values, dtype=float)))


def responsibility_bound(delta_s: ArrayLike, config: ResponsibilityConfig) -> NDArray[np.float64]:
    """ℓ(Δs)，單位 m²。Δs>0 表示對方在前、自車在後。"""
    values = np.asarray(delta_s, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("delta_s must be finite")
    return _inverse_logistic(config.offset) - _inverse_logistic(config.slope * values + config.offset)


def body_centers(
    states: Sequence[VehicleState], geometry: VehicleGeometry,
) -> NDArray[np.float64]:
    """後軸狀態沿車頭方向移到車身中心，與碰撞矩形使用同一個中心。"""
    values = np.array([(state.x, state.y, state.yaw) for state in states], dtype=float)
    if values.size == 0:
        return np.zeros((0, 2))
    offset = geometry.rear_axle_to_center
    return np.column_stack((
        values[:, 0] + offset * np.cos(values[:, 2]),
        values[:, 1] + offset * np.sin(values[:, 2]),
    ))


def responsibility_constraint(
    own_states: Sequence[VehicleState],
    own_geometry: VehicleGeometry,
    other: PairPrediction,
    config: ResponsibilityConfig,
    use_bound: bool = True,
) -> NDArray[np.float64]:
    """回傳每個時間點的 g_k；g_k<0 表示自車違反應負的避撞責任。use_bound=False 時 ℓ=0。"""
    delta_s = np.asarray(other.delta_s, dtype=float)
    if not len(own_states) == len(other.states) == len(delta_s):
        raise ValueError("responsibility check requires the same sample times for both vehicles")
    gaps = body_centers(own_states, own_geometry) - body_centers(other.states, other.geometry)
    if config.shape == "ellipse":
        values = shape_ellipse_clearance(gaps, other, config)
    elif other.uncertainty is None:
        distance_squared = np.sum(gaps**2, axis=1)
        values = distance_squared - config.collision_radius**2
    else:
        values = ellipse_clearance(gaps, other.uncertainty, config.collision_radius)
    return values - responsibility_bound(delta_s, config) if use_bound else values


def shape_ellipse_clearance(
    gaps: NDArray[np.float64], other: PairPrediction, config: ResponsibilityConfig,
) -> NDArray[np.float64]:
    """shape="ellipse"：b²·[(Δt/a)² + (Δn/b)²] − b²；沒有不確定性時軸向沿對方 yaw。"""
    longitudinal, lateral = config.ellipse_longitudinal, config.ellipse_lateral
    uncertainty = other.uncertainty
    if uncertainty is None:
        angles = np.array([state.yaw for state in other.states], dtype=float)
        return _scaled_ellipse(gaps, angles, longitudinal, lateral, lateral)
    if len(uncertainty.tangent) != len(gaps):
        raise ValueError("uncertainty must give one ellipse per check time")
    return _scaled_ellipse(gaps, uncertainty.tangent, longitudinal + uncertainty.along,
                           lateral + uncertainty.across, lateral)


def ellipse_clearance(
    gaps: NDArray[np.float64], uncertainty: PositionUncertainty, radius: float,
) -> NDArray[np.float64]:
    """r²·[(Δt/(r+along))² + (Δn/(r+across))²] − r²；gaps 為自車中心減對方中心（世界座標）。"""
    gaps = np.asarray(gaps, dtype=float).reshape(-1, 2)
    if len(uncertainty.tangent) != len(gaps):
        raise ValueError("uncertainty must give one ellipse per check time")
    return _scaled_ellipse(gaps, uncertainty.tangent, radius + uncertainty.along,
                           radius + uncertainty.across, radius)


def _scaled_ellipse(
    gaps: NDArray[np.float64], angles: ArrayLike, along_axes: ArrayLike, across_axes: ArrayLike,
    scale: float,
) -> NDArray[np.float64]:
    """scale²·[(Δt/along_axes)² + (Δn/across_axes)²] − scale²；Δt、Δn 為 gaps 在 angles 方向與其法向的分量。"""
    cos, sin = np.cos(angles), np.sin(angles)
    along = gaps[:, 0] * cos + gaps[:, 1] * sin
    across = -gaps[:, 0] * sin + gaps[:, 1] * cos
    normalized = (along / along_axes)**2 + (across / across_axes)**2
    return scale**2 * normalized - scale**2


def first_responsibility_violation(
    times: Sequence[float],
    own_states: Sequence[VehicleState],
    own_geometry: VehicleGeometry,
    others: Sequence[PairPrediction],
    config: ResponsibilityConfig,
    use_bound: bool = True,
) -> PredictedCollision | None:
    """依論文只檢查未來時間點 k≥1；回傳最早的違反，同時間依車輛 ID 排序。"""
    if len(times) != len(own_states):
        raise ValueError("times and own_states must have the same length")
    earliest: PredictedCollision | None = None
    for other in sorted(others, key=lambda item: item.vehicle_id):
        values = responsibility_constraint(own_states, own_geometry, other, config, use_bound)
        violated = np.flatnonzero(values[1:] < 0.0)
        if violated.size == 0:
            continue
        time = float(times[int(violated[0]) + 1])
        if earliest is None or time < earliest.time_seconds:
            earliest = PredictedCollision(other.vehicle_id, time, kind="responsibility")
    return earliest


def leader_penalty(
    own_states: Sequence[VehicleState],
    own_geometry: VehicleGeometry,
    other: PairPrediction,
    config: ResponsibilityConfig,
) -> float:
    """前車的未加權懲罰：k≥1 各點中心距離不足 r_col 的量取平方再平均，單位 m²；不分 shape 都用圓。"""
    if not len(own_states) == len(other.states) == len(other.delta_s):
        raise ValueError("responsibility check requires the same sample times for both vehicles")
    if len(own_states) < 2:
        return 0.0
    gaps = body_centers(own_states[1:], own_geometry) - body_centers(other.states[1:], other.geometry)
    shortage = np.maximum(config.collision_radius - np.linalg.norm(gaps, axis=1), 0.0)
    return float(np.mean(shortage**2))


def intrusion(values: NDArray[np.float64], config: ResponsibilityConfig) -> NDArray[np.float64]:
    """由 g_k（未套 ℓ）換算侵入 e_k = max(0, 1 − ρ_k)；ρ_k = √(1 + g_k/c²)，c 為避撞範圍的基準半軸。"""
    scale = config.ellipse_lateral if config.shape == "ellipse" else config.collision_radius
    rho = np.sqrt(np.maximum(1.0 + np.asarray(values, dtype=float) / scale**2, 0.0))
    return np.maximum(1.0 - rho, 0.0)


def soft_time_weights(times: ArrayLike, ratio: float, normalized: bool = True) -> NDArray[np.float64]:
    """軟段各時間點（遞增）的權重 γ：指數遞減、首尾倍率為 ratio。

    normalized=True 時平均為 1；False 時最遠點為 1、最近點為 ratio。
    只看傳入的實際時間，最後一步較短時也正確。沒有軟段時回傳空陣列；只有一個時間點時沒有遠近之分，權重為 1。
    """
    times = np.asarray(times, dtype=float)
    if not math.isfinite(ratio) or ratio < 1.0:
        raise ValueError(f"soft time ratio must be finite and at least 1 (got {ratio!r})")
    if times.ndim != 1 or np.any(np.diff(times) <= 0.0):
        raise ValueError("soft time weights require one-dimensional, strictly increasing times")
    if ratio == 1.0 or len(times) < 2:
        return np.ones(len(times))
    tau = (times - times[0]) / (times[-1] - times[0])
    if not normalized:
        return ratio ** (1.0 - tau)
    raw = ratio ** -tau
    return raw / raw.mean()


def staged_violation(
    times: Sequence[float],
    own_states: Sequence[VehicleState],
    own_geometry: VehicleGeometry,
    others: Sequence[PairPrediction],
    config: ResponsibilityConfig,
    hard_horizon: float,
    soft_time_ratio: float = 1.0,
    soft_time_normalized: bool = True,
) -> tuple[PredictedCollision | None, float]:
    """負責的對象：0 < t ≤ hard_horizon 違反即剔除（最早者，同時間依 ID）；之後累計侵入平方。不套 ℓ。

    soft_time_ratio 為軟段最近與最遠時間點的懲罰倍率，1 表示不分遠近；soft_time_normalized 見 soft_time_weights。
    """
    if len(times) != len(own_states):
        raise ValueError("times and own_states must have the same length")
    times = np.asarray(times, dtype=float)
    future = np.arange(len(times)) >= 1
    hard = future & (times <= hard_horizon + 1e-9)
    soft = future & ~hard
    count = int(np.sum(future))
    weights = np.zeros(len(times))
    weights[soft] = soft_time_weights(times[soft], soft_time_ratio, soft_time_normalized)
    earliest: PredictedCollision | None = None
    penalty = 0.0
    for other in sorted(others, key=lambda item: item.vehicle_id):
        values = responsibility_constraint(own_states, own_geometry, other, config, use_bound=False)
        violated = np.flatnonzero(hard & (values < 0.0))
        if violated.size:
            time = float(times[violated[0]])
            if earliest is None or time < earliest.time_seconds:
                earliest = PredictedCollision(other.vehicle_id, time, kind="responsibility")
            continue
        depth = np.where(soft, intrusion(values, config), 0.0)
        penalty += float(np.sum(weights * depth**2)) / count if count else 0.0
    return earliest, penalty


def evaluate_responsibility(
    times: Sequence[float],
    own_states: Sequence[VehicleState],
    own_geometry: VehicleGeometry,
    others: Sequence[PairPrediction],
    config: ResponsibilityConfig,
    hard_horizon: float | None = None,
    soft_time_ratio: float = 1.0,
    soft_time_normalized: bool = True,
) -> ResponsibilityResult:
    """依設定分配責任：負責的對象硬剔除，不負責的對象只計 leader 懲罰。

    hard_horizon 不為 None 時（需 overlap_rule），負責的對象只在 hard_horizon 內硬剔除，之後改計 soft_penalty；
    soft_time_ratio 與 soft_time_normalized 只影響 soft_penalty 的時間權重。
    """
    if hard_horizon is not None and not config.overlap_rule:
        raise ValueError("hard_horizon requires ResponsibilityConfig.overlap_rule=True")
    if config.overlap_rule:
        return _evaluate_overlap_rule(times, own_states, own_geometry, others, config, hard_horizon,
                                      soft_time_ratio, soft_time_normalized)
    if not config.leader_soft:
        return ResponsibilityResult(first_responsibility_violation(
            times, own_states, own_geometry, others, config,
        ))
    # Δs₀ 為決策當下的對方 s − 自車 s；負值表示自車在前。
    leading = [other for other in others if float(other.delta_s[0]) < 0.0]
    following = [other for other in others if float(other.delta_s[0]) >= 0.0]
    return ResponsibilityResult(
        first_responsibility_violation(times, own_states, own_geometry, following, config),
        sum(leader_penalty(own_states, own_geometry, other, config) for other in leading),
    )


def collision_length(geometry: VehicleGeometry) -> float:
    """碰撞框長；未另設碰撞框時用車身長。"""
    return (geometry.collision or geometry).length


def center_gap_now(own_geometry: VehicleGeometry, other: PairPrediction) -> float:
    """決策當下兩車碰撞框中心的縱向差（對方 − 自車）；delta_s 以後軸 s 計算，需補中心偏移。"""
    return (float(other.delta_s[0]) + other.geometry.rear_axle_to_center
            - own_geometry.rear_axle_to_center)


def _evaluate_overlap_rule(
    times: Sequence[float],
    own_states: Sequence[VehicleState],
    own_geometry: VehicleGeometry,
    others: Sequence[PairPrediction],
    config: ResponsibilityConfig,
    hard_horizon: float | None = None,
    soft_time_ratio: float = 1.0,
    soft_time_normalized: bool = True,
) -> ResponsibilityResult:
    """重疊中或自車在後：負責（‖Δc‖≥r_col，不套 ℓ）；自車完全在前：只計懲罰。"""
    responsible, free = [], []
    for other in others:
        half_sum = (collision_length(own_geometry) + collision_length(other.geometry)) / 2.0
        # 自車領先至少一個 L̄ 才算已脫離重疊、不再負責。
        (responsible if center_gap_now(own_geometry, other) > -half_sum else free).append(other)
    leader = sum(leader_penalty(own_states, own_geometry, other, config) for other in free)
    if hard_horizon is None:
        return ResponsibilityResult(
            first_responsibility_violation(
                times, own_states, own_geometry, responsible, config, use_bound=False,
            ),
            leader,
        )
    violation, soft = staged_violation(
        times, own_states, own_geometry, responsible, config, hard_horizon, soft_time_ratio, soft_time_normalized)
    return ResponsibilityResult(violation, leader, soft)
