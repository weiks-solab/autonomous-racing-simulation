"""以既有控制器與自行車模型預測單車，不存取模擬器或其他車的策略。

predict_bicycle_trajectory() 一次推演一條；predict_bicycle_batch() 以 NumPy 同時推演多條，算式與順序相同，
供需要大量推演的呼叫端（目前是 Oracle）使用。兩者的步數與時間格點都由 rollout_times() 決定。
"""

from dataclasses import dataclass, replace
import math
from typing import Mapping, Sequence

import numpy as np

from core.pure_pursuit import PurePursuitConfig, PurePursuitController, validate_speed_limit
from core.track import Track
from core.track_geometry import signed_longitudinal_gap, track_length, world_to_track
from core.vehicle_model import KinematicBicycleModel, VehicleModelConfig
from core.vehicle_state import ControlCommand, VehicleState
from strategy.observations import VehicleObservation
from strategy.offset_path import (
    LateralManeuver, OffsetPathConfig, continue_lateral_maneuver, generate_offset_track, sample_distances,
)

STEP_TOLERANCE = 1e-9


@dataclass(frozen=True)
class BicyclePredictionConfig:
    model: VehicleModelConfig
    controller: PurePursuitConfig
    path: OffsetPathConfig


@dataclass(frozen=True)
class BicyclePrediction:
    states: tuple[VehicleState, ...]
    progress: tuple[float, ...]
    times: tuple[float, ...]
    offsets: tuple[float, ...] = ()  # 各時間點相對中心線的 d；舊建構方式可省略。


def rollout_times(horizon: float, time_step: float) -> tuple[float, ...]:
    """0 到 horizon 的推演時間格點，每 time_step 一點；不能整除時最後一步較短，讓終點剛好落在 horizon。

    容許值吸收 0.9／0.03 = 30.000000000000004 這類浮點誤差，避免多出一個長度近 0 的步。
    """
    if not math.isfinite(horizon) or horizon <= 0.0:
        raise ValueError("prediction horizon must be positive and finite")
    count = max(1, math.ceil(horizon / time_step - STEP_TOLERANCE))
    return tuple(min(step * time_step, horizon) for step in range(count)) + (horizon,)


def predict_bicycle_trajectory(
    vehicle: VehicleObservation,
    track: Track,
    maneuver: LateralManeuver,
    config: BicyclePredictionConfig,
    horizon: float,
    constant_speed: bool = False,
    speed_limit: float | None = None,
) -> BicyclePrediction:
    """逐步追蹤路徑與速度要求。對手定速模式仍只將加速度設為零。"""
    validate_speed_limit(speed_limit)
    times = rollout_times(horizon, config.model.time_step)
    if not track.closed:
        raise ValueError("bicycle prediction requires a closed track")
    if not config.model.min_velocity <= vehicle.state.velocity <= config.model.max_velocity:
        raise ValueError("initial velocity must be within prediction model limits")
    controller = PurePursuitController(config.controller)
    model = KinematicBicycleModel(config.model)
    state = vehicle.state
    position = vehicle.track_position
    length = track_length(track)
    states, progress = [state], [0.0]
    offsets = [position.d]
    step_count = len(times) - 1
    for step in range(step_count):
        maneuver = continue_lateral_maneuver(maneuver, position.s, length)
        reference = generate_offset_track(track, position, maneuver, config.path)
        command, _ = controller.compute_command(
            state, reference, config.model.wheelbase, speed_limit=speed_limit,
        )
        if constant_speed:
            command = ControlCommand(command.steering_angle, 0.0)
        # 最後一步可較短，讓所有候選都在相同的預測終點評分。
        active_model = model
        if step == step_count - 1:
            final_step = horizon - step * config.model.time_step
            active_model = KinematicBicycleModel(replace(config.model, time_step=final_step))
        state = active_model.step(state, command)
        next_position = world_to_track(state, track)
        progress.append(progress[-1] + signed_longitudinal_gap(position, next_position, length))
        position = next_position
        offsets.append(position.d)
        states.append(state)
    return BicyclePrediction(tuple(states), tuple(progress), times, tuple(offsets))


def predict_bicycle_batch(
    vehicles: Sequence[VehicleObservation],
    track: Track,
    maneuvers: Sequence[LateralManeuver],
    config: BicyclePredictionConfig,
    horizon: float,
) -> list[BicyclePrediction]:
    """同時推演多條 (車輛狀態, 橫移)，每條與 predict_bicycle_trajectory(..., config, horizon) 相同。

    只支援巡航（沒有 constant_speed、speed_limit）。各步的運算順序比照單條版本；
    差異只可能來自 NumPy 與 math 三角函數的最後一位捨入。
    """
    if len(vehicles) != len(maneuvers):
        raise ValueError("batch prediction requires one maneuver per vehicle state")
    if not vehicles:
        return []
    times = rollout_times(horizon, config.model.time_step)
    if not track.closed:
        raise ValueError("bicycle prediction requires a closed track")
    model, controller = config.model, config.controller
    x, y, yaw, velocity = np.array(
        [(v.state.x, v.state.y, v.state.yaw, v.state.velocity) for v in vehicles], dtype=float).T.copy()
    if np.any((velocity < model.min_velocity) | (velocity > model.max_velocity)):
        raise ValueError("initial velocity must be within prediction model limits")
    start_s, start_d, target_d, transition = np.array(
        [(m.start_s, m.start_d, m.target_d, m.transition_length) for m in maneuvers], dtype=float).T.copy()
    length = track_length(track)
    # 與 generate_offset_track 相同的設定檢查，只需做一次。
    if config.path.path_length >= length or np.any(transition >= length):
        raise ValueError("temporary path and transition must be shorter than one base-track lap")
    if np.any(config.path.path_length < transition):
        raise ValueError("path_length must cover the complete transition")
    distances = sample_distances(config.path.path_length, config.path.sample_spacing)
    s = np.array([v.track_position.s for v in vehicles])
    d = np.array([v.track_position.d for v in vehicles])
    project = _TrackProjector(track)
    progress = np.zeros(len(vehicles))
    history = np.empty((len(times), 6, len(vehicles)))
    history[0] = x, y, yaw, velocity, progress, d
    for step in range(len(times) - 1):
        # 完成橫移後改為等偏移線（continue_lateral_maneuver）。
        travelled = (s - start_s) % length
        done = (start_d != target_d) & (travelled >= transition)
        start_s, start_d = np.where(done, s, start_s), np.where(done, target_d, start_d)
        travelled = np.where(done, 0.0, travelled)
        path_x, path_y = _offset_paths(track, s, travelled, distances, start_d, target_d, transition)
        look_x, look_y = _lookahead_points(path_x, path_y, x, y, controller.lookahead_distance)
        dx, dy = look_x - x, look_y - y
        alpha = (np.arctan2(dy, dx) - yaw + math.pi) % (2.0 * math.pi) - math.pi
        distance = np.hypot(dx, dy)
        steering = np.where(distance > 0.0, np.arctan2(2.0 * model.wheelbase * np.sin(alpha), distance), 0.0)
        for limit in (controller.max_steering_angle, model.max_steering_angle):
            steering = np.clip(steering, -limit, limit)
        acceleration = np.clip(controller.speed_gain * (controller.target_speed - velocity),
                               -controller.max_deceleration, controller.max_acceleration)
        # 最後一步可較短，同單條版本。
        dt = model.time_step if step < len(times) - 2 else horizon - step * model.time_step
        step_length = float(np.max(np.abs(velocity))) * dt
        x, y, yaw, velocity = (
            x + velocity * np.cos(yaw) * dt,
            y + velocity * np.sin(yaw) * dt,
            _wrap_angles(yaw + velocity / model.wheelbase * np.tan(steering) * dt),
            np.clip(velocity + acceleration * dt, model.min_velocity, model.max_velocity),
        )
        next_s, d = project(x, y, step_length)
        progress = progress + ((next_s - s + length / 2.0) % length - length / 2.0)
        s = next_s
        history[step + 1] = x, y, yaw, velocity, progress, d
    result = []
    for index in range(len(vehicles)):
        columns = history[:, :, index]
        # 起點沿用原本的狀態物件，與單條版本相同。
        states = (vehicles[index].state, *(VehicleState(*row) for row in columns[1:, :4].tolist()))
        result.append(BicyclePrediction(states, tuple(columns[:, 4].tolist()), times, tuple(columns[:, 5].tolist())))
    return result


def _wrap_angles(angles: np.ndarray) -> np.ndarray:
    inside = (angles >= -math.pi) & (angles < math.pi)
    return np.where(inside, angles, (angles + math.pi) % (2.0 * math.pi) - math.pi)


def _offset_paths(track, s, travelled, distances, start_d, target_d, transition) -> tuple[np.ndarray, np.ndarray]:
    """每條各自的臨時路徑點，形狀 (條數, 路徑點數)；同 generate_offset_track。"""
    segments = track.segments
    fraction = ((travelled[:, np.newaxis] + distances) / transition[:, np.newaxis]).clip(0.0, 1.0)
    offsets = start_d[:, np.newaxis] + (target_d - start_d)[:, np.newaxis] * (3.0 * fraction**2 - 2.0 * fraction**3)
    along = (s[:, np.newaxis] + distances) % segments.cumulative[-1]
    indices = np.clip(segments.cumulative.searchsorted(along, side="right") - 1, 0, len(segments.lengths) - 1)
    ratios = (along - segments.cumulative[indices]) / segments.lengths[indices]
    return tuple(segments.starts[indices, axis] + ratios * segments.vectors[indices, axis]
                 + offsets * segments.left_normals[indices, axis] for axis in (0, 1))


def _lookahead_points(path_x, path_y, x, y, lookahead: float) -> tuple[np.ndarray, np.ndarray]:
    """最近路徑點起，累積長度第一次達到 lookahead 的路徑點；同 PurePursuitController._find_target。"""
    rows, count = np.arange(len(x)), path_x.shape[1]
    nearest = ((path_x - x[:, np.newaxis])**2 + (path_y - y[:, np.newaxis])**2).argmin(axis=1)
    lengths = np.sqrt((path_x[:, 1:] - path_x[:, :-1])**2 + (path_y[:, 1:] - path_y[:, :-1])**2)
    # 最近點之前的線段以 0 累加，累加順序與單條版本從最近點開始完全相同。
    lengths = np.where(np.arange(count - 1) >= nearest[:, np.newaxis], lengths, 0.0)
    # 路徑不足 lookahead 時停在最後一點。
    index = np.minimum((np.cumsum(lengths, axis=1) < lookahead).sum(axis=1) + 1, count - 1)
    return path_x[rows, index], path_y[rows, index]


class _TrackProjector:
    """各點投影到最近的中心線線段，回傳 (s, d)；結果同 world_to_track（搜尋整條賽道）。

    完整搜尋一次後，各點移動不超過 r 之前，只有當時距離不超過「最近距離＋2r」的線段可能成為最近者
    （點到任一線段的距離變化不超過點的位移），其餘線段可以安全略過；累計位移超過 r 就重新完整搜尋。
    """

    RANGE = 1.0   # r，m；只影響速度，不影響結果

    def __init__(self, track: Track) -> None:
        self.segments = track.segments
        self.moved = math.inf
        self.indices: np.ndarray | None = None

    def __call__(self, x: np.ndarray, y: np.ndarray, step_length: float) -> tuple[np.ndarray, np.ndarray]:
        """step_length：距上次呼叫，任一點的最大位移。"""
        self.moved += step_length
        if self.moved > self.RANGE:
            self._select(x, y)
        ratios, offset_x, offset_y = self._offsets(x, y)
        rows = np.arange(len(x))
        # 線段依編號由小到大排列，同距離時與 world_to_track 一樣取編號最小者。
        nearest = (offset_x * offset_x + offset_y * offset_y).argmin(axis=1)
        index, segments = self.indices[rows, nearest], self.segments
        s = (segments.cumulative[index] + ratios[rows, nearest] * segments.lengths[index]) % segments.cumulative[-1]
        normals = segments.left_normals[index]
        return s, offset_x[rows, nearest] * normals[:, 0] + offset_y[rows, nearest] * normals[:, 1]

    def _select(self, x: np.ndarray, y: np.ndarray) -> None:
        count = len(self.segments.lengths)
        self._load(np.broadcast_to(np.arange(count), (len(x), count)))
        _, offset_x, offset_y = self._offsets(x, y)
        distances = np.sqrt(offset_x * offset_x + offset_y * offset_y)
        limit = distances.min(axis=1, keepdims=True) + 2.0 * self.RANGE + 1e-6
        keep = int((distances <= limit).sum(axis=1).max())
        if keep < count:
            self._load(np.sort(np.argpartition(distances, keep - 1, axis=1)[:, :keep], axis=1))
        self.moved = 0.0

    def _load(self, indices: np.ndarray) -> None:
        segments = self.segments
        self.indices = indices
        self.start_x, self.start_y = segments.starts[indices, 0], segments.starts[indices, 1]
        self.vector_x, self.vector_y = segments.vectors[indices, 0], segments.vectors[indices, 1]
        self.squared = segments.squared_lengths[indices]

    def _offsets(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        offset_x, offset_y = x[:, np.newaxis] - self.start_x, y[:, np.newaxis] - self.start_y
        ratios = ((offset_x * self.vector_x + offset_y * self.vector_y) / self.squared).clip(0.0, 1.0)
        return ratios, offset_x - ratios * self.vector_x, offset_y - ratios * self.vector_y


def prediction_config_for(
    configs: Mapping[str, BicyclePredictionConfig], vehicle_id: str,
) -> BicyclePredictionConfig:
    """取出指定車輛的模型與控制參數；缺少時明確報錯。"""
    config = configs.get(vehicle_id)
    if config is None:
        raise ValueError(f"missing prediction configuration for {vehicle_id}")
    return config


def constant_offset_maneuver(
    other: VehicleObservation, config: BicyclePredictionConfig,
) -> LateralManeuver:
    """他車的等 d 假設：沿當下 d 的等偏移線，不讀取對方的路徑或決策。

    搭配 predict_bicycle_trajectory(..., constant_speed=True) 預測定速、等 d 的他車。
    """
    position = other.track_position
    return LateralManeuver(position.s, position.d, position.d, config.path.path_length)
