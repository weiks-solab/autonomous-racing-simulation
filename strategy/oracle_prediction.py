"""理想的前車預測模型（Oracle）：直接執行前車真正的策略、Pure Pursuit 與自行車模型。

給定後車的一條候選軌跡，從前車當下的完整狀態（含決策器內部狀態）同步推進兩車，得到前車的反應軌跡。
與一步 GP 的推演用途相同，但沒有預測模型誤差；前提是完全知道前車的策略、參數與內部狀態，只能當理想上限。

1. capture_opponent()：規劃當下複製前車的車輛狀態、maneuver 與決策器，之後的推演都不碰真實模擬的物件。
2. OracleOpponentModel.rollouts()：每條候選各用一份決策器副本，逐步執行：
   兩車第 k 步的觀測 → 前車依自己的週期決策 → 臨時路徑 → Pure Pursuit → 自行車模型，順序同 main.run_simulation。
   前車在第 k 步只收到後車第 k 步的觀測，候選軌跡與後車的 maneuver 都不會交給決策器。

候選的格式 (自車預測軌跡, 該軌跡上對應「現在」的時間) 與 PaperRolloutOvertakingStrategy._mean_rollouts 相同：
共用推演給一條 (上一步計畫, lag)，逐條推演給各候選 (候選軌跡, 0.0)。
輸出的 prediction 是 BicyclePrediction，可直接當作規劃器 last_other_predictions 的前車預測。

3. OracleOpponentSource：模擬中的接法。StrategyManager 在每一步、任何一台車更新之前呼叫 capture()，
   進攻策略決策時再呼叫 predict() 使用當步的快照，因此不受車輛更新順序影響。
"""

import copy
from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from core.pure_pursuit import PurePursuitController
from core.track import Track
from core.track_geometry import signed_longitudinal_gap, track_length
from core.vehicle_model import KinematicBicycleModel
from core.vehicle_state import VehicleState
from strategy.base import VehicleStrategy
from strategy.bicycle_prediction import BicyclePrediction, BicyclePredictionConfig, prediction_config_for
from strategy.centerline import CenterlineStrategy
from strategy.defending import CostBasedDefenseStrategy
from strategy.observations import VehicleObservation, create_vehicle_observation
from strategy.offset_path import generate_offset_track
from strategy.rollout_overtaking import plan_state_at

TIME_TOLERANCE = 1e-9
OpponentAlgorithm = CostBasedDefenseStrategy | CenterlineStrategy


@dataclass(frozen=True)
class OpponentSnapshot:
    """前車在 time_seconds 的完整狀態。algorithm 是私有副本，推演時會再各複製一份，不會被更新。

    observation.maneuver 是前車目前正在執行的橫移；上次決策與上次決策時間都在 algorithm 內。
    """

    observation: VehicleObservation
    algorithm: OpponentAlgorithm
    time_seconds: float


@dataclass(frozen=True)
class OracleRollout:
    """一條候選的推演結果。

    prediction 含起點共 N+1 個狀態；modes、target_ds 是第 0～N−1 步執行的決策（非決策步沿用上一次）。
    """

    prediction: BicyclePrediction
    modes: tuple[str, ...]
    target_ds: tuple[float, ...]


def capture_opponent(
    strategy: VehicleStrategy, observation: VehicleObservation, time_seconds: float,
) -> OpponentSnapshot:
    """複製前車當下的狀態。strategy 是模擬中正在使用的策略物件，此函式只讀取、不更新。

    同一步內，前車更新前或更新後取得的快照會推出相同的結果：更新後的快照在第 0 步未滿決策週期，直接沿用剛做的決策。
    """
    # DefendingStrategy 的外層只轉換輸出格式，內層 algorithm 才是決策器；
    # 只淺複製外層會共用內層，推演時就會改到真實前車。
    algorithm = _algorithm_of(strategy)
    if algorithm is None:
        # 其他策略可能有就地修改的狀態（歷史、亂數），未確認能安全複製前不支援。
        raise TypeError(f"oracle prediction supports defend and centerline opponents only "
                        f"(got {type(strategy).__name__})")
    return OpponentSnapshot(observation, _fork(algorithm), time_seconds)


def _algorithm_of(strategy: VehicleStrategy) -> OpponentAlgorithm | None:
    """取出可安全淺複製的決策器；不支援的策略回傳 None。"""
    algorithm = getattr(strategy, "algorithm", strategy)
    return algorithm if isinstance(algorithm, (CostBasedDefenseStrategy, CenterlineStrategy)) else None


def _fork(algorithm: OpponentAlgorithm) -> OpponentAlgorithm:
    # 屬性都是不可變物件，更新時整個換掉而不就地修改，所以淺複製就互相獨立。
    return copy.copy(algorithm)


class OracleOpponentModel:
    """以前車自己的 BicyclePredictionConfig（車輛模型、控制器、臨時路徑）推演；本身不保存任何狀態。"""

    def __init__(self, prediction_configs: Mapping[str, BicyclePredictionConfig]) -> None:
        self.prediction_configs = dict(prediction_configs)

    def rollouts(
        self,
        snapshot: OpponentSnapshot,
        rear: VehicleObservation,
        plans: Sequence[tuple[BicyclePrediction, float]],
        track: Track,
        horizon: float = 1.0,
        others: Sequence[tuple[VehicleObservation, BicyclePrediction]] = (),
    ) -> list[OracleRollout]:
        """plans 的每條後車軌跡各推演一次，彼此獨立。

        rear 是後車當下的觀測（第 0 步使用）。others 是第三台以上的車：(當下的觀測, 從現在起算的預測軌跡)，
        前車同樣逐步觀察它們。
        """
        return [self._rollout(snapshot, ((rear, plan, lag), *((other, path, 0.0) for other, path in others)),
                              track, horizon)
                for plan, lag in plans]

    def _rollout(
        self,
        snapshot: OpponentSnapshot,
        observed: Sequence[tuple[VehicleObservation, BicyclePrediction, float]],
        track: Track,
        horizon: float,
    ) -> OracleRollout:
        start = snapshot.observation
        config = prediction_config_for(self.prediction_configs, start.vehicle_id)
        dt = config.model.time_step
        count = round(horizon / dt)
        if count < 1 or not math.isclose(count * dt, horizon, rel_tol=0.0, abs_tol=TIME_TOLERANCE):
            raise ValueError(f"oracle horizon must be a whole number of simulation steps ({dt:g} s)")
        controller, model = PurePursuitController(config.controller), KinematicBicycleModel(config.model)
        algorithm = _fork(snapshot.algorithm)
        length = track_length(track)

        front = start
        states, progress, times = [start.state], [0.0], [0.0]
        offsets = [start.track_position.d]
        modes, targets = [], []
        for step in range(count):
            others = tuple(_observe(vehicle, plan, lag, step, dt, track) for vehicle, plan, lag in observed)
            decision = algorithm.update(front, others, track, snapshot.time_seconds + step * dt)
            maneuver = decision.maneuver
            modes.append(str(getattr(decision.mode, "value", decision.mode)))
            targets.append(decision.target_d)
            path = track if maneuver is None else generate_offset_track(
                track, front.track_position, maneuver, config.path)
            # defend 與 centerline 都不輸出速度要求，沿用巡航目標。
            command, _ = controller.compute_command(states[-1], path, config.model.wheelbase)
            state = model.step(states[-1], command)
            following = create_vehicle_observation(start.vehicle_id, state, start.geometry, track, maneuver)
            progress.append(progress[-1] + signed_longitudinal_gap(
                front.track_position, following.track_position, length))
            front = following
            states.append(state)
            offsets.append(front.track_position.d)
            # 與 predict_bicycle_trajectory 相同的時間格點，規劃器比對兩車狀態時不需要內插。
            times.append(min((step + 1) * dt, horizon))
        return OracleRollout(BicyclePrediction(tuple(states), tuple(progress), tuple(times), tuple(offsets)),
                             tuple(modes), tuple(targets))


class OracleOpponentSource:
    """把模擬中各車當步更新前的快照提供給進攻策略；只讀取真實策略，不更新它們。"""

    def __init__(self, prediction_configs: Mapping[str, BicyclePredictionConfig]) -> None:
        self.model = OracleOpponentModel(prediction_configs)
        self.snapshots: dict[str, OpponentSnapshot] = {}

    def capture(
        self, strategies: Mapping[str, VehicleStrategy], observations: Mapping[str, VehicleObservation],
        time_seconds: float,
    ) -> None:
        """換上這一步的快照；不支援的車（例如進攻車）略過，真的被拿來預測時才報錯。"""
        self.snapshots = {
            vehicle_id: capture_opponent(strategy, observations[vehicle_id], time_seconds)
            for vehicle_id, strategy in strategies.items() if _algorithm_of(strategy) is not None
        }

    def predict(
        self,
        vehicle_id: str,
        rear: VehicleObservation,
        plan: BicyclePrediction,
        lag: float,
        track: Track,
        time_seconds: float,
        horizon: float,
        others: Sequence[tuple[VehicleObservation, BicyclePrediction]] = (),
    ) -> OracleRollout:
        """後車沿 plan（lag 為該軌跡上對應現在的時間）行駛時，指定前車的反應。"""
        snapshot = self.snapshots.get(vehicle_id)
        if snapshot is None:
            raise ValueError(f"no oracle snapshot for {vehicle_id}: the opponent must be assigned defend or "
                             "centerline, and StrategyManager must be given the same oracle source")
        if snapshot.time_seconds != time_seconds:
            raise ValueError(f"stale oracle snapshot for {vehicle_id}: captured at {snapshot.time_seconds:g} s, "
                             f"used at {time_seconds:g} s")
        return self.model.rollouts(snapshot, rear, [(plan, lag)], track, horizon, others)[0]


def _observe(
    vehicle: VehicleObservation, plan: BicyclePrediction, lag: float, step: int, dt: float, track: Track,
) -> VehicleObservation:
    """前車在第 step 步看到的其他車：第 0 步是實際觀測，之後取軌跡在該時刻的狀態；不含 maneuver。"""
    state = vehicle.state if step == 0 else _state_at(plan, lag + step * dt, dt, track)
    return create_vehicle_observation(vehicle.vehicle_id, state, vehicle.geometry, track)


def _state_at(plan: BicyclePrediction, time: float, dt: float, track: Track) -> VehicleState:
    """時間落在軌跡格點上時直接取該狀態；否則內插，超過末端時沿賽道以末端速度延伸。"""
    index = round(time / dt)
    if 0 <= index < len(plan.times) and abs(plan.times[index] - time) <= TIME_TOLERANCE:
        return plan.states[index]
    return plan_state_at(plan, time, track)
