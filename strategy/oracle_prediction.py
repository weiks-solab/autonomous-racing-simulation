"""理想的前車預測模型（Oracle）：直接執行前車真正的策略、Pure Pursuit 與自行車模型。

給定後車的一條候選軌跡，從前車當下的完整狀態（含決策器內部狀態）同步推進兩車，得到前車的反應軌跡。
與一步 GP 的推演用途相同，但沒有預測模型誤差；前提是完全知道前車的策略、參數與內部狀態，只能當理想上限。

1. capture_opponent()：規劃當下複製前車的車輛狀態、maneuver 與決策器，之後的推演都不碰真實模擬的物件。
2. OracleOpponentModel.rollouts()：每條候選各用一份決策器副本，逐步執行：
   兩車第 k 步的觀測 → 前車依自己的週期決策 → 臨時路徑 → Pure Pursuit → 自行車模型，順序同 main.run_simulation。
   前車在第 k 步只收到後車第 k 步的觀測，候選軌跡與後車的 maneuver 都不會交給決策器。
   多條候選同步推進；batch=True 時把各候選在該步需要的前車自行車推演合併批次計算，只影響計算時間。

候選的格式 (自車預測軌跡, 該軌跡上對應「現在」的時間) 與 PaperRolloutOvertakingStrategy._mean_rollouts 相同：
共用推演給一條 (上一步計畫, lag)，逐條推演給各候選 (候選軌跡, 0.0)。
輸出的 prediction 是 BicyclePrediction，可直接當作規劃器 last_other_predictions 的前車預測。

3. OracleOpponentSource：模擬中的接法。StrategyManager 在每一步、任何一台車更新之前呼叫 capture()，
   進攻策略決策時再呼叫 predict()（共用推演）或 predict_plans()（逐條推演）使用當步的快照，
   因此不受車輛更新順序影響。
"""

import copy
from dataclasses import dataclass, replace
import math
from typing import Iterable, Mapping, Sequence

from core.pure_pursuit import PurePursuitController
from core.track import Track
from core.track_geometry import signed_longitudinal_gap, track_length
from core.vehicle_model import KinematicBicycleModel
from core.vehicle_state import VehicleState
from strategy.base import VehicleStrategy
from strategy.bicycle_prediction import (
    BicyclePrediction, BicyclePredictionConfig, predict_bicycle_batch, predict_bicycle_trajectory,
    prediction_config_for, rollout_times,
)
from strategy.centerline import CenterlineStrategy
from strategy.defending import CostBasedDefenseStrategy
from strategy.observations import VehicleObservation, create_vehicle_observation
from strategy.offset_path import LateralManeuver, generate_offset_track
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
    """以前車自己的 BicyclePredictionConfig（車輛模型、控制器、臨時路徑）推演；本身不保存任何狀態。

    batch=True：所有候選同步推進，前車每次決策要做的自行車推演去掉重複後一次批次算完；
    batch=False：前車的決策器自行逐條推演。兩者的決策流程、觀測與車輛更新是同一份程式，結果相同，只差計算時間。
    """

    def __init__(self, prediction_configs: Mapping[str, BicyclePredictionConfig], batch: bool = True) -> None:
        if not isinstance(batch, bool):
            raise ValueError("OracleOpponentModel.batch must be a bool")
        self.prediction_configs = dict(prediction_configs)
        self.batch = batch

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

        步長取前車模型的 time_step，決策時機由前車自己的 decision_period 決定，horizon 可為任意正值；
        時間格點與 predict_bicycle_trajectory 相同，不能整除時最後一步較短。
        """
        config = prediction_config_for(self.prediction_configs, snapshot.observation.vehicle_id)
        times = rollout_times(horizon, config.model.time_step)
        third = tuple((other, path, 0.0) for other, path in others)
        cache = _RolloutCache(track, config) if self.batch else None
        lanes = [_Lane(snapshot, ((rear, plan, lag), *third), track, config, cache) for plan, lag in plans]
        for step in range(len(times) - 1):
            now = snapshot.time_seconds + step * config.model.time_step
            for lane in lanes:
                lane.observe(step)
            if cache is not None:
                cache.fill(lane.planned_rollouts(now) for lane in lanes)
            for lane in lanes:
                lane.advance(now, horizon - times[step] if step == len(times) - 2 else None)
        return [lane.result(times) for lane in lanes]


class _RolloutCache:
    """一步內各候選的前車決策會用到的自行車推演；相同的 (前車狀態, 橫移, 時長) 只算一次。

    沒有預先算到的組合直接改用單條推演，因此結果不依賴 planned_rollouts() 是否列得完整。
    """

    def __init__(self, track: Track, config: BicyclePredictionConfig) -> None:
        self.track, self.config = track, config
        self.results: dict[tuple, BicyclePrediction] = {}

    def fill(self, requests: Iterable[tuple[VehicleObservation, tuple[LateralManeuver, ...], float]]) -> None:
        # 時間前進後狀態就不同，上一步的結果不會再用到。
        self.results = {}
        groups: dict[float, dict[tuple, tuple[VehicleObservation, LateralManeuver]]] = {}
        for front, maneuvers, horizon in requests:
            for maneuver in maneuvers:
                groups.setdefault(horizon, {})[self._key(front, maneuver, horizon)] = front, maneuver
        for horizon, items in groups.items():
            fronts, maneuvers = zip(*items.values())
            self.results.update(zip(items, predict_bicycle_batch(
                fronts, self.track, maneuvers, self.config, horizon)))

    def __call__(
        self, front: VehicleObservation, track: Track, maneuver: LateralManeuver,
        config: BicyclePredictionConfig, horizon: float,
    ) -> BicyclePrediction:
        found = self.results.get(self._key(front, maneuver, horizon))
        if found is None or track is not self.track or config != self.config:
            return predict_bicycle_trajectory(front, track, maneuver, config, horizon)
        return found

    @staticmethod
    def _key(front: VehicleObservation, maneuver: LateralManeuver, horizon: float) -> tuple:
        # track_position 由狀態投影得到，狀態相同即相同。
        return front.state, maneuver, horizon


class _Lane:
    """一條候選的推演：前車決策器副本與目前狀態，每步依 main.run_simulation 的順序推進。"""

    def __init__(
        self,
        snapshot: OpponentSnapshot,
        observed: Sequence[tuple[VehicleObservation, BicyclePrediction, float]],
        track: Track,
        config: BicyclePredictionConfig,
        cache: _RolloutCache | None,
    ) -> None:
        self.front, self.observed, self.track, self.config = snapshot.observation, observed, track, config
        self.algorithm = _fork(snapshot.algorithm)
        if cache is not None and isinstance(self.algorithm, CostBasedDefenseStrategy):
            self.algorithm.bicycle_rollout = cache   # 只換掉副本的推演函式，真實前車與快照不受影響
        self.controller, self.model = PurePursuitController(config.controller), KinematicBicycleModel(config.model)
        self.length = track_length(track)
        self.others: tuple[VehicleObservation, ...] = ()
        self.states, self.progress = [self.front.state], [0.0]
        self.offsets = [self.front.track_position.d]
        self.modes: list[str] = []
        self.targets: list[float] = []

    def observe(self, step: int) -> None:
        dt = self.config.model.time_step
        self.others = tuple(_observe(vehicle, plan, lag, step, dt, self.track) for vehicle, plan, lag in self.observed)

    def planned_rollouts(self, now: float) -> tuple[VehicleObservation, tuple[LateralManeuver, ...], float]:
        if not isinstance(self.algorithm, CostBasedDefenseStrategy):
            return self.front, (), 0.0
        return self.front, *self.algorithm.planned_rollouts(self.front, self.others, self.track, now)

    def advance(self, now: float, last_step: float | None) -> None:
        """last_step 不為 None 時是最後一步的長度（可能短於 time_step）。"""
        front, config = self.front, self.config
        decision = self.algorithm.update(front, self.others, self.track, now)
        maneuver = decision.maneuver
        self.modes.append(str(getattr(decision.mode, "value", decision.mode)))
        self.targets.append(decision.target_d)
        path = self.track if maneuver is None else generate_offset_track(
            self.track, front.track_position, maneuver, config.path)
        # defend 與 centerline 都不輸出速度要求，沿用巡航目標。
        command, _ = self.controller.compute_command(front.state, path, config.model.wheelbase)
        model = self.model
        if last_step is not None and not math.isclose(
                last_step, config.model.time_step, rel_tol=0.0, abs_tol=TIME_TOLERANCE):
            model = KinematicBicycleModel(replace(config.model, time_step=last_step))
        state = model.step(front.state, command)
        self.front = create_vehicle_observation(front.vehicle_id, state, front.geometry, self.track, maneuver)
        self.progress.append(self.progress[-1] + signed_longitudinal_gap(
            front.track_position, self.front.track_position, self.length))
        self.states.append(state)
        self.offsets.append(self.front.track_position.d)

    def result(self, times: tuple[float, ...]) -> OracleRollout:
        prediction = BicyclePrediction(tuple(self.states), tuple(self.progress), times, tuple(self.offsets))
        return OracleRollout(prediction, tuple(self.modes), tuple(self.targets))


class OracleOpponentSource:
    """把模擬中各車當步更新前的快照提供給進攻策略；只讀取真實策略，不更新它們。"""

    def __init__(self, prediction_configs: Mapping[str, BicyclePredictionConfig], batch: bool = True) -> None:
        self.model = OracleOpponentModel(prediction_configs, batch)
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
        return self.predict_plans(vehicle_id, rear, [(plan, lag)], track, time_seconds, horizon, others)[0]

    def predict_plans(
        self,
        vehicle_id: str,
        rear: VehicleObservation,
        plans: Sequence[tuple[BicyclePrediction, float]],
        track: Track,
        time_seconds: float,
        horizon: float,
        others: Sequence[tuple[VehicleObservation, BicyclePrediction]] = (),
    ) -> list[OracleRollout]:
        """plans 為 [(後車軌跡, 該軌跡上對應現在的時間)]；每條各自得到前車的反應，順序相同。"""
        snapshot = self.snapshots.get(vehicle_id)
        if snapshot is None:
            raise ValueError(f"no oracle snapshot for {vehicle_id}: the opponent must be assigned defend or "
                             "centerline, and StrategyManager must be given the same oracle source")
        if snapshot.time_seconds != time_seconds:
            raise ValueError(f"stale oracle snapshot for {vehicle_id}: captured at {snapshot.time_seconds:g} s, "
                             f"used at {time_seconds:g} s")
        return self.model.rollouts(snapshot, rear, plans, track, horizon, others)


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
