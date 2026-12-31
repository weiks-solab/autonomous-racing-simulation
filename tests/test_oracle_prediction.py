"""Oracle 前車模型：與真實模擬一致、不影響真實前車、不偷看候選的未來，以及與規劃器的介面。"""

from contextlib import redirect_stdout
from dataclasses import replace
import io
import math
import unittest
from unittest.mock import patch

import numpy as np

import main
from core.pure_pursuit import PurePursuitConfig, PurePursuitController
from core.track_factory import TrackConfig, create_track
from core.track_geometry import track_tangent_angle, track_to_world
from core.vehicle_geometry import CollisionConfig, VehicleGeometry
from core.vehicle_model import KinematicBicycleModel, VehicleModelConfig
from core.vehicle_state import VehicleState
from sim.simulated_vehicle import SimulatedVehicle
from strategy.assignment import StrategyAssignment, StrategyManager
from strategy.base import StrategyDecision
from strategy.bicycle_prediction import (
    BicyclePredictionConfig, constant_offset_maneuver, predict_bicycle_trajectory,
)
from strategy.defending import DefenseConfig
from strategy.observations import create_vehicle_observation
from strategy.offset_path import OffsetPathConfig, generate_offset_track, start_or_continue_maneuver
from strategy.oracle_prediction import OracleOpponentModel, OracleOpponentSource, capture_opponent
from strategy.overtaking import OvertakingConfig
from strategy.paper_rollout_overtaking import PaperRollout, PaperRolloutOvertakingConfig, PaperRolloutOvertakingStrategy
from strategy.relative_overtaking import RelativeOvertakingConfig
from strategy.responsibility import ResponsibilityConfig

DT, STEPS = 0.02, 50
TRANSITION = 3.0
RESPONSIBILITY = ResponsibilityConfig(collision_radius=0.5, leader_soft=False, overlap_rule=True, shape="ellipse",
                                      ellipse_longitudinal=0.65, ellipse_lateral=0.45)
DEFENSE = DefenseConfig(q_block=15.0, progress_weight=2.0, smooth_weight=1.0, detection_range=6.0,
                        transition_length=2.0, decision_period=0.05, lateral_target_count=5, prediction_horizon=1.0,
                        safety_margin=0.0, deviation_weight=3.0, responsibility=RESPONSIBILITY)
TRACK = create_track(TrackConfig(name="rounded_rectangle", width=1.5, point_count=500, rectangle_length=20.0,
                                 rectangle_height=12.0, corner_radius=3.0))


class CommittedRear:
    """先走中心線；commit() 之後固定執行同一條候選，讓實際行駛等於候選軌跡。"""

    def __init__(self):
        self.plan, self.maneuver = None, None

    def update(self, vehicle, others, track, time_seconds):
        if self.plan is None:
            return StrategyDecision("centerline")
        target_d, speed_limit = self.plan
        self.maneuver = start_or_continue_maneuver(self.maneuver, vehicle.track_position, target_d, TRANSITION, track)
        return StrategyDecision("fixed", target_d=target_d, maneuver=self.maneuver, speed_limit=speed_limit)


class Scene:
    """小型模擬：每步的順序同 main.run_simulation（觀測 → 全部決策 → 臨時路徑 → 各車前進）。"""

    def __init__(self, specs, front_assignment=StrategyAssignment("defend", target_vehicle_id="rear")):
        model = VehicleModelConfig(0.33, DT, math.radians(50.0), 0.0, 30.0)
        self.path = OffsetPathConfig(0.2, 4.0)
        self.vehicles = []
        for vehicle_id, s, d, speed, target_speed in specs:
            x, y = track_to_world(s, d, TRACK)
            self.vehicles.append(SimulatedVehicle(
                vehicle_id, VehicleState(float(x), float(y), track_tangent_angle(s, TRACK), speed),
                KinematicBicycleModel(model),
                PurePursuitController(PurePursuitConfig(1.0, target_speed, 1.5, 5.0, math.radians(50.0), 5.0)),
                VehicleGeometry(0.55, 0.30, 0.12, collision=CollisionConfig(length=0.6, width=0.4))))
        self.configs = {v.vehicle_id: BicyclePredictionConfig(model, v.controller.config, self.path)
                        for v in self.vehicles}
        self.rear = CommittedRear()
        self.manager = StrategyManager(
            [v.vehicle_id for v in self.vehicles],
            {"rear": StrategyAssignment("committed"), "front": front_assignment}, OvertakingConfig(), DEFENSE,
            strategy_factories={"committed": lambda vehicle_id: self.rear}, prediction_configs=self.configs)
        self.step_index, self.maneuvers = 0, {}
        self.front_modes, self.front_targets = [], []

    @property
    def now(self):
        return self.step_index * DT

    def observations(self):
        return {v.vehicle_id: create_vehicle_observation(v.vehicle_id, v.state, v.geometry, TRACK,
                                                         self.maneuvers.get(v.vehicle_id)) for v in self.vehicles}

    def advance(self, steps):
        for _ in range(steps):
            seen = self.observations()
            decisions = self.manager.update(seen, TRACK, self.now)
            self.maneuvers = {key: value.maneuver for key, value in decisions.items() if value.maneuver is not None}
            self.front_modes.append(decisions["front"].mode)
            self.front_targets.append(decisions["front"].target_d)
            for vehicle in self.vehicles:
                maneuver = self.maneuvers.get(vehicle.vehicle_id)
                path = TRACK if maneuver is None else generate_offset_track(
                    TRACK, seen[vehicle.vehicle_id].track_position, maneuver, self.path)
                vehicle.step(path, speed_limit=decisions[vehicle.vehicle_id].speed_limit)
            self.step_index += 1

    def capture(self):
        return capture_opponent(self.manager.strategies["front"], self.observations()["front"], self.now)

    def plan(self, target_d, speed_limit=None):
        rear = self.observations()["rear"]
        maneuver = start_or_continue_maneuver(None, rear.track_position, target_d, TRANSITION, TRACK)
        return predict_bicycle_trajectory(rear, TRACK, maneuver, self.configs["rear"], 1.0, speed_limit=speed_limit)

    def oracle(self, plans, snapshot=None, others=()):
        return OracleOpponentModel(self.configs).rollouts(
            self.capture() if snapshot is None else snapshot, self.observations()["rear"], plans, TRACK, others=others)

    def states(self, vehicle_id):
        return next(v for v in self.vehicles if v.vehicle_id == vehicle_id).trajectory


def two_cars(front_s=1.6, **kwargs):
    return Scene((("rear", 0.0, 0.1, 4.6, 5.0), ("front", front_s, 0.0, 4.0, 4.0)), **kwargs)


def table(states):
    return np.array([(s.x, s.y, s.yaw, s.velocity) for s in states])


class OracleOpponentModelTests(unittest.TestCase):
    def assert_matches_simulation(self, scene, target_d, speed_limit=None, others=()):
        plan = scene.plan(target_d, speed_limit)
        rollout, = scene.oracle([(plan, 0.0)], others=others)
        start = scene.step_index
        scene.rear.plan = (target_d, speed_limit)
        scene.advance(STEPS)
        # 先確認後車真的走在候選上，再比較前車。
        np.testing.assert_allclose(table(scene.states("rear")[start:]), table(plan.states), rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(table(scene.states("front")[start:]), table(rollout.prediction.states),
                                   rtol=0.0, atol=1e-9)
        self.assertEqual(rollout.modes, tuple(scene.front_modes[start:]))
        self.assertEqual(rollout.target_ds, tuple(scene.front_targets[start:]))
        return rollout

    def test_matches_the_simulation_when_the_rear_drives_the_candidate(self):
        # 前車週期 0.05 s 實際每 3 步決策一次；起點 7、8、9 步涵蓋週期內的三種相位。
        for start, target_d, speed_limit in ((7, 0.6, None), (8, -0.6, None), (9, 0.3, 3.0)):
            with self.subTest(start=start, target_d=target_d):
                scene = two_cars()
                scene.advance(start)
                rollout = self.assert_matches_simulation(scene, target_d, speed_limit)
                self.assertGreater(max(map(abs, rollout.target_ds)), 0.0)   # 前車確實有反應

    def test_three_cars_match_when_the_third_trajectory_is_given(self):
        # 第三台車在前車的前方並排範圍內，前車的避撞責任會檢查它。
        specs = (("rear", 0.0, 0.1, 4.6, 5.0), ("front", 1.6, 0.0, 4.0, 4.0), ("third", 2.4, 0.0, 3.0, 3.0))
        scene = Scene(specs)
        scene.advance(4)
        third = scene.observations()["third"]
        # 第三台跟隨中心線：以 d=0 的等偏移線預測，與實際行駛只差路徑取樣，因此這裡直接用另一份模擬的實際軌跡。
        ahead = Scene(specs)
        ahead.advance(4)
        ahead.rear.plan = (0.6, None)
        ahead.advance(STEPS)
        path = predict_bicycle_trajectory(third, TRACK, constant_offset_maneuver(third, scene.configs["third"]),
                                          scene.configs["third"], 1.0)
        path = replace(path, states=tuple(ahead.states("third")[4:]))
        plan = scene.plan(0.6)
        without = scene.oracle([(plan, 0.0)])[0]
        rollout = self.assert_matches_simulation(scene, 0.6, others=((third, path),))
        self.assertNotEqual(without.prediction.states, rollout.prediction.states)

    def test_centerline_opponent(self):
        scene = two_cars(front_assignment=StrategyAssignment("centerline"))
        scene.advance(5)
        rollout = self.assert_matches_simulation(scene, 0.6)
        self.assertEqual(set(rollout.modes), {"centerline"})

    def test_rollouts_do_not_touch_the_real_opponent_or_each_other(self):
        scene = two_cars()
        scene.advance(8)
        real = scene.manager.strategies["front"].algorithm
        before = dict(vars(real))
        snapshot = scene.capture()
        self.assertIsNot(snapshot.algorithm, real)
        captured = dict(vars(snapshot.algorithm))
        plans = [(scene.plan(d), 0.0) for d in (-0.6, 0.0, 0.6)]
        first = scene.oracle(plans, snapshot)
        # 屬性連物件本身都沒有換過，表示真實決策器與快照都未被更新。
        for owner, saved in ((real, before), (snapshot.algorithm, captured)):
            self.assertEqual(vars(owner).keys(), saved.keys())
            self.assertTrue(all(vars(owner)[key] is value for key, value in saved.items()))
        self.assertEqual(first, scene.oracle(plans[::-1], snapshot)[::-1])
        self.assertNotEqual(first[0].prediction.states, first[2].prediction.states)
        # 推演後真實模擬繼續走，結果與沒有推演過的同一場相同。
        untouched = two_cars()
        untouched.advance(8 + 20)
        scene.advance(20)
        self.assertEqual(scene.states("front"), untouched.states("front"))

    def test_opponent_does_not_see_the_future_of_the_candidate(self):
        scene = two_cars()
        scene.advance(6)
        left, right = scene.plan(0.6), scene.plan(-0.6)
        switch = 25
        spliced = replace(left, states=left.states[:switch] + right.states[switch:])
        original, changed = scene.oracle([(left, 0.0), (spliced, 0.0)])
        # 第 25 步才看得到不同的後車狀態，最早影響第 26 個狀態。
        self.assertEqual(original.prediction.states[:switch + 1], changed.prediction.states[:switch + 1])
        self.assertEqual(original.target_ds[:switch], changed.target_ds[:switch])
        self.assertNotEqual(original.prediction.states, changed.prediction.states)

    def test_opponent_only_receives_current_observations_without_maneuver(self):
        scene = two_cars()
        scene.advance(6)
        scene.rear.plan = (0.6, None)
        scene.advance(3)
        self.assertIsNotNone(scene.observations()["rear"].maneuver)
        received = []

        class Spy(type(scene.capture().algorithm)):
            def update(self, defender, others, track, time_seconds):
                received.append(others)
                return super().update(defender, others, track, time_seconds)

        snapshot = scene.capture()
        snapshot.algorithm.__class__ = Spy
        plan = scene.plan(0.6)
        scene.oracle([(plan, 0.0)], snapshot)
        self.assertEqual([len(others) for others in received], [1] * STEPS)
        self.assertEqual([others[0].state for others in received], list(plan.states[:STEPS]))
        self.assertTrue(all(others[0].maneuver is None for others in received))

    def test_snapshot_taken_after_the_opponent_updated_gives_the_same_rollout(self):
        for start in (6, 7, 8):   # 含前車當步有決策與沒有決策
            with self.subTest(start=start):
                scene = two_cars()
                scene.advance(start)
                plans = [(scene.plan(0.6), 0.0)]
                before = scene.oracle(plans)
                scene.manager.update(scene.observations(), TRACK, scene.now)
                self.assertEqual(before[0].prediction, scene.oracle(plans)[0].prediction)

    def test_lag_reads_the_previous_plan_at_the_matching_time(self):
        scene = two_cars()
        scene.advance(6)
        previous = scene.plan(0.6)
        scene.rear.plan = (0.6, None)
        scene.advance(3)
        snapshot, shift = scene.capture(), 3
        lagged, = scene.oracle([(previous, shift * DT)], snapshot)
        # 上一步計畫剩下的部分直接對齊；末端之後由 plan_state_at 延伸，只影響最後幾步。
        aligned = replace(previous, states=previous.states[shift:] + (previous.states[-1],) * shift)
        direct, = scene.oracle([(aligned, 0.0)], snapshot)
        self.assertEqual(lagged.prediction.states[:STEPS - shift + 1], direct.prediction.states[:STEPS - shift + 1])
        self.assertEqual(len(lagged.prediction.states), STEPS + 1)

    def test_prediction_plugs_into_the_shared_and_per_candidate_planner(self):
        scene = two_cars()
        scene.advance(6)
        seen = scene.observations()
        model = OracleOpponentModel(scene.configs)
        snapshot = scene.capture()

        class OraclePaper(PaperRolloutOvertakingStrategy):
            """日後接線的最小形式：只換掉前車預測的來源，候選、成本與避撞沿用正式版。"""

            def _predict_other(self, other, track, time_seconds):
                keys = self._candidate_keys(self._vehicle, track, other, self.target_state.gap)
                self._candidate_plans = {key: self._plan_candidate(self._vehicle, track, *key) for key in keys}
                plans = [(self._candidate_plans[key][1], 0.0) for key in keys]
                if self.paper_config.rollout == "shared":
                    return model.rollouts(snapshot, self._vehicle, plans[:1], track)[0].prediction
                for key, result in zip(keys, model.rollouts(snapshot, self._vehicle, plans, track)):
                    path = result.prediction
                    self._candidate_rollouts[key] = path, PaperRollout(
                        path.times, np.array([path.progress]), np.array([path.offsets]), (-1,), ("",))
                return self._candidate_rollouts[keys[0]][0]

        relative = RelativeOvertakingConfig(candidate_offsets=(-0.6, 0.0, 0.6), transition_length=TRANSITION,
                                            prediction_horizon=1.0, safety_margin=0.0, responsibility=RESPONSIBILITY)
        for mode in ("shared", "per_candidate"):
            with self.subTest(rollout=mode):
                planner = OraclePaper(PaperRolloutOvertakingConfig(relative, mean_only=True, ellipse_sigma=0.0,
                                                                   rollout=mode),
                                      scene.configs["rear"], scene.configs)
                decision = planner.update(seen["rear"], (seen["front"],), TRACK, scene.now)
                self.assertEqual(decision.target_vehicle_id, "front")
                self.assertEqual(len(planner.last_candidates), 3)
                prediction = planner.last_target_prediction
                # 時間格點相同，避撞檢查直接沿用狀態、不內插。
                self.assertEqual(prediction.times, planner.last_candidates[0].prediction.times)
                self.assertEqual(prediction.states[0], seen["front"].state)
                self.assertEqual(len(prediction.offsets), STEPS + 1)
                if mode == "per_candidate":
                    chosen = next(c for c in planner.last_candidates if c.maneuver == decision.maneuver)
                    own = planner._candidate_rollouts[decision.target_d, chosen.speed_limit][0]
                    self.assertIs(prediction, own)

    def test_rejects_unsupported_strategies_and_partial_steps(self):
        scene = two_cars()
        with self.assertRaises(TypeError):
            capture_opponent(CommittedRear(), scene.observations()["front"], 0.0)
        with self.assertRaises(ValueError):
            OracleOpponentModel(scene.configs).rollouts(
                scene.capture(), scene.observations()["rear"], [(scene.plan(0.0), 0.0)], TRACK, horizon=0.05)


RELATIVE = RelativeOvertakingConfig(
    candidate_offsets=(-0.6, 0.0, 0.6), transition_length=TRANSITION, decision_period=0.05, prediction_horizon=1.0,
    safety_margin=0.0, responsibility=RESPONSIBILITY, hard_horizon=0.3, soft_violation_weight=300.0)
ORACLE = PaperRolloutOvertakingConfig(RELATIVE, mean_only=True, ellipse_sigma=0.0, opponent_model="oracle")


class OracleScene(Scene):
    """後車改用 opponent_model="oracle" 的 paper_rollout_overtake；order 決定策略更新的先後。"""

    def __init__(self, order=("rear", "front"), specs=(("rear", 0.0, 0.1, 4.6, 5.0), ("front", 1.6, 0.0, 4.0, 4.0))):
        super().__init__(specs)
        self.source = OracleOpponentSource(self.configs)
        self.planner = PaperRolloutOvertakingStrategy(ORACLE, self.configs["rear"], self.configs, oracle=self.source)
        self.manager = StrategyManager(
            order, {"rear": StrategyAssignment("planner"), "front": StrategyAssignment("defend", "rear")},
            OvertakingConfig(), DEFENSE, strategy_factories={"planner": lambda vehicle_id: self.planner},
            prediction_configs=self.configs, oracle=self.source)


class OraclePlannerTests(unittest.TestCase):
    def test_result_does_not_depend_on_the_update_order(self):
        first, second = OracleScene(), OracleScene(order=("front", "rear"))
        for scene in (first, second):
            scene.advance(16)
        for vehicle_id in ("rear", "front"):
            self.assertEqual(first.states(vehicle_id), second.states(vehicle_id))
        self.assertEqual(first.planner.last_target_prediction, second.planner.last_target_prediction)

    def test_all_candidates_share_the_rollout_along_the_previous_plan(self):
        scene = OracleScene()
        scene.advance(1)
        # 第一次決策沒有上一步計畫：退回定速等 d。
        self.assertIsNone(scene.planner.last_rollout)
        self.assertTrue(any("no_previous_plan" in text for text in scene.planner.decision.details))
        self.assertEqual({state.velocity for state in scene.planner.last_target_prediction.states}, {4.0})
        previous = scene.planner.previous_plan
        scene.advance(2)
        seen, snapshot = scene.observations(), scene.capture()   # 第 3 步：週期 0.05 s 的下一次決策
        expected, = OracleOpponentModel(scene.configs).rollouts(
            snapshot, seen["rear"], [(previous.prediction, scene.now - previous.time_seconds)], TRACK)
        calls = []
        real = scene.source.model.rollouts
        with patch.object(scene.source.model, "rollouts", lambda *args, **kw: calls.append(args) or real(*args, **kw)):
            scene.advance(1)
        self.assertEqual(len(calls), 1)
        self.assertGreater(len(scene.planner.last_candidates), 1)
        self.assertEqual(scene.planner.last_target_prediction, expected.prediction)
        self.assertTrue(any(text.startswith("oracle +1s") for text in scene.planner.decision.details))
        gp = scene.planner.decision.candidate_snapshot.gp_predictions[-1]
        self.assertEqual((gp.source, gp.states), ("Oracle", expected.prediction.states))

    def test_oracle_does_not_change_the_real_opponent(self):
        # 後車照同一串決策行駛、但完全不執行 Oracle：前車的真實軌跡必須相同。
        scene, decisions = OracleScene(), []
        update = scene.planner.update
        with patch.object(scene.planner, "update", lambda *args: decisions.append(update(*args)) or decisions[-1]):
            scene.advance(16)
        replayed = two_cars()
        with patch.object(replayed.rear, "update", lambda *args: decisions[replayed.step_index]):
            replayed.advance(16)
        for vehicle_id in ("rear", "front"):
            self.assertEqual(scene.states(vehicle_id), replayed.states(vehicle_id))

    def test_third_vehicle_is_observed_with_a_constant_speed_prediction(self):
        scene = OracleScene(order=("rear", "front", "third"), specs=(
            ("rear", 0.0, 0.1, 4.6, 5.0), ("front", 1.6, 0.0, 4.0, 4.0), ("third", 2.4, 0.0, 3.0, 3.0)))
        received = []
        real = scene.source.model.rollouts
        with patch.object(scene.source.model, "rollouts", lambda *args, **kw: received.append(args) or real(*args, **kw)):
            scene.advance(4)
        (observed, path), = received[0][-1]
        self.assertEqual(observed.vehicle_id, "third")
        self.assertEqual({state.velocity for state in path.states}, {observed.state.velocity})

    def test_configuration_errors_are_reported(self):
        scene = two_cars()
        build = lambda config, **kw: PaperRolloutOvertakingStrategy(  # noqa: E731
            config, scene.configs["rear"], scene.configs, **kw)
        source = OracleOpponentSource(scene.configs)
        for changes in ({"rollout": "per_candidate"}, {"opponent_model": "unknown"}):
            with self.subTest(changes), self.assertRaises(ValueError):
                replace(ORACLE, **changes)
        with self.assertRaises(ValueError):
            build(ORACLE)   # 沒有提供 Oracle 來源時不默默退回
        with self.assertRaises(ValueError):
            build(replace(ORACLE, mean_only=False, ellipse_sigma=2.0), oracle=source)
        self.assertIsNone(build(replace(ORACLE, opponent_model="gp")).oracle)
        # 快照不存在或不是當步取得時報錯。
        rear, plan = scene.observations()["rear"], scene.plan(0.6)
        with self.assertRaises(ValueError):
            source.predict("front", rear, plan, 0.0, TRACK, 0.0, 1.0)
        source.capture(scene.manager.strategies, scene.observations(), 0.0)
        self.assertEqual(set(source.snapshots), {"front"})
        with self.assertRaises(ValueError):
            source.predict("front", rear, plan, 0.0, TRACK, DT, 1.0)

    def test_main_switches_to_the_oracle_without_loading_the_gp(self):
        config = replace(main.PAPER_ROLLOUT_OVERTAKING_CONFIG, opponent_model="oracle", rollout="shared")
        assignments = {"vehicle-1": StrategyAssignment("paper_rollout_overtake"),
                       "vehicle-2": StrategyAssignment("defend", target_vehicle_id="vehicle-1")}
        for defense in (True, False):
            with self.subTest(defense=defense), \
                    patch.multiple(main, PAPER_ROLLOUT_OVERTAKING_CONFIG=config, STRATEGY_ASSIGNMENTS=assignments,
                                   VEHICLE_SPECS=main.VEHICLE_SPECS[:2], SIMULATION_SECONDS=0.2,
                                   TRACK_NAME="rounded_rectangle"), \
                    patch("main.PaperGpModel.load", side_effect=AssertionError("GP must not be loaded")), \
                    patch("main.SimulationVisualizer") as visualizer, redirect_stdout(io.StringIO()) as output:
                main.run_simulation(defense_enabled=defense)
                snapshot = visualizer.return_value.update_vehicles.call_args.kwargs["candidate_snapshots"]["vehicle-1"]
            self.assertEqual([item.source for item in snapshot.gp_predictions], ["Oracle"])
            self.assertIn("Opponent model: oracle", output.getvalue())


if __name__ == "__main__":
    unittest.main()
