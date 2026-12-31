"""用目前程式碼＋訓練時的守方設定，沿訓練資料的後車紀錄重跑守方，核對與訓練資料的前車紀錄是否相同。

    python verify_training_defender.py    close_range_20261124 測試場中的 6 場，寫入 training_defender_check.json
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json

import replay  # 先載入，會設定路徑與 main
import numpy as np

import main
from core.pure_pursuit import PurePursuitConfig, PurePursuitController
from core.vehicle_model import KinematicBicycleModel
from sim.simulated_vehicle import SimulatedVehicle
from strategy.bicycle_prediction import BicyclePredictionConfig
from strategy.defending import CostBasedDefenseStrategy
from training_data.io import load_recordings

DATA = replay.HERE.parents[2] / "data/training/close_range_20261124"
EPISODES, STEPS = 6, 1000


def run(index: int) -> dict:
    track, _, episodes = load_recordings(DATA)
    scenarios = {s["id"]: s for s in json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))["run"]["scenarios"]}
    episode = episodes[index]
    speed = next(v["target_speed"] for v in scenarios[episode.episode_id]["vehicles"] if v["vehicle_id"] == "front")
    controller = PurePursuitConfig(lookahead_distance=main.LOOKAHEAD_DISTANCE, target_speed=speed,
                                   speed_gain=main.SPEED_GAIN, max_acceleration=main.MAX_ACCELERATION,
                                   max_steering_angle=main.MODEL_CONFIG.max_steering_angle,
                                   max_deceleration=main.MAX_DECELERATION)
    config = replace(main.DEFENSE_CONFIG, **replay.TRAIN_DEFENSE)
    algorithm = CostBasedDefenseStrategy(config, "rear", BicyclePredictionConfig(
        main.MODEL_CONFIG, controller, main.OFFSET_PATH_CONFIG))
    start = episode.frames[0].observations["front"].state
    vehicle = SimulatedVehicle("front", start, KinematicBicycleModel(main.MODEL_CONFIG),
                               PurePursuitController(controller), main.VEHICLE_GEOMETRY)
    rear = [replace(f.observations["rear"], maneuver=None) for f in episode.frames]
    with replay.patch.object(replay, "HORIZON", STEPS), replay.patch.object(replay.base, "DEFENDER", "front"):
        rows = replay.shadow(algorithm, vehicle, start, None, 0, rear, track, main.OFFSET_PATH_CONFIG, config)
    actual = np.array([(f.observations["front"].track_position.d, f.observations["front"].state.velocity)
                       for f in episode.frames[:STEPS + 1]])
    gap = np.array([(f.observations["front"].track_position.s - f.observations["rear"].track_position.s)
                    for f in episode.frames])
    half = replay.base.track_length(track) / 2
    gap = (gap + half) % (2 * half) - half
    return {"episode": episode.episode_id, "steps": STEPS, "steps_alongside": int((np.abs(gap) < 0.6).sum()),
            "max_abs_d_diff_m": float(np.abs(rows[:, 1] - actual[:, 0]).max()),
            "max_abs_speed_diff": float(np.abs(rows[:, 3] - actual[:, 1]).max())}


if __name__ == "__main__":
    # 每 6 場取 1 場，涵蓋四個速度區間
    with ProcessPoolExecutor(EPISODES) as pool:
        results = list(pool.map(run, range(1, 36, 6)))
    (replay.HERE / "training_defender_check.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=1))
