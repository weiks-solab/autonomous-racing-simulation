"""GP 訓練資料（三份 metadata.json）與目前 main.py 的設定逐欄比對，寫入 settings_diff.json。"""

from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402

import main  # noqa: E402

SOURCES = ("close_range_20261124", "history_gp_20261124", "history_speed06_20261124")


def flat(value, prefix=""):
    if isinstance(value, dict):
        return {k2: v2 for k, v in value.items() for k2, v2 in flat(v, f"{prefix}{k}.").items()}
    return {prefix[:-1]: list(value) if isinstance(value, tuple) else value}


def compare(old: dict, new: dict) -> dict:
    a, b = flat(old), flat(new)
    return {k: {"training": a.get(k, "（當時沒有此欄位）"), "current": b.get(k, "（目前沒有此欄位）")}
            for k in sorted(set(a) | set(b)) if a.get(k, "∅") != b.get(k, "∅")}


if __name__ == "__main__":
    runs = {n: json.loads((PROJECT_ROOT / "data/training" / n / "metadata.json").read_text(encoding="utf-8"))
            for n in SOURCES}
    first = runs[SOURCES[0]]
    track = main.create_demo_track()
    configs = first["run"]["configs"]
    out = {
        "defense_config_same_in_all_sources": all(
            r["run"]["configs"]["defense_config"] == configs["defense_config"] for r in runs.values()),
        "defense": compare(configs["defense_config"], asdict(main.DEFENSE_CONFIG)),
        "vehicle_model": compare(configs["model_config"], asdict(main.MODEL_CONFIG)),
        "geometry": compare(configs["geometry"], asdict(main.VEHICLE_GEOMETRY)),
        "offset_path": compare(configs["offset_path_config"], asdict(main.OFFSET_PATH_CONFIG)),
        "controller": {k: [configs["controller_config"][k], v] for k, v in (
            ("lookahead_distance", main.LOOKAHEAD_DISTANCE), ("speed_gain", main.SPEED_GAIN),
            ("max_acceleration", main.MAX_ACCELERATION), ("max_deceleration", main.MAX_DECELERATION))},
        "track": {"centerline_identical": bool(np.array_equal(np.asarray(first["track"]["centerline"]),
                                                              np.asarray(track.centerline))),
                  "width": {"training": first["track"]["width"], "current": track.width}},
        "attacker_close_range": compare(first["run"]["attacker"]["base_config"],
                                        asdict(main.PAPER_ROLLOUT_OVERTAKING_CONFIG.relative)),
        "front_target_speed_range": {n: [round(f([v["target_speed"] for s in r["run"]["scenarios"]
                                                  for v in s["vehicles"] if v["vehicle_id"] == "front"]), 3)
                                         for f in (min, max)] for n, r in runs.items()},
        "initial_speed_zero_episodes": {n: sum(all(v["initial_speed"] == 0 for v in s["vehicles"])
                                               for s in r["run"]["scenarios"]) for n, r in runs.items()},
    }
    (HERE / "settings_diff.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
