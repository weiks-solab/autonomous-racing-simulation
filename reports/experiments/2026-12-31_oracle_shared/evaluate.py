"""共用推演下 Oracle、GP、定速三種前車預測的閉迴路比較（分段避撞 0.3 s、w300）。

場景為 12/02 的 20 組（seed 20261202）＋main 預設場景，各 21 s。三種策略只差前車預測，其餘設定都由 main 的正式欄位覆寫：
  oracle    paper_rollout_overtake，opponent_model="oracle"，沿上一步計畫推演一次、所有候選共用
  gp        同上，opponent_model="gp"（RBF paper_gp_v1、只用平均）
  constant  relative_overtake（定速等 d），候選、成本、分段避撞與週期同上
單場紀錄沿用 12/29 staged_generalization 的 _run，另記兩車每步狀態、車身接觸、攻方單次決策時間與預測是否啟用。

    python evaluate.py drive                 63 場＋核對用的 2 場，每場一檔寫入 runs/；已完成者跳過
    python evaluate.py check                 設定、舊結果與 Oracle 重放核對，寫入 check.json
    python evaluate.py timing                三種策略各一程序跑 main 前 12 s，寫入 timing/（電腦閒置時執行）
    python evaluate.py analyze               彙整，見 report.py
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import asdict, replace  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import time  # noqa: E402
from unittest.mock import patch  # noqa: E402

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
_spec = importlib.util.spec_from_file_location(
    "gp_defense_mismatch_replay", EXPERIMENTS / "2026-12-31_gp_defense_mismatch" / "replay.py")
replay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(replay)   # 連帶載入 12/29 gen、12/28 st、12/09 pc、12/08 dp、12/02 base 與 main
gen = replay.gen
st, pc, pcs, dp, base = gen.st, gen.pc, gen.pcs, gen.dp, gen.base

import numpy as np  # noqa: E402

import main  # noqa: E402

STRATEGIES = ("oracle", "gp", "constant")
HARD, WEIGHT = 0.3, 300.0
RUNS, TIMING = HERE / "runs", HERE / "timing"
TIMING_SECONDS = 12.0
OLD_HARD_EPISODES = ("pv-000", "pv-015")   # 定速＋全段硬剔除，與 12/08 核對


def scenarios() -> dict[str, dict]:
    track_len = base.track_length(main.create_demo_track())
    return {item["episode"]: item for item in (*base.scenarios(track_len), pc.main_scenario())}


def config_patches(name: str) -> dict:
    hard = None if name == "constant_hard" else HARD
    relative = replace(main.RELATIVE_OVERTAKING_CONFIG, hard_horizon=hard, soft_violation_weight=WEIGHT)
    paper = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
    paper = replace(paper, rollout="shared", opponent_model="oracle" if name == "oracle" else "gp",
                    relative=replace(paper.relative, hard_horizon=hard, soft_violation_weight=WEIGHT))
    return {"PAPER_GP_MODEL_PATH": gen.RBF, "RELATIVE_OVERTAKING_CONFIG": relative,
            "PAPER_ROLLOUT_OVERTAKING_CONFIG": paper}


def run_one(name: str, scenario: dict, recorded: dict | None = None) -> dict:
    """recorded 不為 None 時，攻方改為照該場紀錄輸出決策，不執行任何前車預測（核對用）。"""
    log, states, contacts = [], [], []
    detect = main.find_vehicle_collisions

    class Logged(main.StrategyManager):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if recorded is not None:
                self.oracle = None
                self.strategies[base.ATTACKER] = replay.RecordedAttacker(
                    recorded["decisions"], recorded["settings"]["attacker"]["transition_length"])
                return
            attacker = self.strategies[base.ATTACKER]
            update = attacker.update

            def timed(vehicle, others, track, time_seconds):
                started = time.perf_counter()
                decision = update(vehicle, others, track, time_seconds)
                elapsed = time.perf_counter() - started
                if attacker.last_evaluation_time == time_seconds:
                    used = getattr(attacker, "last_rollout", None) is not None
                    log.append({"ms": round(elapsed * 1000.0, 2), "model_used": used,
                                "fallback": "" if used else getattr(attacker, "last_reason", "constant")})
                return decision

            attacker.update = timed

    def collisions(vehicles):
        by_id = {vehicle.vehicle_id: vehicle for vehicle in vehicles}
        pair = by_id[base.ATTACKER], by_id[base.DEFENDER]
        states.append([value for v in pair for value in (v.state.x, v.state.y, v.state.yaw, v.state.velocity)])
        contacts.append(bool(dp.body_contact(*pair)))
        return detect(vehicles)

    patches = {**config_patches(name), "StrategyManager": Logged, "find_vehicle_collisions": collisions}
    if recorded is not None:
        patches["_load_paper_model"] = lambda *args: None
    with patch.multiple(main, **patches):
        result = gen._run("relative" if name.startswith("constant") else "paper", scenario, name)
        result["settings"]["defense"] = asdict(main.DEFENSE_CONFIG)
        result["settings"]["speeds"] = [scenario["attacker_speed"], scenario["front_speed"]]
    if recorded is None:
        if len(log) != len(result["decisions"]):
            raise RuntimeError("decision log and timing log differ in length")
        for decision, extra in zip(result["decisions"], log):
            decision.update(extra)
    result.update(states=states, body=contacts)
    return result


# ---------- 執行 ----------

def path_of(name: str, episode: str) -> Path:
    return RUNS / name / f"{episode}.json"


def load(name: str) -> dict[str, dict]:
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted((RUNS / name).glob("*.json"))}


def _save(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, default=str), encoding="utf-8")
    temporary.replace(path)


def task(name: str, episode: str) -> tuple[str, str, float]:
    result = run_one(name, scenarios()[episode])
    _save(path_of(name, episode), result)
    return name, episode, result["wall_seconds"]


def drive(gp_workers: int, workers: int) -> None:
    """GP 的分解矩陣約占每程序 0.8 GB，因此 GP 場次另用較少的程序。"""
    jobs = [(name, episode) for name in STRATEGIES for episode in scenarios()]
    jobs += [("constant_hard", episode) for episode in OLD_HARD_EPISODES]
    jobs = [job for job in jobs if not path_of(*job).exists()]
    started = time.perf_counter()
    with ProcessPoolExecutor(gp_workers) as heavy, ProcessPoolExecutor(workers) as light:
        futures = [(heavy if name == "gp" else light).submit(task, name, episode) for name, episode in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            name, episode, wall = future.result()
            print(f"[{done}/{len(jobs)}] {name} {episode} {wall:.0f} s", flush=True)
    print(f"done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def _timing(name: str) -> str:
    with patch.object(main, "SIMULATION_SECONDS", TIMING_SECONDS):
        result = run_one(name, scenarios()["main"])
    _save(TIMING / f"{name}.json", result)
    return f"{name}: median {np.median([d['ms'] for d in result['decisions']]):.0f} ms"


def timing() -> None:
    with ProcessPoolExecutor(len(STRATEGIES)) as pool:
        for text in pool.map(_timing, STRATEGIES):
            print(text, flush=True)


# ---------- 核對 ----------

def _replay(episode: str) -> tuple[str, bool]:
    stored = json.loads(path_of("oracle", episode).read_text(encoding="utf-8"))
    again = run_one("oracle", scenarios()[episode], recorded=stored)
    # JSON 以最短可還原格式寫出浮點數，讀回後與原值逐位元相同。
    return episode, again["states"] == stored["states"] and again["body"] == stored["body"]


def check(workers: int) -> None:
    runs = {name: load(name) for name in (*STRATEGIES, "constant_hard")}
    old_gp, old_constant = {}, {}
    for folder in ("runs", "runs_main"):
        old_gp.update(dp._load(st.HERE / folder)[(st.run_name(HARD, WEIGHT), gen.PERIOD)])
        old_constant.update(dp._load(EXPERIMENTS / "2026-12-08_decision_period" / folder)[("relative", gen.PERIOD)])
    report = {"runs": {name: len(items) for name, items in runs.items()}}
    for name, items, reference in (("gp_vs_12_28", runs["gp"], old_gp),
                                   ("constant_hard_vs_12_08", runs["constant_hard"], old_constant)):
        details = {episode: pcs._same(item, reference[episode]) for episode, item in items.items()}
        report[name] = {"compared": len(details), "identical": sum(all(d.values()) for d in details.values()),
                        "items": sorted({key for d in details.values() for key in d})}
    # 三種策略的攻方、守方設定與場景逐欄相同；paper 兩種只差 opponent_model。
    differences = []
    for episode in runs["oracle"]:
        items = [runs[name][episode] for name in STRATEGIES]
        for key in ("attacker", "defense", "speeds", "defense_decision_period", "simulation_seconds"):
            if any(item["settings"][key] != items[0]["settings"][key] for item in items):
                differences.append(f"{episode}:{key}")
        if any(item[key] != items[0][key] for item in items for key in ("origin", "initial_gap", "front_speed", "attacker_speed")):
            differences.append(f"{episode}:scenario")
        a, b = (item["settings"]["paper"] for item in items[:2])
        if {k for k in a if a[k] != b[k]} != {"opponent_model"}:
            differences.append(f"{episode}:paper")
    example = runs["oracle"]["main"]["settings"]["attacker"]
    report["settings"] = {"differences": differences, "attacker": {k: example[k] for k in (
        "decision_period", "hard_horizon", "soft_violation_weight", "progress_weight", "safety_weight", "switch_weight",
        "alongside_weight", "lateral_target_count", "prediction_horizon")}}
    with ProcessPoolExecutor(workers) as pool:
        replayed = dict(pool.map(_replay, runs["oracle"]))
    report["oracle_replay_without_oracle"] = {"compared": len(replayed), "identical": sum(replayed.values())}
    (HERE / "check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("drive", "check", "timing", "analyze"))
    parser.add_argument("--workers", type=int, default=13)
    parser.add_argument("--gp-workers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "drive":
        drive(args.gp_workers, args.workers)
    elif args.command == "check":
        check(18)
    elif args.command == "timing":
        timing()
    else:
        import report
        report.analyze()
