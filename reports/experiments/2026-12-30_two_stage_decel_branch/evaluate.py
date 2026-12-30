"""兩階段逐條候選推演 V1（0.3 s 後可降一級速度）與原版的閉迴路比較。策略見 two_stage.py，分析見 analysis.py。

設定同 2026-12-29_per_candidate_staged 的逐條 0.3 w300：RBF paper_gp_v1、mean_only、per_candidate、hard_horizon 0.3、
soft_violation_weight 300、攻方週期 0.05 s（實際 0.06）、守方 0.05 s；場景為 12/02 的 20 組＋main 預設場景，各 21 s。
初始條件、紀錄與指標沿用 12/08（dp）、12/09（pc）、12/28（st）、12/29（pcs）的程式；不改 main.py 與 strategy/。

    python evaluate.py selftest                          批次推演、續算與速度等級的核對，寫入 selftest.json
    python evaluate.py drive --mode <none|same|decel> [--episodes main pv-000 …] [--workers 24]
                                                         閉迴路，每場一檔寫入 runs/<mode>/；已完成者跳過
    python evaluate.py check                             none（21 場）與 same 對 12/29 逐項比對，寫入 reproduction_check.json
    python evaluate.py timing --mode <none|decel>        單程序跑 main 場景前 8 s，寫入 timing/
    python evaluate.py analyze                           summary.json、per_episode.csv、branch_decisions.csv、圖
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # 與 12/29 相同；須在載入 numpy 之前

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import replace  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from multiprocessing import Manager  # noqa: E402
from pathlib import Path  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from unittest.mock import patch  # noqa: E402

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "2026-12-29_per_candidate_staged"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pcs = _load_module("per_candidate_staged_evaluate", BASELINE / "evaluate.py")   # 連帶載入 st、pc、dp 與 main
st, pc, dp = pcs.st, pcs.pc, pcs.dp
ts = _load_module("two_stage", HERE / "two_stage.py")

import numpy as np  # noqa: E402

import main  # noqa: E402
import strategy.assignment as assignment  # noqa: E402
from core.track_geometry import world_to_track  # noqa: E402
from strategy.paper_gp import PaperGpModel  # noqa: E402
from strategy.paper_rollout_overtaking import PaperRolloutOvertakingStrategy  # noqa: E402

PERIOD, HARD, WEIGHT = 0.05, 0.3, 300.0
RUNS, LOGS, TIMING = HERE / "runs", HERE / "logs", HERE / "timing"
TIMING_SECONDS = 8.0


def scenarios() -> dict[str, dict]:
    track_len = dp.base.track_length(main.create_demo_track())
    return {item["episode"]: item for item in (*dp.base.scenarios(track_len), pc.main_scenario())}


def official_config():
    paper = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
    return replace(paper, rollout="per_candidate",
                   relative=replace(paper.relative, hard_horizon=HARD, soft_violation_weight=WEIGHT))


def run_one(mode: str, scenario: dict, strategy_class=None) -> dict:
    """同 12/29 run_official 的設定，只把策略類別換成兩階段版；另記每步車速、攻方 d 與車身接觸。"""
    strategy = type("TwoStageRun", (strategy_class or ts.TwoStagePaper,), {"mode": mode, "records": []})
    track, steps, detect = main.create_demo_track(), [], main.find_vehicle_collisions

    def collisions(vehicles):
        by_id = {vehicle.vehicle_id: vehicle for vehicle in vehicles}
        a, b = by_id[dp.base.ATTACKER], by_id[dp.base.DEFENDER]
        steps.append((round(world_to_track(a.state, track).d, 5), round(a.state.velocity, 5),
                      round(b.state.velocity, 5), bool(dp.body_contact(a, b))))
        return detect(vehicles)

    with patch.multiple(main, PAPER_GP_MODEL_PATH=st.RBF, PAPER_ROLLOUT_OVERTAKING_CONFIG=official_config(),
                        find_vehicle_collisions=collisions), \
            patch.object(assignment, "PaperRolloutOvertakingStrategy", strategy):
        result = dp.run_one("paper", scenario, PERIOD)
    result["strategy"], result["mode"] = f"two_stage_{mode}", mode
    result["steps"] = {name: [row[i] for row in steps] for i, name in enumerate(("att_d", "att_v", "front_v", "body"))}
    result["branch_records"] = strategy.records
    return result


# ---------- 核對 ----------

class Checked(ts.TwoStagePaper):
    """每次決策都把批次推演與正式版比較，並比較「同速度續算」與分支 A。"""

    stats: dict = {}

    def _worst(self, name, value):
        self.stats[name] = max(self.stats.get(name, 0.0), float(value))

    def _mean_rollouts(self, vehicle, front, track, now, plans):
        mine, reason = super()._mean_rollouts(vehicle, front, track, now, plans)
        official, official_reason = PaperRolloutOvertakingStrategy._mean_rollouts(self, vehicle, front, track, now, plans)
        if reason != official_reason or (mine is None) != (official is None):
            raise RuntimeError("batched rollout availability differs from strategy/")
        if mine is not None:
            self.stats["rollouts"] = self.stats.get("rollouts", 0) + len(mine)
            for a, b in zip(mine, official):
                self._worst("a_vs_official_max", max(np.max(np.abs(a.progress - b.progress)),
                                                     np.max(np.abs(a.offsets - b.offsets))))
                self.stats["exits_differ"] = self.stats.get("exits_differ", 0) + (
                    (a.exit_steps, a.exit_reasons) != (b.exit_steps, b.exit_reasons))
        return mine, reason

    def _evaluate_branches(self, *args):
        result = super()._evaluate_branches(*args)
        for info in self._info.values():
            if info["B"] is None:
                continue
            self.stats["branches"] = self.stats.get("branches", 0) + 1
            a, b, k = info["ego_a"], info["ego_b"], self.split_step
            self.stats["ego_first_part_differs"] = self.stats.get("ego_first_part_differs", 0) + (
                a.states[:k + 1] != b.states[:k + 1])
            ra, rb, node = info["rollout_a"], info["rollout_b"], self.split_node
            self._worst("front_first_part_max", max(np.max(np.abs(ra.progress[0, :node + 1] - rb.progress[0, :node + 1])),
                                                    np.max(np.abs(ra.offsets[0, :node + 1] - rb.offsets[0, :node + 1]))))
            if self.mode == "same":
                self.stats["ego_same_speed_differs"] = self.stats.get("ego_same_speed_differs", 0) + (
                    (a.states, a.progress, a.times, a.offsets) != (b.states, b.progress, b.times, b.offsets))
                self._worst("front_same_speed_max", max(np.max(np.abs(ra.progress - rb.progress)),
                                                        np.max(np.abs(ra.offsets - rb.offsets))))
                self._worst("cost_same_speed_max", abs(info["A"].total_cost - info["B"].total_cost))
        return result


def _level_cases() -> list[dict]:
    """手算：差值 (0, 1, 4)、巡航 4.5。欄位：原速度、目前前車速度、0.3 s 預測前車速度、預期 (速度, 等級)。"""
    deltas, cruise, report = (0.0, 1.0, 4.0), 4.5, []
    for limit, now, later, expected in (
            (None, 4.0, 3.9, (3.9, 1)), (4.0, 4.0, 3.9, (2.9, 2)), (3.0, 4.0, 3.9, (0.0, 3)), (0.0, 4.0, 3.9, (None, None)),
            (None, 4.6, 4.6, (3.6, 2)),     # 前車比巡航快：等級 1 不是候選，取等級 2
            (4.0, 4.0, 5.2, (1.2, 3))):     # 前車加速：5.2−1 不低於 4.0，再往下
        available = {speed for speed in (max(0.0, later - delta) for delta in deltas) if speed < cruise}
        level = ts.speed_level(limit, now, deltas)
        got = ts.next_lower_speed(limit, level, later, available, deltas, cruise)
        ok = got[1] == expected[1] and (got[0] is None if expected[0] is None else abs(got[0] - expected[0]) < 1e-12)
        report.append({"limit": limit, "front_now": now, "front_split": later, "level": level, "got": got, "ok": ok})
    return report


def _selftest_run(mode: str, episode: str, seconds: float) -> tuple[str, dict]:
    checked = type("CheckedRun", (Checked,), {"stats": {}})
    with patch.object(main, "SIMULATION_SECONDS", seconds):
        run_one(mode, scenarios()[episode], checked)
    return f"{mode}_{episode}", checked.stats


def selftest() -> None:
    report = {"speed_levels": _level_cases(), "rollouts": {}}
    with ProcessPoolExecutor(4) as pool:
        futures = [pool.submit(_selftest_run, mode, episode, 7.0) for mode in ("same", "decel")
                   for episode in ("main", "pv-004")]
        for future in futures:
            name, stats = future.result()
            report["rollouts"][name] = stats
    ok = all(case["ok"] for case in report["speed_levels"])
    for name, stats in report["rollouts"].items():
        ok &= stats["a_vs_official_max"] == 0.0 and stats["exits_differ"] == 0 and stats["ego_first_part_differs"] == 0
        ok &= stats["front_first_part_max"] == 0.0 and stats["branches"] > 0
        if name.startswith("same"):
            ok &= stats["ego_same_speed_differs"] == 0 and stats["front_same_speed_max"] < 1e-9
    report["ok"] = bool(ok)
    (HERE / "selftest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not ok:
        raise SystemExit("selftest failed")


def check() -> None:
    """只有分支 A（21 場）與同速度分支對 12/29 own_staged_h0.3_w300：車距、接觸步數與每次決策逐項相同。"""
    old = {}
    for folder in ("runs", "runs_main"):
        old.update(dp._load(BASELINE / folder)[(pcs.run_name(HARD, WEIGHT), PERIOD)])
    report = {}
    for mode in ("none", "same"):
        items = load(mode)
        details = {episode: pcs._same(item, old[episode]) for episode, item in sorted(items.items())}
        report[mode] = {"compared": len(details), "identical": sum(all(d.values()) for d in details.values()),
                        "episodes": details}
    (HERE / "reproduction_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({mode: {k: v for k, v in item.items() if k != "episodes"} for mode, item in report.items()}))


# ---------- 執行 ----------

def _path(mode: str, episode: str) -> Path:
    return RUNS / mode / f"{episode}.json"


def load(mode: str) -> dict[str, dict]:
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted((RUNS / mode).glob("*.json"))}


def _save(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, default=str), encoding="utf-8")
    temporary.replace(path)


def task(mode: str, episode: str) -> tuple[str, str, float]:
    try:
        result = run_one(mode, scenarios()[episode])
    except Exception:
        LOGS.mkdir(parents=True, exist_ok=True)
        (LOGS / f"error_{mode}_{episode}.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    _save(_path(mode, episode), result)
    return mode, episode, result["wall_seconds"]


def _light_loading(semaphore) -> None:
    """24 程序並行的記憶體控制：限制同時載入模型的數量，載入後丟掉只有算 σ 才用到的分解矩陣（mean_only 不用）。"""
    original = PaperGpModel.load

    def load_model(path):
        with semaphore:
            model = original(path)
            for predictor in model.predictors:
                predictor.named_steps["gp"].L_ = None
        return model

    PaperGpModel.load = load_model


def drive(jobs: list[tuple[str, str]], workers: int) -> None:
    todo = [job for job in jobs if not _path(*job).exists()]
    todo.sort(key=lambda job: job[1] != "main")   # main 場景最久，先送
    print(f"{len(todo)} runs to do", flush=True)
    started = time.perf_counter()
    with Manager() as manager, ProcessPoolExecutor(workers, initializer=_light_loading,
                                                   initargs=(manager.Semaphore(6),)) as pool:
        futures = [pool.submit(task, *job) for job in todo]
        for done, future in enumerate(as_completed(futures), 1):
            mode, episode, wall = future.result()
            print(f"[{done}/{len(todo)}] {mode} {episode} {wall:.0f} s", flush=True)
    print(f"done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def timing(mode: str) -> None:
    with patch.object(main, "SIMULATION_SECONDS", TIMING_SECONDS):
        result = run_one(mode, scenarios()["main"])
    _save(TIMING / f"{mode}_main.json", result)
    values = [r["ms_total"] for r in result["branch_records"] if r["gp"]]
    print(f"{mode}: {len(values)} GP decisions, median {np.median(values):.0f} ms, wall {result['wall_seconds']:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("selftest", "drive", "check", "timing", "analyze"))
    parser.add_argument("--mode", choices=ts.MODES, nargs="+")
    parser.add_argument("--episodes", nargs="+")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.command == "selftest":
        selftest()
    elif args.command == "drive":
        drive([(mode, episode) for mode in args.mode for episode in (args.episodes or scenarios())], args.workers)
    elif args.command == "check":
        check()
    elif args.command == "timing":
        timing(args.mode[0])
    else:
        import analysis
        analysis.analyze()
