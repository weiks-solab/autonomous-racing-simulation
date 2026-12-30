"""減速分支時間 T_branch＝0.1／0.2／0.3 s 的閉迴路比較（T_hard 0.3 s、w300）。策略見 branch_timing.py，彙整見 report.py。

設定、場景、紀錄與指標沿用 2026-12-30_two_stage_decel_branch；原版直接讀該實驗的 runs/none（與 12/29 逐項相同）。

    python evaluate.py selftest      續推、硬剔除與挽救的單步核對，寫入 selftest.json
    python evaluate.py drive         0.1／0.2／0.3 各 21 場，另有同速度分支核對 4 場，寫入 runs/；已完成者跳過
    python evaluate.py check         0.3 對 V1、同速度分支對原版逐項比對，寫入 reproduction_check.json
    python evaluate.py timing        四種設定同時各一程序跑 main 前 8 s，寫入 timing/
    python evaluate.py analyze       summary.json、per_episode.csv、branch_decisions.csv、圖
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from multiprocessing import Manager  # noqa: E402
from pathlib import Path  # noqa: E402
import time  # noqa: E402
from unittest.mock import patch  # noqa: E402

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "2026-12-30_two_stage_decel_branch"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v1 = _load_module("two_stage_evaluate", V1 / "evaluate.py")
bt = _load_module("branch_timing", HERE / "branch_timing.py")

import numpy as np  # noqa: E402

import main  # noqa: E402
from strategy.paper_rollout_overtaking import PaperRolloutOvertakingStrategy  # noqa: E402

BranchTiming = bt.make_class(v1.ts, PaperRolloutOvertakingStrategy)
TIMES = (0.1, 0.2, 0.3)
SAME_EPISODES = ("pv-004", "pv-015")
RUNS, TIMING = HERE / "runs", HERE / "timing"


def _light_loading(semaphore) -> None:
    v1._light_loading(semaphore)   # 子程序只能載入本檔的函式


def run_one(mode: str, t_branch: float, scenario: dict, base=BranchTiming) -> dict:
    result = v1.run_one(mode, scenario, type("Timed", (base,), {"t_branch": t_branch}))
    result["t_branch"] = t_branch
    return result


# ---------- 核對 ----------

class Checked(BranchTiming):
    stats: dict = {}

    def _count(self, name, value=1):
        self.stats[name] = self.stats.get(name, 0) + int(value)

    def _worst(self, name, value):
        self.stats[name] = max(self.stats.get(name, 0.0), float(value))

    def _min_rho(self, vehicle, ego, front) -> np.ndarray:
        """獨立於 strategy/responsibility 的橢圓距離：前車車身座標，半軸 0.65／0.45 m，t=0.02～0.30 s。"""
        shape, offset, values = self.config.responsibility, vehicle.geometry.rear_axle_to_center, []
        for a, b in zip(ego.states[1:16], front.states[1:16]):
            dx = a.x + offset * np.cos(a.yaw) - b.x - offset * np.cos(b.yaw)
            dy = a.y + offset * np.sin(a.yaw) - b.y - offset * np.sin(b.yaw)
            along, across = dx * np.cos(b.yaw) + dy * np.sin(b.yaw), -dx * np.sin(b.yaw) + dy * np.cos(b.yaw)
            values.append(np.hypot(along / shape.ellipse_longitudinal, across / shape.ellipse_lateral))
        return np.array(values)

    def _evaluate_branches(self, vehicle, *args):
        result = super()._evaluate_branches(vehicle, *args)
        behind = self.target_state.gap > 0.0   # 攻方在後時一定負責避撞
        for key, info in self._info.items():
            a, b = info["A"], info["B"]
            early = a.collision is not None and a.collision.time_seconds <= self.t_branch + 1e-9
            self._count("early_rejected", early)
            if early and b is not None:
                self._count("early_rejected_with_b")
            if b is None:
                continue
            k, node = self.split_step, self.split_node
            self._count("branches")
            self._count("ego_shared_part_differs", info["ego_a"].states[:k + 1] != info["ego_b"].states[:k + 1])
            ra, rb = info["rollout_a"], info["rollout_b"]
            self._worst("front_shared_part_max", max(np.max(np.abs(ra.progress[0, :node + 1] - rb.progress[0, :node + 1])),
                                                     np.max(np.abs(ra.offsets[0, :node + 1] - rb.offsets[0, :node + 1]))))
            rescued = b.feasible and not a.feasible
            self._count("rescued", rescued)
            self._count("wrong_choice", (result[key] is b) != (b.feasible and (not a.feasible or b.total_cost < a.total_cost)))
            if behind:
                rho = self._min_rho(vehicle, info["ego_b"], info["front_b"])
                self._count("hard_check_b_compared")
                self._count("hard_check_b_differs", bool(np.min(rho) < 1.0 - 1e-9) != (not b.feasible))
            if self.mode == "same":
                self._count("ego_same_speed_differs", info["ego_a"].states != info["ego_b"].states)
                self._worst("front_same_speed_max", max(np.max(np.abs(ra.progress - rb.progress)),
                                                        np.max(np.abs(ra.offsets - rb.offsets))))
                self._count("violation_time_differs", (a.collision and a.collision.time_seconds)
                            != (b.collision and b.collision.time_seconds))
        return result


def _selftest_run(mode: str, t_branch: float, episode: str) -> tuple[str, dict]:
    checked = type("CheckedRun", (Checked,), {"stats": {}})
    with patch.object(main, "SIMULATION_SECONDS", 6.0):
        run_one(mode, t_branch, v1.scenarios()[episode], checked)
    return f"{mode}_{t_branch:g}_{episode}", checked.stats


ZERO = ("early_rejected_with_b", "ego_shared_part_differs", "front_shared_part_max", "wrong_choice", "hard_check_b_differs",
        "ego_same_speed_differs", "violation_time_differs")


def selftest() -> None:
    jobs = [(mode, t, e) for mode in ("same", "decel") for t in (0.1, 0.2) for e in ("pv-004", "pv-016")]
    with Manager() as manager, ProcessPoolExecutor(len(jobs), initializer=_light_loading,
                                                   initargs=(manager.Semaphore(6),)) as pool:
        report = dict(future.result() for future in [pool.submit(_selftest_run, *job) for job in jobs])
    ok = all(stats.get(name, 0) == 0 for stats in report.values() for name in ZERO)
    ok &= all(stats["rescued"] == 0 and stats["front_same_speed_max"] < 1e-9
              for name, stats in report.items() if name.startswith("same"))
    ok &= sum(stats["rescued"] for name, stats in report.items() if name.startswith("decel")) > 0
    (HERE / "selftest.json").write_text(json.dumps({"ok": bool(ok), "runs": report}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": bool(ok), "runs": report}, indent=1))
    if not ok:
        raise SystemExit("selftest failed")


def folder(mode: str, t_branch: float) -> Path:
    return RUNS / f"{mode}_t{t_branch:g}"


def load(path: Path) -> dict[str, dict]:
    return {item.stem: json.loads(item.read_text(encoding="utf-8")) for item in sorted(path.glob("*.json"))}


def check() -> None:
    original, first = load(V1 / "runs" / "none"), load(V1 / "runs" / "decel")
    report = {}
    for name, items, reference in (("t0.3_vs_v1", load(folder("decel", 0.3)), first),
                                   ("same_t0.1_vs_original", load(folder("same", 0.1)), original),
                                   ("same_t0.2_vs_original", load(folder("same", 0.2)), original)):
        details = {}
        for episode, item in items.items():
            details[episode] = v1.pcs._same(item, reference[episode])
            if name == "t0.3_vs_v1":   # 另比對每次決策的分支與每條候選的 A／B 成本
                keys = ("t", "branch", "v_b", "cands", "only_a")
                details[episode]["branch_records"] = (
                    [[r.get(k) for k in keys] for r in item["branch_records"]]
                    == [[r.get(k) for k in keys] for r in reference[episode]["branch_records"]])
        report[name] = {"compared": len(details), "identical": sum(all(d.values()) for d in details.values()),
                        "episodes": details}
    (HERE / "reproduction_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({name: (item["compared"], item["identical"]) for name, item in report.items()})


# ---------- 執行 ----------

def task(mode: str, t_branch: float, episode: str) -> tuple:
    result = run_one(mode, t_branch, v1.scenarios()[episode])
    v1._save(folder(mode, t_branch) / f"{episode}.json", result)
    return mode, t_branch, episode, round(result["wall_seconds"])


def drive(workers: int) -> None:
    jobs = [("decel", t, e) for e in v1.scenarios() for t in TIMES] + [("same", t, e) for t in (0.1, 0.2) for e in SAME_EPISODES]
    jobs = [job for job in jobs if not (folder(*job[:2]) / f"{job[2]}.json").exists()]
    jobs.sort(key=lambda job: job[2] != "main")
    started = time.perf_counter()
    with Manager() as manager, ProcessPoolExecutor(workers, initializer=_light_loading,
                                                   initargs=(manager.Semaphore(6),)) as pool:
        for done, future in enumerate(as_completed([pool.submit(task, *job) for job in jobs]), 1):
            print(f"[{done}/{len(jobs)}]", *future.result(), flush=True)
    print(f"done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def _timing_run(name: str, mode: str, t_branch: float) -> str:
    with patch.object(main, "SIMULATION_SECONDS", 8.0):
        scenario = v1.scenarios()["main"]
        result = v1.run_one("none", scenario) if mode == "none" else run_one(mode, t_branch, scenario)
    v1._save(TIMING / f"{name}.json", result)
    return f"{name}: {np.median([r['ms_total'] for r in result['branch_records'] if r['gp']]):.0f} ms"


def timing() -> None:
    jobs = [("original", "none", 0.3)] + [(f"t{t:g}", "decel", t) for t in TIMES]
    with ProcessPoolExecutor(len(jobs)) as pool:
        for future in [pool.submit(_timing_run, *job) for job in jobs]:
            print(future.result(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("selftest", "drive", "check", "timing", "analyze"))
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.command == "drive":
        drive(args.workers)
    elif args.command == "analyze":
        import report
        report.analyze()
    else:
        {"selftest": selftest, "check": check, "timing": timing}[args.command]()
