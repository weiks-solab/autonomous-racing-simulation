"""無可行候選（no_feasible）與車身接觸的時間序列診斷：12/29 staged_generalization 的 900 場，9 種策略。

既有紀錄（../2026-12-29_staged_generalization/runs/）有每步縱向車距、前車 d、接觸起點，以及每次決策的選擇、
模式與可行候選。缺攻方 d 與車速、接觸結束時間、被剔除候選的預測碰撞時間與 fallback 的碰撞時間，
因此對有 no_feasible 或車身接觸的場次，以及同一避撞設定下共用／逐條成功與否不同的場次，以同一設定重跑並補記：
  - 每步：攻方 d、攻方與守方車速、車身接觸（與既有計數相同的 SAT）與接觸座標；
  - 每次決策：攻方對目標的累積車距 gap、全部候選 [目標 d, 速度要求, 預測碰撞時間（可行為 None）]、選中者的碰撞時間。
重跑的場次須與既有紀錄逐項相同（車距序列、碰撞框與車身接觸步數、每次決策的目標與速度）。
不改 main.py、strategy/、模型與成本函數。

時間：第 k 步在 t=k·dt 決策，之後車輛前進、檢查接觸，所以第 k 個接觸旗標對應 t=(k+1)·dt。

    python evaluate.py check                 2 場重跑核對
    python evaluate.py drive [--workers 24]  重跑需要的場次，寫入 detail/；已完成者跳過
    python evaluate.py analyze               統計、summary.json、CSV、圖
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import importlib.util
import json
import math
from pathlib import Path
import time
import traceback
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
SOURCE = EXPERIMENTS / "2026-12-29_staged_generalization"
_spec = importlib.util.spec_from_file_location("staged_generalization_evaluate", SOURCE / "evaluate.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)
dp, ev, base = gen.dp, gen.ev, gen.base

import numpy as np  # noqa: E402

import main  # noqa: E402
from core.track_geometry import world_to_track  # noqa: E402

DETAIL, LOGS = HERE / "detail", HERE / "logs"
STRATEGIES = tuple(gen.STRATEGIES)
SETTINGS = ("hard", "h0.3_w50", "h0.3_w300", "h0.3_w3000")
DT, INTERVAL = 0.02, 0.06
WINDOWS = (0.1, 0.3, 0.5, 1.0)
WIDTH = 0.30          # 車身寬；接觸起點 |Δn| < 它為前後接觸，否則側面（同 12/08）
ALONGSIDE = 0.6       # 後軸 s 差小於此值即碰撞框縱向重疊（同 12/08 alongside）
LOOKBACK = 1.0


# ---------- 補記 ----------

class _Log:
    steps: list = []
    decisions: list = []


def _detail_manager(original, log):
    class Detail(original):
        def update(self, observations, track, time_seconds):
            result = super().update(observations, track, time_seconds)
            decision = result[base.ATTACKER]
            snapshot = decision.candidate_snapshot
            if snapshot is not None and abs(snapshot.evaluated_at - time_seconds) < 1e-9:
                attacker = self.strategies[base.ATTACKER]
                cands = [[c.maneuver.target_d, c.speed_limit,
                          None if c.collision is None else round(c.collision.time_seconds, 4)]
                         for c in attacker.last_candidates]
                chosen = next((c for c in attacker.last_candidates if c.maneuver.target_d == decision.target_d
                               and c.speed_limit == decision.speed_limit), None)
                target = attacker.target_state
                log.decisions.append({
                    "t": round(time_seconds, 3), "gap": None if target is None else round(target.gap, 5),
                    "cands": cands,
                    "chosen_tcol": None if chosen is None or chosen.collision is None
                    else round(chosen.collision.time_seconds, 4),
                    "chosen_kind": None if chosen is None or chosen.collision is None else chosen.collision.kind})
            return result
    return Detail


def run_detail(name: str, scenario: dict) -> dict:
    log = _Log()
    log.steps, log.decisions = [], []
    track = main.create_demo_track()
    detect = main.find_vehicle_collisions

    def collisions(vehicles):
        by_id = {v.vehicle_id: v for v in vehicles}
        a, b = by_id[base.ATTACKER], by_id[base.DEFENDER]
        touching = dp.body_contact(a, b)
        along, across = dp.contact_frame(a, b) if touching else (None, None)
        log.steps.append((round(world_to_track(a.state, track).d, 5), round(a.state.velocity, 4),
                          round(b.state.velocity, 4), bool(touching),
                          None if along is None else round(along, 4), None if across is None else round(across, 4)))
        return detect(vehicles)

    with patch.object(main, "StrategyManager", _detail_manager(main.StrategyManager, log)), \
            patch.object(main, "find_vehicle_collisions", collisions):
        result = gen.run_one(name, scenario)
    steps = log.steps
    result["detail"] = {"att_d": [s[0] for s in steps], "att_v": [s[1] for s in steps],
                        "front_v": [s[2] for s in steps], "body": [s[3] for s in steps],
                        "along": [s[4] for s in steps], "across": [s[5] for s in steps],
                        "decisions": log.decisions}
    return result


def _stored(name: str, episode: str) -> dict:
    return json.loads((SOURCE / "runs" / name / f"{episode}.json").read_text(encoding="utf-8"))


def _scenario(episode: str) -> dict:
    return next(s for s in gen.scenarios() if s["episode"] == episode)


def same_as_stored(new: dict, old: dict) -> dict:
    report = gen.pcs._same(new, old)
    d = new["detail"]
    report["body_steps_match"] = sum(d["body"]) == old["body_contact_steps"]
    report["decision_count_match"] = len(d["decisions"]) == len(old["decisions"])
    return report


def targets() -> list[tuple[str, str]]:
    """有 no_feasible 或車身接觸的場次，加上同一避撞設定下共用／逐條成功與否不同的兩邊。"""
    rows = list(csv.DictReader((SOURCE / "per_episode.csv").open(encoding="utf-8")))
    by = {(r["strategy"], r["episode"]): r for r in rows}
    need = {k for k, r in by.items() if int(r["body_contact_steps"]) > 0 or int(r["no_feasible"]) > 0}
    episodes = sorted({k[1] for k in by})
    for setting in SETTINGS:
        a, b = f"shared_{setting}", f"own_{setting}"
        for e in episodes:
            if by[(a, e)]["success"] != by[(b, e)]["success"]:
                need |= {(a, e), (b, e)}
    return sorted(need)


def _path(name: str, episode: str) -> Path:
    return DETAIL / name / f"{episode}.json"


def task(name: str, episode: str) -> tuple[str, str, float, bool]:
    path = _path(name, episode)
    if path.exists():
        return name, episode, 0.0, True
    try:
        result = run_detail(name, _scenario(episode))
        same = same_as_stored(result, _stored(name, episode))
    except Exception:
        (LOGS / "errors").mkdir(parents=True, exist_ok=True)
        (LOGS / "errors" / f"{name}_{episode}.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    result["same_as_stored"] = same
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result), encoding="utf-8")
    temporary.replace(path)
    return name, episode, result["wall_seconds"], all(same.values())


def check() -> None:
    cases = (("own_h0.3_w300", "gv-011"), ("relative", "gv-000"))
    with ProcessPoolExecutor(len(cases)) as pool:
        futures = {pool.submit(run_detail, n, _scenario(e)): (n, e) for n, e in cases}
        report = {}
        for future in as_completed(futures):
            n, e = futures[future]
            r = future.result()
            d = r["detail"]
            report[f"{n}_{e}"] = {**same_as_stored(r, _stored(n, e)), "steps": len(d["body"]),
                                  "relative_gap_len": len(r["relative_gap"]),
                                  "no_feasible_with_tcol": sum(1 for x in d["decisions"] if x["chosen_tcol"] is not None),
                                  "no_feasible_decisions": sum(1 for x in r["decisions"]
                                                               if x["mode"] == "no_feasible_path"),
                                  "wall_seconds": round(r["wall_seconds"], 1)}
    LOGS.mkdir(parents=True, exist_ok=True)
    (HERE / "rerun_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def drive(workers: int) -> None:
    todo = [(n, e) for n, e in targets() if not _path(n, e).exists()]
    # 耗時長的共用推演先送
    todo.sort(key=lambda k: (not k[0].startswith("shared"), k[0] == "relative"))
    print(f"{len(todo)} runs to do", flush=True)
    started, bad = time.perf_counter(), []
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(task, n, e) for n, e in todo]
        for done, future in enumerate(as_completed(futures), 1):
            n, e, wall, same = future.result()
            if not same:
                bad.append(f"{n}/{e}")
            print(f"  [{done}/{len(todo)}] {n} {e} {wall:.0f} s same={same}", flush=True)
    print(f"done in {(time.perf_counter() - started) / 60:.1f} min; not identical: {bad}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    p = sub.add_parser("drive")
    p.add_argument("--workers", type=int, default=24)
    sub.add_parser("analyze")
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "drive":
        drive(args.workers)
    else:
        import analysis
        analysis.analyze()
