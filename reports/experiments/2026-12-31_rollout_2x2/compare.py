"""GP／Oracle × 共用／逐條候選推演的 2×2 閉迴路比較。

攻方橢圓 0.72／0.50 m、硬剔除 0～0.3 s、之後軟懲罰 w300，其餘沿用 12/31 ellipse_size；守方不變。
共用推演兩組直接讀取 2026-12-31_ellipse_size/runs，另以目前版本重跑 REPEAT 的場次核對；逐條推演兩組新跑。
除 ellipse_size 的紀錄外，另記每次決策全部候選的可行性、成本組成與各自的前車預測（CANDIDATE_FIELDS）。

    python compare.py drive     42 場＋核對場次，每場一檔寫入 runs/；已完成者跳過
    python compare.py check     重現、設定與 Oracle 重放核對，寫入 check.json
    python compare.py timing    四種條件各一程序跑 main 前 12 s，寫入 timing/（電腦閒置時執行）
    python results.py            彙整、成對比較、交互作用與圖
    python mechanism.py          換邊、no_feasible 與減速的成因診斷
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-31_ellipse_size"))

import sweep  # noqa: E402

ev, main = sweep.ev, sweep.main
RUNS, TIMING = HERE / "runs", HERE / "timing"
MODELS, ROLLOUTS = ("gp", "oracle"), ("shared", "per_candidate")
GROUPS = tuple(f"{model}_{rollout}" for model in MODELS for rollout in ROLLOUTS)
SIZE = "0.72"
REPEAT = ("main", "pv-000", "pv-003", "pv-007", "pv-012")      # 共用推演以目前版本重跑核對
CANDIDATE_FIELDS = ("target_d", "speed_limit", "violation_time", "total_cost", "soft_cost",
                    "own_progress", "front_progress", "front_end_d")
_probe = sweep.probe


def split(group: str) -> tuple[str, str]:
    model, rollout = group.split("_", 1)
    return model, rollout


def probe(attacker, own, other, track) -> dict:
    result, rows = _probe(attacker, own, other, track), []
    for c in attacker.last_candidates:
        ours = attacker._candidate_rollouts.get((c.maneuver.target_d, c.speed_limit))
        front = attacker.last_target_prediction if ours is None else ours[0]
        values = (c.maneuver.target_d, c.speed_limit, None if c.feasible else c.collision.time_seconds,
                  c.total_cost if c.feasible else None, c.soft_violation_cost if c.feasible else None,
                  c.prediction.progress[-1], front.progress[-1], front.offsets[-1])
        rows.append([None if v is None else round(float(v), 5) for v in values])
    result["all_candidates"] = rows
    return result


def run_one(group: str, scenario: dict) -> dict:
    model, rollout = split(group)
    base_patches = ev.config_patches

    def patches(name: str) -> dict:
        result = base_patches(name)
        result["PAPER_ROLLOUT_OVERTAKING_CONFIG"] = replace(result["PAPER_ROLLOUT_OVERTAKING_CONFIG"], rollout=rollout)
        result["ORACLE_BATCH"] = True
        return result

    with patch.object(ev, "config_patches", patches), patch.object(sweep, "probe", probe):
        return sweep.run_one(model, SIZE, scenario)


# ---------- 執行 ----------

def path_of(group: str, episode: str) -> Path:
    return RUNS / group / f"{episode}.json"


def read(folder: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))}


def load(group: str) -> dict[str, dict]:
    """共用推演為 ellipse_size 的既有結果。"""
    model, rollout = split(group)
    return sweep.load(model, SIZE) if rollout == "shared" else read(RUNS / group)


def task(group: str, episode: str) -> tuple[str, str, float]:
    result = run_one(group, ev.scenarios()[episode])
    ev._save(path_of(group, episode), result)
    return group, episode, result["wall_seconds"]


def drive(gp_workers: int = 7, workers: int = 14) -> None:
    jobs = [(group, episode) for episode in ("main", *(e for e in ev.scenarios() if e != "main"))
            for group in GROUPS if group.endswith("per_candidate") or episode in REPEAT]
    jobs = [job for job in jobs if not path_of(*job).exists()]
    started = time.perf_counter()
    with ProcessPoolExecutor(gp_workers) as heavy, ProcessPoolExecutor(workers) as light:
        futures = [(heavy if job[0].startswith("gp") else light).submit(task, *job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            group, episode, wall = future.result()
            print(f"[{done}/{len(jobs)}] {group} {episode} {wall:.0f} s", flush=True)
    print(f"done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def _timing(group: str) -> str:
    with patch.object(main, "SIMULATION_SECONDS", ev.TIMING_SECONDS):
        result = run_one(group, ev.scenarios()["main"])
    ev._save(TIMING / f"{group}.json", result)
    return f"{group}: median {ev.np.median([d['ms'] for d in result['decisions']]):.0f} ms"


def timing() -> None:
    with ProcessPoolExecutor(len(GROUPS)) as pool:
        for text in pool.map(_timing, GROUPS):
            print(text, flush=True)


# ---------- 核對 ----------

def _replay(group: str, episode: str) -> tuple[str, bool]:
    """攻方照紀錄輸出決策、不執行任何前車預測，兩車軌跡須逐步相同（推演不影響真實模擬）。"""
    stored = json.loads(path_of(group, episode).read_text(encoding="utf-8"))
    again = ev.run_one("oracle", ev.scenarios()[episode], recorded=stored)
    return episode, again["states"] == stored["states"] and again["body"] == stored["body"]


def check() -> None:
    report = {"runs": {group: len(load(group)) for group in GROUPS}, "repeat_shared": {}, "settings_differences": []}
    keys = ("t", "target_d", "speed_limit", "mode", "candidates", "plan")
    old = {model: load(f"{model}_shared") for model in MODELS}
    for model in MODELS:
        for episode in REPEAT:
            a = old[model][episode]
            b = json.loads(path_of(f"{model}_shared", episode).read_text(encoding="utf-8"))
            report["repeat_shared"][f"{model}/{episode}"] = bool(
                a["states"] == b["states"] and a["body"] == b["body"] and a["settings"] == b["settings"]
                and [[d[k] for k in keys] for d in a["decisions"]] == [[d[k] for k in keys] for d in b["decisions"]])
    # 四組之間：攻方、守方、場景與橢圓相同，paper 設定只差 opponent_model 與 rollout。
    runs = {group: load(group) for group in GROUPS}
    for episode, reference in runs["gp_shared"].items():
        for group in GROUPS:
            model, rollout = split(group)
            item = runs[group][episode]
            expected = json.loads(json.dumps(reference["settings"]))
            expected["paper"].update(opponent_model=model, rollout=rollout)
            expected.update({k: item["settings"][k] for k in ("paper_model",)})
            same = all(reference[k] == item[k] for k in ("origin", "initial_gap", "front_speed", "attacker_speed", "ellipse"))
            if item["settings"] != expected or not same:
                report["settings_differences"].append(f"{group}/{episode}")
    with ProcessPoolExecutor(14) as pool:
        futures = [pool.submit(_replay, "oracle_per_candidate", episode) for episode in runs["oracle_per_candidate"]]
        replayed = dict(f.result() for f in futures)
    report["oracle_per_candidate_replay"] = {"compared": len(replayed), "identical": sum(replayed.values())}
    (HERE / "check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    {"drive": drive, "check": check, "timing": timing}[sys.argv[1]]()
