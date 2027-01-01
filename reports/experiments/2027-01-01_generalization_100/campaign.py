"""100 組泛化驗證：（GP／Oracle）×（共用／逐條）×（w300／時間加權 r=8／等平均固定權重）＋定速 baseline，共 13 種策略。

場景沿用 12/02、12/29 的分布與抽樣順序，改用 seed 20270101（hv-000～hv-099），各 21 s，13 種策略共用。
單場執行沿用 oracle_shared／ellipse_size；每場以 gzip JSON 存一檔，附設定簽章，續跑時只跳過簽章相同且內容完整者。

    python campaign.py scenarios    產生並檢查場景，寫入 scenarios.json、protocol.json
    python campaign.py pilot        舊場景與先前實驗逐步核對，寫入 pilot_check.json
    python campaign.py drive        1300 場；可中斷續跑，失敗自動重試
    python campaign.py verify       完整性、配對、設定、重放與重跑核對，寫入 check.json
    python campaign.py timing       固定 P-core、逐一量測單次決策時間，寫入 timing.json（電腦閒置時執行）
    python aggregate100.py          統計、診斷與圖
環境變數 CAMPAIGN_DATA 可把 runs/、logs/ 放到其他位置。
"""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, replace
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = Path(__file__).resolve().parent
EXPERIMENTS, ROOT = HERE.parent, HERE.parents[2]
DATA = Path(os.environ.get("CAMPAIGN_DATA", HERE))
RUNS, LOGS = DATA / "runs", DATA / "logs"
sys.path.insert(0, str(EXPERIMENTS / "2026-12-31_ellipse_size"))

import sweep  # noqa: E402
import numpy as np  # noqa: E402

from strategy.bicycle_prediction import rollout_times  # noqa: E402
from strategy.collision_check import states_at_times  # noqa: E402
from strategy.responsibility import (  # noqa: E402
    PairPrediction, intrusion, responsibility_constraint, soft_time_weights,
)

ev, main = sweep.ev, sweep.main
gen, base, dp = ev.gen, ev.base, ev.dp
CONFIG_PATCHES = ev.config_patches     # run_one 執行時會覆寫 ev.config_patches，這裡保留原函式

SEED, EPISODES, RATIO, SIZE = 20270101, 100, 8.0, "0.72"
RECORD_VERSION = 1                    # 紀錄格式改變時加一，舊檔會重跑
ATTEMPTS = 3


@dataclass(frozen=True)
class Group:
    model: str                        # gp／oracle／constant
    rollout: str | None               # shared／per_candidate；定速沒有
    cost: str                         # base（w300）／time（r=8）／fixed（w×平均 γ）


COSTS = ("base", "time", "fixed")
GROUPS = {f"{letter}{i}": Group(model, rollout, cost)
          for letter, model, rollout in (("A", "gp", "shared"), ("B", "gp", "per_candidate"),
                                         ("C", "oracle", "shared"), ("D", "oracle", "per_candidate"))
          for i, cost in enumerate(COSTS, 1)}
GROUPS["E1"] = Group("constant", None, "base")
NAMES = tuple(GROUPS)
# 每條候選：目標 d、速度要求、硬剔除違反時間、總成本、軟懲罰、自車終點進度、前車終點進度、前車終點 d、
# 軟段首次侵入時間、最大侵入 e、其時間、w300 固定權重的軟懲罰、r=8 時間加權的軟懲罰。不適用為 null。
FIELDS = ("target_d", "speed_limit", "violation", "total", "soft", "own", "front", "front_d",
          "first", "depth", "deepest", "raw", "weighted")


# ---------- 場景 ----------

def scenarios() -> dict[str, dict]:
    with patch.object(gen, "SEED", SEED), patch.object(gen, "EPISODES", EPISODES):
        items = gen.scenarios()
    return {name: {**item, "episode": name} for name, item in ((f"hv-{i:03d}", item) for i, item in enumerate(items))}


def _scenario_check(new: dict[str, dict]) -> dict:
    """與先前閉迴路評估用過的場景比對：四個抽樣值完全相同者，以及以抽樣範圍正規化後的最近距離。"""
    keys, length = ("origin", "initial_gap", "front_speed"), base.track_length(main.create_demo_track())
    vector = lambda s: np.array([s["origin"] / length, (s["initial_gap"] - 2.0) / 3.0, (s["front_speed"] - 3.0) / 3.0,  # noqa: E731
                                 (s["attacker_speed"] - s["front_speed"] - 0.5) / 0.5])
    old = {**{f"12/02 {s['episode']}": s for s in base.scenarios(length)}, **{f"12/29 {s['episode']}": s for s in gen.scenarios()}}
    table, mine = np.array([vector(s) for s in old.values()]), np.array([vector(s) for s in new.values()])
    diff = np.abs(mine[:, None] - table[None])
    diff[..., 0] = np.minimum(diff[..., 0], 1.0 - diff[..., 0])          # 起點沿封閉賽道循環
    nearest = np.linalg.norm(diff, axis=2)
    own = np.linalg.norm(np.abs(mine[:, None] - mine[None]), axis=2) + np.eye(len(mine)) * 9.0
    exact = [name for name, s in new.items() if any(all(s[k] == o[k] for k in keys) for o in old.values())]
    return {"compared_with": len(old), "identical": exact, "duplicates_inside": int(np.sum(own == 0.0)),
            "nearest_distance_min": round(float(nearest.min()), 4),
            "ranges": {"initial_gap": [round(float(f(s["initial_gap"] for s in new.values())), 3) for f in (min, max)],
                       "front_speed": [round(float(f(s["front_speed"] for s in new.values())), 3) for f in (min, max)],
                       "advantage": [round(float(f(s["attacker_speed"] - s["front_speed"] for s in new.values())), 3)
                                     for f in (min, max)]},
            "initial_state_in_gp_training_range": gen._range_check(list(new.values()))}


# 在看到結果之前固定的比較與檢定；aggregate100.py 直接讀取這裡。(第一組, 第二組)，差值一律為第二組 − 第一組。
FAMILIES = {
    "model": [(f"{a}{i}", f"{b}{i}") for a, b in (("A", "C"), ("B", "D")) for i in (1, 2, 3)],
    "rollout": [(f"{a}{i}", f"{b}{i}") for a, b in (("A", "B"), ("C", "D")) for i in (1, 2, 3)],
    "cost": [(f"{x}{i}", f"{x}{j}") for x in "ABCD" for i, j in ((1, 2), (1, 3), (3, 2))],
    "baseline": [("E1", n) for n in NAMES if n != "E1"],
}
PRIMARY = "success"
SECONDARY = ("first_lead_censored", "contact_steps", "no_feasible_decisions", "no_feasible_runs", "switches_per_s",
             "slow_share", "min_gap_m")


def write_scenarios() -> None:
    items = scenarios()
    report = _scenario_check(items)
    (HERE / "scenarios.json").write_text(json.dumps(
        {"seed": SEED, "check": report, "episodes": list(items.values())}, indent=1) + "\n", encoding="utf-8")
    relative = ev.config_patches("gp")["PAPER_ROLLOUT_OVERTAKING_CONFIG"].relative
    protocol = {
        "fixed_before_running": True, "seed": SEED, "episodes": EPISODES, "ratio": RATIO,
        "mean_gamma": mean_gamma(relative), "fixed_weight": weight_of("fixed", relative),
        "groups": {n: asdict(g) for n, g in GROUPS.items()}, "unit_of_analysis": "scenario",
        "primary_endpoint": PRIMARY, "secondary_endpoints": SECONDARY,
        "families": {k: [f"{b}-{a}" for a, b in v] for k, v in FAMILIES.items()},
        "tests": {"success": "exact McNemar", "secondary": "Wilcoxon signed-rank on per-scenario differences",
                  "pooled_effects_and_interactions": "sign-flip permutation on per-scenario contrasts",
                  "intervals": "paired bootstrap over scenarios (10000), 95% percentile; Wilson for single rates",
                  "multiplicity": "Holm within each family and endpoint; success also Holm over all families"},
        "no_lead": "first lead counted as 21 s; also listed separately"}
    (HERE / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


# ---------- 設定 ----------

def soft_grid(relative) -> np.ndarray:
    times = np.asarray(rollout_times(relative.prediction_horizon, main.MODEL_CONFIG.time_step))
    return times[times > relative.hard_horizon + 1e-9]


def mean_gamma(relative) -> float:
    return float(soft_time_weights(soft_grid(relative), RATIO, normalized=False).mean())


def weight_of(cost: str, relative) -> float:
    return relative.soft_violation_weight * (mean_gamma(relative) if cost == "fixed" else 1.0)


def patches_of(name: str, size: str = SIZE) -> dict:
    """正式欄位的覆寫；只改避撞橢圓、推演方式與軟懲罰權重。"""
    group = GROUPS[name]
    result = CONFIG_PATCHES(group.model)
    longitudinal, lateral = sweep.SIZES[size]

    def adjust(relative):
        shape = replace(relative.responsibility, ellipse_longitudinal=longitudinal, ellipse_lateral=lateral)
        return replace(relative, responsibility=shape, soft_time_normalized=False,
                       soft_time_ratio=RATIO if group.cost == "time" else 1.0,
                       soft_violation_weight=weight_of(group.cost, relative))

    paper = result["PAPER_ROLLOUT_OVERTAKING_CONFIG"]
    result["RELATIVE_OVERTAKING_CONFIG"] = adjust(result["RELATIVE_OVERTAKING_CONFIG"])
    result["PAPER_ROLLOUT_OVERTAKING_CONFIG"] = replace(
        paper, relative=adjust(paper.relative), rollout=group.rollout or paper.rollout)
    result["ORACLE_BATCH"] = True
    return result


def code_hash() -> str:
    digest = hashlib.sha256()
    files = [ROOT / "main.py", ROOT / ev.gen.RBF, *(p for folder in ("core", "strategy", "sim") for p in (ROOT / folder).rglob("*.py"))]
    for path in sorted(files):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


CODE = code_hash()


def signature(name: str, scenario: dict, size: str = SIZE) -> str:
    patches = patches_of(name, size)
    content = {"scenario": scenario, "group": asdict(GROUPS[name]), "version": RECORD_VERSION, "code": CODE,
               "relative": asdict(patches["RELATIVE_OVERTAKING_CONFIG"]), "paper": asdict(patches["PAPER_ROLLOUT_OVERTAKING_CONFIG"]),
               "defense": asdict(main.DEFENSE_CONFIG), "seconds": main.SIMULATION_SECONDS}
    return hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()[:20]


# ---------- 單場 ----------

def _round(value, digits=5):
    return None if value is None else round(float(value), digits)


def make_probe(name: str):
    original = sweep.probe

    def soft_profile(attacker, own, other, candidate, front, responsible) -> list:
        config, prediction = attacker.config, candidate.prediction
        times = np.asarray(prediction.times)
        mask = times > config.hard_horizon + 1e-9
        if not np.array_equal(times[mask], soft_grid(config)):
            raise RuntimeError("candidate grid differs from the configured grid")
        if not responsible:
            return [None, None, None, 0.0, 0.0]
        pair = PairPrediction(other.vehicle_id, other.geometry, states_at_times(front, prediction.times), np.zeros(len(times)))
        depth = intrusion(responsibility_constraint(
            prediction.states, own.geometry, pair, config.responsibility, use_bound=False), config.responsibility)[mask]
        reference = config.soft_violation_weight / (mean_gamma_cached(config) if GROUPS[name].cost == "fixed" else 1.0)
        raw = reference * float(np.sum(depth**2)) / (len(times) - 1)
        weighted = reference * float(np.sum(soft_time_weights(times[mask], RATIO, False) * depth**2)) / (len(times) - 1)
        used = weighted if GROUPS[name].cost == "time" else raw * config.soft_violation_weight / reference
        if abs(used - candidate.soft_violation_cost) > 1e-9 * max(1.0, abs(used)):
            raise RuntimeError(f"soft cost mismatch: {used} != {candidate.soft_violation_cost}")
        hits = np.flatnonzero(depth > 0.0)
        if not hits.size:
            return [None, None, None, 0.0, 0.0]
        deepest = int(depth.argmax())
        return [_round(times[mask][hits[0]]), _round(depth[deepest]), _round(times[mask][deepest]), _round(raw, 6), _round(weighted, 6)]

    cache = {}

    def mean_gamma_cached(config) -> float:
        if "mean" not in cache:
            cache["mean"] = mean_gamma(config)
        return cache["mean"]

    def probe(attacker, own, other, track) -> dict:
        result, rows = original(attacker, own, other, track), []
        rollouts = getattr(attacker, "_candidate_rollouts", {})
        for c in attacker.last_candidates:
            ours = rollouts.get((c.maneuver.target_d, c.speed_limit))
            front = attacker.last_target_prediction if ours is None else ours[0]
            rows.append([_round(c.maneuver.target_d), _round(c.speed_limit), None if c.feasible else _round(c.collision.time_seconds),
                         _round(c.total_cost) if c.feasible else None, _round(c.soft_violation_cost) if c.feasible else None,
                         _round(c.prediction.progress[-1]), None if front is None else _round(front.progress[-1]),
                         None if front is None else _round(front.offsets[-1]),
                         *(soft_profile(attacker, own, other, c, front, result["responsible"])
                           if c.feasible and front is not None else [None] * 5)])
        result["table"] = rows
        return result

    return probe


def run_one(name: str, scenario: dict, size: str = SIZE) -> dict:
    """sweep.run_one 會把 paper 的橢圓設為 SIZES[size]，與 patches_of 相同；定速的橢圓由 patches_of 設定。"""
    with patch.object(ev, "config_patches", lambda _model: patches_of(name, size)), patch.object(sweep, "probe", make_probe(name)):
        result = sweep.run_one(GROUPS[name].model, size, scenario)
    result.update(group=name, signature=signature(name, scenario, size), fields=FIELDS)
    return result


# ---------- 存取 ----------

def path_of(name: str, episode: str) -> Path:
    return RUNS / name / f"{episode}.json.gz"


def save(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=6) as handle:
        json.dump(result, handle, separators=(",", ":"), default=str)
    for attempt in range(20):                         # 同步軟體或防毒可能短暫占用檔案
        try:
            temporary.replace(path)
            return
        except PermissionError:
            time.sleep(0.5)
    temporary.replace(path)


def read(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def problem(name: str, scenario: dict, item: dict) -> str | None:
    """簽章相同且內容完整時回傳 None。"""
    steps = round(main.SIMULATION_SECONDS / main.MODEL_CONFIG.time_step)
    period = math.ceil(gen.PERIOD / main.MODEL_CONFIG.time_step - 1e-9)
    if item.get("signature") != signature(name, scenario):
        return "signature"
    if len(item["states"]) != steps or len(item["body"]) != steps:
        return f"steps {len(item['states'])}"
    if len(item["decisions"]) != math.ceil(steps / period):
        return f"decisions {len(item['decisions'])}"
    if not np.all(np.isfinite(np.asarray(item["states"], dtype=float))):
        return "non-finite state"
    if any("table" not in d for d in item["decisions"]):
        return "missing candidate table"
    return None


def done(name: str, scenario: dict) -> bool:
    path = path_of(name, scenario["episode"])
    if not path.exists():
        return False
    try:
        return problem(name, scenario, read(path)) is None
    except Exception:
        return False                                   # 損壞的檔案直接重跑


# ---------- 執行 ----------

_SCENES: dict[str, dict] = {}


def task(name: str, episode: str) -> tuple[str, str, float, str | None]:
    """回傳錯誤文字而不是丟出例外，讓其他場次繼續。"""
    started = time.perf_counter()
    try:
        if not _SCENES:
            _SCENES.update(scenarios())
        scenario = _SCENES[episode]
        result = run_one(name, scenario)
        issue = problem(name, scenario, result)
        if issue:
            raise RuntimeError(f"incomplete result: {issue}")
        save(path_of(name, episode), result)
        return name, episode, time.perf_counter() - started, None
    except Exception:
        return name, episode, time.perf_counter() - started, traceback.format_exc()


class Lane:
    """一個程序池；GP 每程序約 0.8 GB，另開較小的池。程序池毀損時重建。"""

    def __init__(self, workers: int, queue: deque):
        self.workers, self.queue, self.running = workers, queue, {}
        self.pool = ProcessPoolExecutor(workers)

    def fill(self) -> None:
        while self.queue and len(self.running) < self.workers:
            job = self.queue.popleft()
            try:
                self.running[self.pool.submit(task, *job)] = job
            except BrokenProcessPool:
                self.queue.appendleft(job)
                self.rebuild()

    def rebuild(self) -> None:
        self.queue.extendleft(self.running.values())
        self.running = {}
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.pool = ProcessPoolExecutor(self.workers)


def drive(gp_workers: int = 8, workers: int = 12, groups=NAMES) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    scenes = scenarios()
    log = (LOGS / "drive.log").open("a", encoding="utf-8")

    def say(text: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    jobs = [(name, episode) for episode in scenes for name in groups]
    with ProcessPoolExecutor(workers) as pool:
        ready = list(pool.map(done, [n for n, _ in jobs], [scenes[e] for _, e in jobs], chunksize=8))
    jobs = [job for job, ok in zip(jobs, ready) if not ok]
    total, finished, failures = len(jobs), 0, {}
    say(f"{total} runs to do, {sum(ready)} already valid; code {CODE}")
    heavy = deque(job for job in jobs if GROUPS[job[0]].model == "gp")
    light = deque(job for job in jobs if GROUPS[job[0]].model != "gp")
    lanes, started, spent = [Lane(gp_workers, heavy), Lane(workers, light)], time.perf_counter(), {}
    abandoned, breaks, expanded = [], 0, False
    while any(lane.queue or lane.running for lane in lanes):
        for lane in lanes:
            lane.fill()
        # GP 做完後釋放其程序與記憶體，改開程序給其餘場次。
        if not expanded and not heavy and not lanes[0].running:
            lanes[0].pool.shutdown()
            lanes[0], expanded = Lane(max(gp_workers - 1, 1), light), True
            continue
        completed, _ = wait([f for lane in lanes for f in lane.running], return_when=FIRST_COMPLETED)
        for lane in lanes:
            broken = False
            for future in [f for f in completed if f in lane.running]:
                job = lane.running.pop(future)
                try:
                    name, episode, wall, error = future.result()
                except BrokenProcessPool:
                    broken, error, wall = True, "worker process died", 0.0
                    name, episode = job
                if error is None:
                    finished += 1
                    spent.setdefault(name, []).append(wall)
                    if finished % 10 == 0 or finished == total:
                        elapsed = (time.perf_counter() - started) / 60
                        left = elapsed / finished * (total - finished)
                        say(f"[{finished}/{total}] {name} {episode} {wall:.0f} s; elapsed {elapsed:.0f} min, about {left:.0f} min left")
                    continue
                failures[job] = failures.get(job, 0) + 1
                (LOGS / f"error_{name}_{episode}_{failures[job]}.log").write_text(error, encoding="utf-8")
                say(f"FAILED {name} {episode} (attempt {failures[job]}): {error.strip().splitlines()[-1]}")
                if failures[job] < ATTEMPTS:
                    lane.queue.append(job)
                else:
                    abandoned.append(job)
            if broken:
                breaks += 1
                if breaks > 10:
                    raise RuntimeError("worker pools keep dying")
                lane.rebuild()
    for lane in lanes:
        lane.pool.shutdown()
    for name, values in sorted(spent.items()):
        say(f"{name}: {len(values)} runs, mean {np.mean(values):.0f} s, max {max(values):.0f} s")
    say(f"finished {finished}, abandoned {abandoned}, {(time.perf_counter() - started) / 60:.1f} min")


# ---------- 核對 ----------

PILOT = ("main", "pv-003", "pv-018")
PILOT_SOURCES = {        # 組別 → (實驗資料夾, runs 子資料夾, 橢圓)；定速當時用 0.65 橢圓，以同一橢圓核對
    "A1": ("2026-12-31_ellipse_size", "gp_0.72", "0.72"), "B1": ("2026-12-31_rollout_2x2", "gp_per_candidate", "0.72"),
    "C1": ("2026-12-31_ellipse_size", "oracle_0.72", "0.72"), "D1": ("2026-12-31_rollout_2x2", "oracle_per_candidate", "0.72"),
    "D2": ("2027-01-01_soft_time_unnormalized", "C", "0.72"), "D3": ("2027-01-01_soft_time_unnormalized", "F", "0.72"),
    "E1": ("2026-12-31_oracle_shared", "constant", "0.65")}


def _pilot(name: str, episode: str, source_root: str) -> dict:
    folder, run, size = PILOT_SOURCES[name]
    old = json.loads((Path(source_root) / folder / "runs" / run / f"{episode}.json").read_text(encoding="utf-8"))
    new = json.loads(json.dumps(run_one(name, ev.scenarios()[episode], size), default=str))
    keys = [k for k in ("t", "target_d", "speed_limit", "mode", "candidates", "feasible_count", "plan", "center_gap")
            if k in old["decisions"][0]]
    result = {"group": name, "episode": episode, "compared_with": f"{folder}/{run}", "ellipse": size,
              "states": old["states"] == new["states"], "body": old["body"] == new["body"],
              "decisions": [[d[k] for k in keys] for d in old["decisions"]] == [[d[k] for k in keys] for d in new["decisions"]],
              "compared_decision_fields": keys}
    if "all_candidates" in old["decisions"][0]:
        result["candidate_table"] = [d["all_candidates"] for d in old["decisions"]] == [
            [row[:8] for row in d["table"]] for d in new["decisions"]]
    settings = lambda item: {part: {k: v for k, v in (item["settings"][part] or {}).items() if not k.startswith("soft_time")}  # noqa: E731
                             for part in ("attacker", "defense", "paper")}
    result["settings"] = settings(old) == settings(new)
    return result


def pilot(source_root: str) -> None:
    jobs = [(name, episode) for episode in PILOT for name in PILOT_SOURCES]
    with ProcessPoolExecutor(6) as heavy, ProcessPoolExecutor(12) as light:
        futures = [(heavy if GROUPS[n].model == "gp" else light).submit(_pilot, n, e, source_root) for n, e in jobs]
        rows = [f.result() for f in futures]
    flags = ("states", "body", "decisions", "candidate_table", "settings")
    report = {"compared": len(rows), "identical": sum(all(r.get(k, True) for k in flags) for r in rows), "code": CODE, "rows": rows}
    (HERE / "pilot_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), [r for r in rows if not all(r.get(k, True) for k in flags)])


def _verify_one(name: str, episode: str) -> dict:
    """完整性，以及只靠攻方決策紀錄重放（不執行任何前車預測）能否逐步還原兩車狀態與守方決策。"""
    scene, item = scenarios()[episode], read(path_of(name, episode))
    log, original = [], main.StrategyManager

    class Watching(original):
        def update(self, observations, track, time_seconds):
            result = super().update(observations, track, time_seconds)
            entry = [str(result[base.DEFENDER].mode), result[base.DEFENDER].target_d]
            if not log or log[-1][1:] != entry:
                log.append([round(time_seconds, 3), *entry])
            return result

    with patch.object(ev, "config_patches", lambda _model: patches_of(name)), patch.object(main, "StrategyManager", Watching):
        again = ev.run_one(GROUPS[name].model, scene, recorded=item)
    return {"group": name, "episode": episode, "problem": problem(name, scene, item),
            "scenario": all(item[k] == v for k, v in scene.items()),
            "states": again["states"] == item["states"], "body": again["body"] == item["body"],
            "defender": log == item["defender_decisions"], "settings": item["settings"]}


def _rerun(name: str, episode: str) -> bool:
    """完整重跑（含前車預測），決策與狀態須逐位元相同。"""
    old, new = read(path_of(name, episode)), json.loads(json.dumps(run_one(name, scenarios()[episode]), default=str))
    strip = lambda item: [{k: v for k, v in d.items() if k != "ms"} for d in item["decisions"]]  # noqa: E731
    return old["states"] == new["states"] and strip(old) == strip(new)


def verify(workers: int = 18) -> None:
    jobs = [(name, episode) for episode in scenarios() for name in NAMES]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_verify_one, [n for n, _ in jobs], [e for _, e in jobs], chunksize=4))
    with ProcessPoolExecutor(6) as heavy, ProcessPoolExecutor(8) as light:
        picks = [(name, f"hv-{(17 * i + 5) % EPISODES:03d}") for i, name in enumerate(NAMES)]
        rerun = {f"{n}/{e}": (heavy if GROUPS[n].model == "gp" else light).submit(_rerun, n, e) for n, e in picks}
        rerun = {k: f.result() for k, f in rerun.items()}
    issues, expected = [], {}
    for name in NAMES:
        patches, kind = patches_of(name), "paper" if GROUPS[name].rollout else "relative"
        config = patches["PAPER_ROLLOUT_OVERTAKING_CONFIG"].relative if kind == "paper" else patches["RELATIVE_OVERTAKING_CONFIG"]
        attacker = json.loads(json.dumps(asdict(replace(config, decision_period=gen.PERIOD))))
        expected[name] = {k: attacker[k] for k in ("soft_violation_weight", "soft_time_ratio", "soft_time_normalized", "hard_horizon",
                                                   "progress_weight", "switch_weight", "prediction_horizon", "decision_period")}
        expected[name].update(rollout=GROUPS[name].rollout, model=GROUPS[name].model,
                              ellipse=[attacker["responsibility"][k] for k in ("ellipse_longitudinal", "ellipse_lateral")])
        for r in rows:
            if r["group"] == name:
                paper = r["settings"]["paper"]
                good = r["settings"]["attacker"] == attacker and r["settings"]["defense"] == json.loads(json.dumps(asdict(main.DEFENSE_CONFIG)))
                if kind == "paper":
                    good &= (paper["rollout"], paper["opponent_model"], paper["mean_only"]) == (GROUPS[name].rollout, GROUPS[name].model, True)
                    good &= r["settings"]["paper_model"] == gen.RBF
                if not good:
                    issues.append(f"{name}/{r['episode']}")
    defense = main.DEFENSE_CONFIG.responsibility
    report = {"runs": {n: sum(r["group"] == n for r in rows) for n in NAMES}, "total": len(rows),
              **{f"bad_{k}": [f"{r['group']}/{r['episode']}" for r in rows if (r[k] is not None if k == "problem" else not r[k])]
                 for k in ("problem", "scenario", "states", "body", "defender")},
              "settings_differences": issues, "rerun_identical": rerun, "code": CODE,
              "defender_ellipse": [defense.ellipse_longitudinal, defense.ellipse_lateral], "settings": expected}
    (HERE / "check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "settings"}, indent=1))


# ---------- 計時 ----------

TIMING_EPISODES, TIMING_SECONDS = ("hv-000", "hv-020", "hv-040", "hv-060", "hv-080"), 6.0


def _timing(cpu: int, jobs: list[tuple[str, str]]) -> list[dict]:
    import ctypes
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    if not kernel.SetProcessAffinityMask(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.c_size_t(1 << cpu)):
        raise OSError("cannot pin process")
    rows = []
    for name, episode in jobs:
        with patch.object(main, "SIMULATION_SECONDS", TIMING_SECONDS):
            item = run_one(name, scenarios()[episode])
        rows.append({"group": name, "episode": episode, "cpu": cpu,
                     "decisions": [[d["t"], d["ms"], d["model_used"], len(d["table"])] for d in item["decisions"]]})
    return rows


def _cpu_speed(cpu: int) -> float:
    import ctypes
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.c_size_t(1 << cpu))
    started = time.perf_counter()
    sum(math.sqrt(i) for i in range(4_000_000))
    return time.perf_counter() - started


def timing(lanes: int = 4) -> None:
    """固定在最快的核心，一核一程序；同一場景的 13 種策略依序在同一核心量測，兩者條件一致。"""
    speeds = {}
    for cpu in range(os.cpu_count()):
        with ProcessPoolExecutor(1) as pool:
            speeds[cpu] = pool.submit(_cpu_speed, cpu).result()
    fast = sorted(speeds, key=speeds.get)[:lanes]
    plan = {cpu: [(n, e) for i, e in enumerate(TIMING_EPISODES) if i % lanes == k for n in NAMES] for k, cpu in enumerate(fast)}
    with ProcessPoolExecutor(lanes) as pool:
        rows = [row for part in pool.map(_timing, plan, plan.values()) for row in part]
    full = max(len_ for r in rows for *_, len_ in r["decisions"])
    result = {"conditions": {"cpus": fast, "processes": lanes, "blas_threads": 1, "episodes": TIMING_EPISODES,
                             "seconds": TIMING_SECONDS, "counted": f"decisions with all {full} candidates and the opponent model in use"},
              "groups": {}}
    for name in NAMES:
        ms = [v for r in rows if r["group"] == name for _, v, used, n in r["decisions"] if n == full and (used or name == "E1")]
        result["groups"][name] = {"decisions": len(ms), "median_ms": round(float(np.median(ms)), 1),
                                  "p90_ms": round(float(np.percentile(ms, 90)), 1)}
    (HERE / "timing.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "pilot":
        pilot(sys.argv[2] if len(sys.argv) > 2 else str(EXPERIMENTS))
    else:
        {"scenarios": write_scenarios, "drive": drive, "verify": verify, "timing": timing}[command]()
