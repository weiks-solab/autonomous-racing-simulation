"""逐條候選推演的避撞權重重新校準：共用與逐條推演各自的臨界權重分佈（T_hard 0.3 s）。

方法沿用 12/28 staged_responsibility 的影子評估：硬剔除原版跑閉迴路，每次攻方在後（gap > 0）的決策，
把全段硬剔除下被剔除的候選改以 T_hard 0.3、侵入成本 P＝(1/N)Σe²（不加權）重評，
軟化後可行者記未懲罰成本 J₀ 與 P，J* 為該推演方式下硬剔除的最佳候選成本。
w*_i＝(J*−J₀_i)/P_i（只計 J₀_i<J*、P_i>0），決策的臨界權重 wc＝max_i w*_i：權重低於 wc，單步選擇就會改變。

兩個硬剔除原版當駕駛（共用＝12/08 paper_p0.05，逐條＝12/09 paper_own_p0.05），每次決策都在同一狀態
（兩車狀態、歷史、上一步計畫、自車候選軌跡）下，分別用共用與逐條推演做影子評估，不影響行為：
  - 閉迴路校準＝各駕駛用自己的推演方式（對角）；
  - 同狀態比較＝同一駕駛下，共用與逐條兩份影子評估逐決策成對。
其餘設定同 12/29：RBF paper_gp_v1、只用平均、ellipse_sigma 0、攻方週期 0.05 s、並排獎勵 0、進度 4、換目標 0。
場景為 12/02 的 20 組（pv-000～pv-019）。

    python evaluate.py selftest              臨界權重、分類、改變比例與分解的小例子
    python evaluate.py check                 pv-000 兩個駕駛：閉迴路對 12/08／12/09、共用影子對 12/28 逐項比對
    python evaluate.py drive [--workers 24]  40 場（20 組 × 2 駕駛），已完成者跳過，可中斷續跑
    python evaluate.py summarize             核對、summary.json、per_decision.csv、圖
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import time
import traceback
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
_spec = importlib.util.spec_from_file_location(
    "staged_generalization_evaluate", EXPERIMENTS / "2026-12-29_staged_generalization" / "evaluate.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)   # 連帶載入 12/29（pcs）、12/28（st）、12/09（pc）、12/08（dp）、12/02（base）與 main
st, pc, dp, base = gen.st, gen.pc, gen.dp, gen.base

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import main  # noqa: E402
import strategy.assignment as assignment  # noqa: E402
from strategy.collision_check import PredictedVehicle  # noqa: E402
from strategy.paper_rollout_overtaking import PaperRolloutOvertakingStrategy  # noqa: E402

PERIOD, HARD = 0.05, 0.3
WEIGHTS = (50.0, 300.0, 3000.0)
DRIVERS = {"shared": "shared_hard", "per_candidate": "own_hard"}   # 駕駛 → 12/29 驗證腳本的策略名稱
MODES = ("shared", "per_candidate")
PERCENTILES = (10, 25, 50, 75, 90)
BOOTSTRAP, BOOT_SEED = 10000, 20261229
CAL, LOGS = HERE / "calibration", HERE / "logs"
# 12/28 calibration.json 的 h0.3（共用推演）
REFERENCE_1228 = {"decisions_behind": 2468, "decisions_with_softened_candidates": 1468,
                  "decisions_where_softened_could_win": 1011, "decisions_softened_wins_without_penalty": 26,
                  "critical_weight_p10_25_50_75_90": [6.86, 40.78, 224.48, 2538.02, 28135.07]}


# ---------- 影子評估 ----------

class ShadowPaper(PaperRolloutOvertakingStrategy):
    records: list = []   # 每場執行前換成新串列

    def update(self, vehicle, others, track, time_seconds):
        self._context = (others, track)
        try:
            return super().update(vehicle, others, track, time_seconds)
        finally:
            self._context = None

    def _snapshot(self, vehicle, time_seconds, best):
        # 此時候選、歷史與上一步計畫都屬於本次決策；逐條推演的前車預測尚未換成選中者。
        if best is not None and self.target_state is not None and self.target_state.gap > 0.0:
            self.records.append(self._shadow(vehicle, time_seconds, best))
        return super()._snapshot(vehicle, time_seconds, best)

    def _shadow(self, vehicle, time_seconds, best) -> dict:
        others, track = self._context
        target_id, gap = self.target_state.vehicle_id, self.target_state.gap
        front = next(other for other in others if other.vehicle_id == target_id)
        keys = [(c.maneuver.target_d, c.speed_limit) for c in self.last_candidates]
        driver = self.paper_config.rollout
        saved_plans, saved_rollouts = self._candidate_plans, self._candidate_rollouts
        gp_used = bool(saved_rollouts) if driver == "per_candidate" else self.last_rollout is not None
        record = {"t": round(time_seconds, 3), "gap": round(gap, 4), "gp_used": gp_used,
                  "chosen_cost": round(best.total_cost, 6) if best.feasible else None,
                  "row0_max_diff": None, "modes": {}}
        try:
            own = saved_rollouts
            if driver == "shared" and gp_used:
                rollout, _ = self._rollout_per_candidate(vehicle, front, track, time_seconds, self.previous_plan)
                own = self._candidate_rollouts
                if rollout is not None:
                    row0 = self._mean_prediction(front, track, rollout)
                    shared = self.last_other_predictions[target_id]
                    record["row0_max_diff"] = float(max(
                        np.max(np.abs(np.asarray(row0.progress) - np.asarray(shared.progress))),
                        np.max(np.abs(np.asarray(row0.offsets) - np.asarray(shared.offsets)))))
            for mode in MODES:
                self._candidate_plans = saved_plans
                self._candidate_rollouts = own if mode == "per_candidate" else {}
                record["modes"][mode] = self._evaluate_mode(vehicle, track, gap, others, keys)
        finally:
            self._candidate_plans, self._candidate_rollouts = saved_plans, saved_rollouts
        return record

    def _evaluate_mode(self, vehicle, track, gap, others, keys) -> dict:
        obstacles = tuple(PredictedVehicle(o.vehicle_id, o.geometry, self.last_other_predictions[o.vehicle_id])
                          for o in others)
        hard = [self._evaluate_candidate(vehicle, track, d, gap, obstacles, others, speed_limit=s) for d, s in keys]
        feasible = [c for c in hard if c.feasible]
        rows, original = [], self.config
        self.config = replace(original, hard_horizon=HARD, soft_violation_weight=1.0)   # soft_violation_cost＝P
        try:
            for candidate in hard:
                if candidate.feasible:
                    continue
                again = self._evaluate_candidate(vehicle, track, candidate.maneuver.target_d, gap, obstacles,
                                                 others, speed_limit=candidate.speed_limit)
                if again.feasible:
                    raw = again.soft_violation_cost
                    rows.append([again.maneuver.target_d, again.speed_limit,
                                 round(again.total_cost - raw, 6), round(raw, 6)])
        finally:
            self.config = original
        return {"best": None if not feasible else round(min(c.total_cost for c in feasible), 6),
                "feasible": len(feasible), "rows": rows}


def run_one(driver: str, scenario: dict) -> dict:
    records: list = []
    shadow = type("ShadowRun", (ShadowPaper,), {"records": records})
    with patch.object(assignment, "PaperRolloutOvertakingStrategy", shadow):
        result = gen.run_one(DRIVERS[driver], scenario)
    result["driver"] = driver
    result["shadow"] = records
    result["shadow_settings"] = {"t_hard": HARD, "modes": list(MODES)}
    return result


def _path(driver: str, episode: str) -> Path:
    return CAL / driver / f"{episode}.json"


def task(driver: str, scenario: dict) -> tuple[str, str, float]:
    path = _path(driver, scenario["episode"])
    if path.exists():
        return driver, scenario["episode"], 0.0
    try:
        result = run_one(driver, scenario)
    except Exception:
        (LOGS / "errors").mkdir(parents=True, exist_ok=True)
        (LOGS / "errors" / f"{driver}_{scenario['episode']}.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result), encoding="utf-8")
    temporary.replace(path)
    return driver, scenario["episode"], result["wall_seconds"]


def scenarios() -> list[dict]:
    return list(base.scenarios(base.track_length(main.create_demo_track())))


# ---------- 核對 ----------

def _old_runs() -> dict[str, dict]:
    return {"shared": dp._load(EXPERIMENTS / "2026-12-08_decision_period" / "runs")[("paper", PERIOD)],
            "per_candidate": dp._load(pc.HERE / "runs")[("paper_own", PERIOD)]}


def _old_calibration() -> dict:
    return dp._load(st.HERE / "calibration")[("paper", PERIOD)]


def _compare_1228(new: dict, old: dict) -> dict:
    """共用駕駛 × 共用影子，對 12/28 calibration 的 h0.3：決策時間、chosen_cost、軟化候選逐筆（容差 1e-6）。"""
    theirs = {r["t"]: r for r in old["staged_records"] if r["gap"] > 0.0}
    mine = {r["t"]: r for r in new["shadow"]}
    mismatched = 0
    for t in set(theirs) & set(mine):
        a, b = mine[t], theirs[t]
        rows_a = sorted(map(tuple, a["modes"]["shared"]["rows"]), key=lambda r: (r[0], -1 if r[1] is None else r[1]))
        rows_b = sorted(map(tuple, b["shadow"]["h0.3"]), key=lambda r: (r[0], -1 if r[1] is None else r[1]))
        same = (a["chosen_cost"] is None) == (b["shadow"]["chosen_cost"] is None) and (
            a["chosen_cost"] is None or abs(a["chosen_cost"] - b["shadow"]["chosen_cost"]) <= 1e-6)
        same = same and len(rows_a) == len(rows_b) and all(
            x[0] == y[0] and x[1] == y[1] and abs(x[2] - y[2]) <= 1e-6 and abs(x[3] - y[3]) <= 1e-6
            for x, y in zip(rows_a, rows_b))
        mismatched += not same
    return {"decisions_new": len(mine), "decisions_1228": len(theirs),
            "same_times": set(mine) == set(theirs), "mismatched_decisions": mismatched}


def _consistency(result: dict) -> dict:
    """駕駛自己推演方式的影子 J* 是否等於實際選中候選的成本。"""
    mode = result["driver"]
    bad = sum(1 for r in result["shadow"]
              if (r["chosen_cost"] is None) != (r["modes"][mode]["best"] is None)
              or (r["chosen_cost"] is not None and abs(r["chosen_cost"] - r["modes"][mode]["best"]) > 1e-6))
    diffs = [r["row0_max_diff"] for r in result["shadow"] if r["row0_max_diff"] is not None]
    return {"own_mode_best_mismatch": bad, "row0_max_diff": max(diffs) if diffs else None}


def episode_checks(result: dict, old_runs: dict, old_cal: dict | None) -> dict:
    report = {**gen.pcs._same(result, old_runs[result["driver"]][result["episode"]]), **_consistency(result)}
    if result["driver"] == "shared" and old_cal is not None:
        report["vs_1228"] = _compare_1228(result, old_cal[result["episode"]])
    return report


def check() -> None:
    scenario = scenarios()[0]
    with ProcessPoolExecutor(len(DRIVERS)) as pool:
        futures = {pool.submit(run_one, driver, scenario): driver for driver in DRIVERS}
        results = {futures[f]: f.result() for f in as_completed(futures)}
    old_runs, old_cal = _old_runs(), _old_calibration()
    report = {driver: {**episode_checks(r, old_runs, old_cal), "wall_seconds": round(r["wall_seconds"], 1),
                       "shadow_decisions": len(r["shadow"])} for driver, r in results.items()}
    LOGS.mkdir(parents=True, exist_ok=True)
    (HERE / "closed_loop_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


# ---------- 執行 ----------

def drive(workers: int) -> None:
    todo = [(driver, s) for driver in ("per_candidate", "shared") for s in scenarios()
            if not _path(driver, s["episode"]).exists()]
    print(f"{len(todo)} runs to do", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(task, driver, s) for driver, s in todo]
        for done, future in enumerate(as_completed(futures), 1):
            driver, episode, wall = future.result()
            print(f"  [{done}/{len(todo)}] {driver} {episode} {wall:.0f} s", flush=True)
    print(f"done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


# ---------- 臨界權重 ----------

def critical(records: list[dict], mode: str) -> list[dict]:
    """每個攻方在後的決策：分類、wc 與臨界候選的 ΔJ、P；另列全部 winner 的 (ΔJ, P, w*)。同 12/28 _critical_weights。"""
    result = []
    for r in records:
        m = r["modes"][mode]
        chosen, rows = m["best"], m["rows"]
        item = {"t": r["t"], "gp_used": r["gp_used"], "softened": len(rows),
                "p_zero_softened": sum(1 for row in rows if row[3] == 0.0),
                "wc": None, "dJ": None, "P": None, "free_win": False, "winners": []}
        if chosen is None:
            item["category"] = "no_feasible_rescued" if rows else "no_feasible"
        elif not rows:
            item["category"] = "no_softened"
        else:
            winners = [(chosen - cost, raw, (chosen - cost) / raw) for _, _, cost, raw in rows
                       if cost < chosen and raw > 0.0]
            item["free_win"] = any(cost < chosen and raw == 0.0 for _, _, cost, raw in rows)
            item["winners"] = winners
            if winners:
                dJ, P, wc = max(winners, key=lambda w: w[2])
                item.update(category="critical", wc=wc, dJ=dJ, P=P)
            else:
                item["category"] = "free_win_only" if item["free_win"] else "never_cheaper"
        result.append(item)
    return result


def _pct(values) -> list[float] | None:
    values = np.asarray(values, dtype=float)
    return None if values.size == 0 else [float(f"{v:.5g}") for v in np.percentile(values, PERCENTILES)]


def describe(items: list[dict]) -> dict:
    categories = {}
    for item in items:
        categories[item["category"]] = categories.get(item["category"], 0) + 1
    crit = [i for i in items if i["wc"] is not None]
    winners = [w for i in items for w in i["winners"]]
    with_feasible = [i for i in items if not i["category"].startswith("no_feasible")]
    changed = {f"w{w:g}": round(sum(1 for i in with_feasible if i["free_win"] or (i["wc"] is not None and i["wc"] > w))
                                / max(len(with_feasible), 1), 4) for w in WEIGHTS}
    changed_counts = {f"w{w:g}": sum(1 for i in with_feasible if i["free_win"] or (i["wc"] is not None and i["wc"] > w))
                      for w in WEIGHTS}
    return {
        "decisions_behind": len(items), "decisions_with_feasible": len(with_feasible),
        "decisions_with_softened_candidates": sum(1 for i in items if i["softened"]),
        "decisions_where_softened_could_win": len(crit),
        "decisions_softened_wins_without_penalty": sum(1 for i in items if i["free_win"]),
        "categories": categories,
        "softened_candidates": sum(i["softened"] for i in items),
        "softened_candidates_p_zero": sum(i["p_zero_softened"] for i in items),
        "gp_used_decisions": sum(1 for i in items if i["gp_used"]),
        "critical": {"wc": _pct([i["wc"] for i in crit]), "dJ": _pct([i["dJ"] for i in crit]),
                     "P": _pct([i["P"] for i in crit])},
        "all_winners": {"count": len(winners), "w_star": _pct([w[2] for w in winners]),
                        "dJ": _pct([w[0] for w in winners]), "P": _pct([w[1] for w in winners])},
        "changed_fraction": changed, "changed_count": changed_counts,
        "spearman_log_wc": None if len(crit) < 3 else {
            "with_log_dJ": round(float(stats.spearmanr(np.log10([i["wc"] for i in crit]),
                                                       np.log10([i["dJ"] for i in crit]))[0]), 4),
            "with_log_P": round(float(stats.spearmanr(np.log10([i["wc"] for i in crit]),
                                                      np.log10([i["P"] for i in crit]))[0]), 4)},
        "mean_log10": None if not crit else {k: round(float(np.mean(np.log10([i[k] for i in crit]))), 4)
                                             for k in ("wc", "dJ", "P")},
    }


def _one_sig(value: float) -> float:
    return float(f"{value:.1g}")


def unpaired_decomposition(shared: list[dict], own: list[dict]) -> dict:
    """閉迴路（未成對）：mean log10 wc 的差＝ΔJ 部分 − P 部分。"""
    a, b = describe(shared)["mean_log10"], describe(own)["mean_log10"]
    return {"mean_log10_wc_diff": round(b["wc"] - a["wc"], 4), "dJ_part": round(b["dJ"] - a["dJ"], 4),
            "P_part": round(-(b["P"] - a["P"]), 4),
            "median_ratio_wc": _ratio(shared, own, "wc"), "median_ratio_dJ": _ratio(shared, own, "dJ"),
            "median_ratio_P": _ratio(shared, own, "P")}


def _ratio(shared, own, key) -> float:
    x = np.median([i[key] for i in shared if i[key] is not None])
    y = np.median([i[key] for i in own if i[key] is not None])
    return round(float(y / x), 4)


def paired_decomposition(shared: list[dict], own: list[dict]) -> dict:
    """同狀態成對：兩種推演都有 wc 的決策，Δlog10 wc＝Δlog10 ΔJ − Δlog10 P。"""
    pairs = [(s, o) for s, o in zip(shared, own) if s["wc"] is not None and o["wc"] is not None]
    both_category = {}
    for s, o in zip(shared, own):
        key = f"{s['category']}|{o['category']}"
        both_category[key] = both_category.get(key, 0) + 1
    if not pairs:
        return {"decisions_both": 0, "category_pairs": both_category}
    a = np.array([math.log10(o["dJ"]) - math.log10(s["dJ"]) for s, o in pairs])
    b = np.array([math.log10(o["P"]) - math.log10(s["P"]) for s, o in pairs])
    d = a - b
    var = float(np.var(d))
    cov = float(np.cov(a, b, bias=True)[0, 1])
    return {"decisions_both": len(pairs), "category_pairs": both_category,
            "mean_dlog10_wc": round(float(np.mean(d)), 4), "median_dlog10_wc": round(float(np.median(d)), 4),
            "mean_dJ_part": round(float(np.mean(a)), 4), "mean_P_part": round(float(-np.mean(b)), 4),
            "median_dlog10_dJ": round(float(np.median(a)), 4), "median_dlog10_P": round(float(np.median(b)), 4),
            "own_higher_wc": int(np.sum(d > 0)), "own_lower_wc": int(np.sum(d < 0)), "equal_wc": int(np.sum(d == 0)),
            "variance_share": None if var == 0.0 else {
                "dJ": round(float(np.var(a)) / var, 4), "P": round(float(np.var(b)) / var, 4),
                "covariance": round(-2.0 * cov / var, 4)},
            "wilcoxon_p": None if not np.any(d) else round(float(stats.wilcoxon(d).pvalue), 6)}


def _changed(items: list[dict], w: float) -> float:
    pool = [i for i in items if not i["category"].startswith("no_feasible")]
    return sum(1 for i in pool if i["free_win"] or (i["wc"] is not None and i["wc"] > w)) / max(len(pool), 1)


def matched_weights(shared: list[dict], own: list[dict]) -> dict:
    """逐條推演需要多大的 w，單步改變選擇的決策比例才與共用推演在 w=50／300／3000 時相同。"""
    candidates = np.unique([i["wc"] for i in own if i["wc"] is not None])
    out = {}
    for w in WEIGHTS:
        target = _changed(shared, w)
        # 比例隨 w 遞減；取最小的 w（以 wc 值為斷點），使逐條的比例不超過目標。
        hit = next((float(c) for c in candidates if _changed(own, float(c)) <= target), None)
        out[f"w{w:g}"] = {"shared_fraction": round(target, 4), "per_candidate_weight": None if hit is None
                          else round(hit, 2), "per_candidate_fraction_at_same_w": round(_changed(own, w), 4)}
    return out


def composition(records: list[dict], shared: list[dict], own: list[dict]) -> dict:
    """同狀態：兩種推演的分類交叉、J* 差、新增可勝出決策的成因，以及兩者都有 wc 時的邊際分佈。"""
    def pct(values):
        return _pct(values)
    j_diff = np.array([r["modes"]["per_candidate"]["best"] - r["modes"]["shared"]["best"] for r in records
                       if r["modes"]["shared"]["best"] is not None and r["modes"]["per_candidate"]["best"] is not None])
    added = [(r, o) for r, s, o in zip(records, shared, own) if s["category"] == "never_cheaper"
             and o["category"] == "critical"]
    added_j = np.array([r["modes"]["per_candidate"]["best"] - r["modes"]["shared"]["best"] for r, _ in added])
    added_j0 = np.array([min(x[2] for x in r["modes"]["per_candidate"]["rows"])
                         - min(x[2] for x in r["modes"]["shared"]["rows"]) for r, _ in added])
    both = [(s, o) for s, o in zip(shared, own) if s["wc"] is not None and o["wc"] is not None]
    d = np.array([math.log10(o["wc"]) - math.log10(s["wc"]) for s, o in both])
    return {
        "J_star_per_candidate_minus_shared": {
            "decisions": int(j_diff.size), "higher": int(np.sum(j_diff > 1e-6)), "lower": int(np.sum(j_diff < -1e-6)),
            "same": int(np.sum(np.abs(j_diff) <= 1e-6)), "percentiles": pct(j_diff)},
        "added_critical_from_never_cheaper": {
            "decisions": len(added), "wc": pct([o["wc"] for _, o in added]),
            "J_star_higher": int(np.sum(added_j > 1e-6)), "J_star_diff_median": None if not added else
            round(float(np.median(added_j)), 4),
            "min_J0_lower": int(np.sum(added_j0 < -1e-6)), "min_J0_diff_median": None if not added else
            round(float(np.median(added_j0)), 4)},
        "lost_critical": {"decisions": sum(1 for s, o in zip(shared, own) if s["wc"] is not None and o["wc"] is None),
                          "shared_wc": pct([s["wc"] for s, o in zip(shared, own)
                                            if s["wc"] is not None and o["wc"] is None])},
        "both_critical": {"decisions": len(both), "shared_wc": pct([s["wc"] for s, _ in both]),
                          "per_candidate_wc": pct([o["wc"] for _, o in both]),
                          "abs_dlog10_within_0.05": int(np.sum(np.abs(d) <= 0.05)),
                          "abs_dlog10_over_0.5": int(np.sum(np.abs(d) > 0.5)),
                          "dlog10_percentiles": pct(d)},
    }


def _boot_closed(per_episode: dict[str, dict[str, list[dict]]]) -> dict:
    """閉迴路：以場景為單位重抽（兩種推演同一組場景），wc 四分位數的逐條／共用比值的 95% CI。"""
    episodes = sorted(per_episode["shared"])
    rng = np.random.default_rng(BOOT_SEED)
    values = {m: [np.array([i["wc"] for i in per_episode[m][e] if i["wc"] is not None]) for e in episodes]
              for m in MODES}
    out = {q: [] for q in (25, 50, 75)}
    own_q = {q: [] for q in (25, 50, 75)}
    for _ in range(BOOTSTRAP):
        pick = rng.integers(0, len(episodes), len(episodes))
        s = np.concatenate([values["shared"][k] for k in pick])
        o = np.concatenate([values["per_candidate"][k] for k in pick])
        if s.size == 0 or o.size == 0:
            continue
        for q in out:
            ps, po = np.percentile(s, q), np.percentile(o, q)
            out[q].append(po / ps)
            own_q[q].append(po)
    return {f"p{q}": {"ratio_ci": [round(float(v), 4) for v in np.percentile(out[q], [2.5, 97.5])],
                      "per_candidate_ci": [round(float(v), 3) for v in np.percentile(own_q[q], [2.5, 97.5])]}
            for q in out}


def _boot_paired(pairs_by_episode: dict[str, np.ndarray]) -> list[float] | None:
    episodes = [e for e, v in pairs_by_episode.items()]
    if not episodes:
        return None
    rng = np.random.default_rng(BOOT_SEED)
    medians = []
    for _ in range(BOOTSTRAP):
        pick = rng.integers(0, len(episodes), len(episodes))
        values = np.concatenate([pairs_by_episode[episodes[k]] for k in pick])
        if values.size:
            medians.append(np.median(values))
    return [round(float(v), 4) for v in np.percentile(medians, [2.5, 97.5])]


# ---------- 彙整 ----------

def _load_all() -> dict[str, dict[str, dict]]:
    out = {driver: {} for driver in DRIVERS}
    for driver in DRIVERS:
        for path in sorted((CAL / driver).glob("pv-*.json")):
            out[driver][path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return out


def summarize() -> dict:
    data = _load_all()
    episodes = [s["episode"] for s in scenarios()]
    missing = [f"{d}/{e}" for d in DRIVERS for e in episodes if e not in data[d]]
    old_runs, old_cal = _old_runs(), _old_calibration()
    checks = {d: {e: episode_checks(r, old_runs, old_cal) for e, r in data[d].items()} for d in DRIVERS}
    check_summary = {
        d: {"episodes": len(v),
            "closed_loop_identical": sum(all(c[k] for k in ("relative_gap", "collision_steps", "body_contact_steps",
                                                            "decisions_identical")) for c in v.values()),
            "own_mode_best_mismatch": sum(c["own_mode_best_mismatch"] for c in v.values()),
            "row0_max_diff": max([c["row0_max_diff"] for c in v.values() if c["row0_max_diff"] is not None],
                                 default=None)}
        for d, v in checks.items()}
    check_summary["shared"]["vs_1228_mismatched_decisions"] = sum(
        c["vs_1228"]["mismatched_decisions"] for c in checks["shared"].values())
    check_summary["shared"]["vs_1228_same_times"] = sum(c["vs_1228"]["same_times"] for c in checks["shared"].values())

    # (駕駛, 推演) → 每場的逐決策結果
    table = {(d, m): {e: critical(data[d][e]["shadow"], m) for e in episodes if e in data[d]}
             for d in DRIVERS for m in MODES}
    flat = {key: [i for e in episodes for i in value.get(e, [])] for key, value in table.items()}
    stats_by = {f"{d}_driver/{m}_shadow": describe(items) for (d, m), items in flat.items()}

    shared_closed, own_closed = flat[("shared", "shared")], flat[("per_candidate", "per_candidate")]
    repro = describe(shared_closed)
    reproduction = {k: {"new": repro[k] if k != "critical_weight_p10_25_50_75_90" else
                        [round(float(v), 2) for v in np.percentile([i["wc"] for i in shared_closed if i["wc"] is not None], PERCENTILES)], "12/28": ref}
                    for k, ref in REFERENCE_1228.items()}
    for value in reproduction.values():
        value["same"] = value["new"] == value["12/28"]

    own_stats = describe(own_closed)
    q_own = own_stats["critical"]["wc"]
    q_shared = repro["critical"]["wc"]
    recommended = {"per_candidate_closed_loop_p25_50_75": [q_own[1], q_own[2], q_own[3]],
                   "recommended_weights": [_one_sig(v) for v in (q_own[1], q_own[2], q_own[3])],
                   "shared_closed_loop_p25_50_75": [q_shared[1], q_shared[2], q_shared[3]],
                   "shared_h0.3_one_sig": [_one_sig(v) for v in (q_shared[1], q_shared[2], q_shared[3])],
                   "current_weights": list(WEIGHTS)}
    same_state = {}
    for d in DRIVERS:
        s_items, o_items = flat[(d, "shared")], flat[(d, "per_candidate")]
        own_same = describe(o_items)["critical"]["wc"]
        recommended[f"per_candidate_same_state_{d}_driver_p25_50_75"] = [own_same[1], own_same[2], own_same[3]]
        by_episode = {}
        for e in episodes:
            if e not in data[d]:
                continue
            ps = [(s, o) for s, o in zip(table[(d, "shared")][e], table[(d, "per_candidate")][e])
                  if s["wc"] is not None and o["wc"] is not None]
            by_episode[e] = np.array([math.log10(o["wc"]) - math.log10(s["wc"]) for s, o in ps])
        records = [r for e in episodes if e in data[d] for r in data[d][e]["shadow"]]
        same_state[f"{d}_driver"] = {**paired_decomposition(s_items, o_items),
                                     "median_dlog10_wc_ci": _boot_paired(by_episode),
                                     "composition": composition(records, s_items, o_items),
                                     "matched_weights": matched_weights(s_items, o_items)}
    pooled_s = flat[("shared", "shared")] + flat[("per_candidate", "shared")]
    pooled_o = flat[("shared", "per_candidate")] + flat[("per_candidate", "per_candidate")]
    same_state["pooled"] = paired_decomposition(pooled_s, pooled_o)

    summary = {
        "t_hard": HARD, "weights": list(WEIGHTS), "episodes": len(episodes), "missing": missing,
        "checks": check_summary, "reproduces_1228_h0.3": reproduction,
        "stats": stats_by,
        "closed_loop": {"unpaired_decomposition": unpaired_decomposition(shared_closed, own_closed),
                        "matched_weights": matched_weights(shared_closed, own_closed),
                        "bootstrap": _boot_closed({"shared": table[("shared", "shared")],
                                                   "per_candidate": table[("per_candidate", "per_candidate")]})},
        "same_state": same_state, "recommended": recommended,
    }
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    _write_csv(table, episodes)
    plot(summary, flat)
    print(json.dumps({"missing": len(missing), "checks": check_summary,
                      "reproduction_same": all(v["same"] for v in reproduction.values()),
                      "recommended": recommended}, indent=1))
    return summary


def _write_csv(table, episodes) -> None:
    with (HERE / "per_decision.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("driver", "shadow", "episode", "t", "gp_used", "category", "softened", "p_zero_softened",
                         "free_win", "wc", "dJ", "P"))
        for (d, m), by_episode in table.items():
            for e in episodes:
                for i in by_episode.get(e, []):
                    writer.writerow((d, m, e, i["t"], int(i["gp_used"]), i["category"], i["softened"],
                                     i["p_zero_softened"], int(i["free_win"]),
                                     *("" if i[k] is None else f"{i[k]:.6g}" for k in ("wc", "dJ", "P"))))


# ---------- 圖 ----------

BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#666666", "#1a1a1a", "#666666"
COLORS = {"shared": BLUE, "per_candidate": ORANGE}
LABELS = {"shared": "shared rollout", "per_candidate": "per-candidate rollout"}


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8, which="major")
    ax.set_axisbelow(True)


def _weight_lines(ax, recommended, top=True) -> None:
    for w in WEIGHTS:
        ax.axvline(w, color=GRAY, linewidth=1.0, linestyle="--", zorder=1)
        if top:
            ax.text(w, 1.0, f" w={w:g}", transform=ax.get_xaxis_transform(), color=MUTED, fontsize=8,
                    va="bottom", ha="left")
    for w in recommended:
        ax.axvline(w, color=ORANGE, linewidth=1.0, linestyle=":", zorder=1)


def _ecdf(ax, values, color, label, style="-") -> None:
    values = np.sort(np.asarray(values, dtype=float))
    if values.size:
        ax.step(values, np.arange(1, values.size + 1) / values.size, where="post", color=color, linewidth=2,
                linestyle=style, label=label)


def plot(summary: dict, flat: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rec = summary["recommended"]["recommended_weights"]
    wc = {m: [i["wc"] for i in flat[(m, m)] if i["wc"] is not None] for m in MODES}

    # 1. 閉迴路 wc 直方圖（對數）
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bins = np.logspace(-2, 7, 46)
    for m in MODES:
        ax.hist(wc[m], bins=bins, histtype="step", linewidth=2, color=COLORS[m],
                label=f"{LABELS[m]} (n={len(wc[m])})")
    ax.set_xscale("log")
    _weight_lines(ax, rec)
    _style(ax)
    ax.set_xlabel("critical weight w_c (m), log scale", color=MUTED)
    ax.set_ylabel("decisions", color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Critical weight per decision, closed-loop calibration (each rollout drives itself, T_hard 0.3 s)",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    ax.text(0.99, 0.80, "dashed: current w\ndotted: per-candidate quartiles (1 s.f.)", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(HERE / "critical_weight_hist.png", dpi=150)
    plt.close(fig)

    # 2. CDF：閉迴路＋同狀態（每個駕駛一格）
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    panels = (("closed loop (own driver)", [(m, flat[(m, m)]) for m in MODES]),
              ("same state, shared driver", [(m, flat[("shared", m)]) for m in MODES]),
              ("same state, per-candidate driver", [(m, flat[("per_candidate", m)]) for m in MODES]))
    for ax, (title, series) in zip(axes, panels):
        for m, items in series:
            _ecdf(ax, [i["wc"] for i in items if i["wc"] is not None], COLORS[m], LABELS[m])
        ax.set_xscale("log")
        _weight_lines(ax, rec, top=False)
        _style(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("critical weight w_c (m), log scale", color=MUTED)
    axes[0].set_ylabel("cumulative fraction of decisions with w_c", color=MUTED)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Cumulative distribution of the critical weight (dashed: w = 50 / 300 / 3000; "
                 "dotted: recommended per-candidate weights)", x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(HERE / "critical_weight_cdf.png", dpi=150)
    plt.close(fig)

    # 3. 臨界候選的 ΔJ 與 P
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, key, label in ((axes[0], "dJ", "cost gap J* − J0 (m)"), (axes[1], "P", "intrusion cost P (1/N)Σe²")):
        for m in MODES:
            _ecdf(ax, [i[key] for i in flat[(m, m)] if i[key] is not None], COLORS[m], LABELS[m] + ", closed loop")
            _ecdf(ax, [i[key] for i in flat[("shared" if m == "per_candidate" else "per_candidate", m)]
                       if i[key] is not None], COLORS[m], LABELS[m] + ", other driver", style=":")
        ax.set_xscale("log")
        _style(ax)
        ax.set_xlabel(label + ", log scale", color=MUTED)
    axes[0].set_ylabel("cumulative fraction", color=MUTED)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Components of the critical weight, w_c = (J* − J0) / P, for the deciding candidate",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(HERE / "components.png", dpi=150)
    plt.close(fig)

    # 4. 各權重下改變選擇的決策比例
    fig, ax = plt.subplots(figsize=(9, 4.2))
    groups = (("closed loop", "shared_driver/shared_shadow", "per_candidate_driver/per_candidate_shadow"),
              ("same state,\nshared driver", "shared_driver/shared_shadow", "shared_driver/per_candidate_shadow"),
              ("same state,\nper-cand. driver", "per_candidate_driver/shared_shadow",
               "per_candidate_driver/per_candidate_shadow"))
    width, x = 0.13, 0
    ticks, ticklabels = [], []
    for title, s_key, o_key in groups:
        for k, w in enumerate(WEIGHTS):
            for j, (m, key) in enumerate((("shared", s_key), ("per_candidate", o_key))):
                pos = x + k * 2.4 * width + j * width
                value = summary["stats"][key]["changed_fraction"][f"w{w:g}"] * 100
                ax.bar(pos, value, width * 0.92, color=COLORS[m], label=LABELS[m] if x == 0 and k == 0 else None)
                ax.text(pos, value + 0.8, f"{value:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
            ticks.append(x + k * 2.4 * width + width / 2)
            ticklabels.append(f"w{w:g}")
        ax.text(x + 2.4 * width + width / 2, -0.17, title, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=9, color=INK)
        x += 3 * 2.4 * width + 0.25
    ax.set_xticks(ticks, ticklabels)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("decisions whose choice changes (%)", color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Share of attacker-behind decisions (with a feasible candidate) where staged avoidance "
                 "changes the single-step choice", x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.subplots_adjust(bottom=0.24, top=0.9, left=0.08, right=0.98)
    fig.savefig(HERE / "switch_fraction.png", dpi=150)
    plt.close(fig)


# ---------- 自測 ----------

def selftest() -> None:
    def rec(best, rows):
        return {"t": 0.0, "gp_used": True, "modes": {"shared": {"best": best, "rows": rows}}}
    records = [rec(10.0, [[0.0, None, 8.0, 0.01], [0.3, None, 9.0, 0.1]]),   # w* 200、10 → wc 200
               rec(10.0, [[0.0, None, 11.0, 0.01]]),                       # 不更便宜
               rec(10.0, [[0.0, None, 9.0, 0.0]]),                         # 免懲罰勝出
               rec(None, [[0.0, None, 9.0, 0.2]]),                         # 無可行、可救
               rec(5.0, [])]                                               # 沒有軟化候選
    items = critical(records, "shared")
    assert [i["category"] for i in items] == ["critical", "never_cheaper", "free_win_only", "no_feasible_rescued",
                                              "no_softened"], items
    assert abs(items[0]["wc"] - 200.0) < 1e-9 and abs(items[0]["dJ"] - 2.0) < 1e-9 and items[0]["P"] == 0.01
    d = describe(items)
    assert d["decisions_with_feasible"] == 4
    assert d["changed_count"] == {"w50": 2, "w300": 1, "w3000": 1}, d["changed_count"]
    s = [{"wc": 100.0, "dJ": 1.0, "P": 0.01, "category": "critical"}]
    o = [{"wc": 1000.0, "dJ": 2.0, "P": 0.002, "category": "critical"}]
    p = paired_decomposition(s, o)
    assert abs(p["mean_dlog10_wc"] - 1.0) < 1e-4
    assert abs(p["mean_dJ_part"] + p["mean_P_part"] - 1.0) < 1e-3
    assert abs(p["mean_dJ_part"] - math.log10(2.0)) < 1e-4
    assert _one_sig(48.815) == 50.0 and _one_sig(269.689) == 300.0 and _one_sig(2868.665) == 3000.0
    print("selftest ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    sub.add_parser("check")
    p_drive = sub.add_parser("drive")
    p_drive.add_argument("--workers", type=int, default=24)
    sub.add_parser("summarize")
    args = parser.parse_args()
    if args.command == "selftest":
        selftest()
    elif args.command == "check":
        check()
    elif args.command == "drive":
        drive(args.workers)
    else:
        summarize()
