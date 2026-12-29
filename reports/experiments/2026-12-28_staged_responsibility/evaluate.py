"""paper_rollout_overtake 的分段式避撞限制：0～T_hard 硬剔除，T_hard～1 s 改為橢圓侵入平方的成本。

負責的對象（overlap_rule：重疊中或自車在後），逐點 g_k = b²(ρ_k² − 1)，ρ_k 是兩車中心差在對方車身座標下
以橢圓半軸 a、b 正規化的距離（main：0.65／0.45 m）。侵入 e_k = max(0, 1 − ρ_k)。
  - t_k ≤ T_hard（k≥1）：g_k < 0 即剔除（同原版）。
  - t_k > T_hard：不剔除，P = (1/N)·Σ_{t_k>T_hard} e_k²，N 為時域內 k≥1 的點數；成本加 w·P（w 單位 m）。
T_hard = 1.0（時域長）時沒有軟段，行為與原版完全相同。其餘設定同 12/08 決策週期實驗的 paper 0.05 s：
RBF paper_gp_v1、共用推演、只用平均、ellipse_sigma 0、並排獎勵 0、進度 4、安全 0、換目標 0。

    python evaluate.py selftest                         ρ 換算的手算核對
    python evaluate.py calibrate [--shard i/n]          原版閉迴路＋影子評估（T_hard 0.3／0.5、w=0），寫入 calibration/
    python evaluate.py calibrate-main                   同上，main 預設場景
    python evaluate.py weights                          由影子評估算 break-even 權重，寫入 calibration.json；並核對原版重現
    python evaluate.py run --hard 0.3 --weight W [--shard i/n]   20 組，寫入 runs/
    python evaluate.py main --hard 0.3 --weight W                main 預設場景，寫入 runs_main/
    python evaluate.py summarize                        summary.json、per_episode.csv、staged_responsibility.png
    python evaluate.py official [--hard H --weight W] --episode <main|pv-000|…>
                                                        用 strategy/ 的正式欄位（hard_horizon、soft_violation_weight）重跑，寫入 official/
    python evaluate.py official-check                   正式版與實驗版（原版為 12/08）逐項比對，寫入 official_check.json
"""

import argparse
import csv
from dataclasses import dataclass, fields, replace
import importlib.util
import json
import math
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
BASE = EXPERIMENTS / "2026-12-08_decision_period"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dp = _load_module("decision_period_evaluate", BASE / "evaluate.py")  # 連帶載入 alongside_reward、current_setup 與 main
pc = _load_module("per_candidate_evaluate", EXPERIMENTS / "2026-12-09_per_candidate_rollout" / "evaluate.py")

import numpy as np  # noqa: E402

import main  # noqa: E402
import strategy.assignment as assignment  # noqa: E402
from core.track_geometry import track_length  # noqa: E402
from core.vehicle_state import VehicleState  # noqa: E402
from strategy.collision_check import PredictedCollision, PredictedVehicle, states_at_times  # noqa: E402
from strategy.paper_rollout_overtaking import PaperRolloutOvertakingStrategy  # noqa: E402
from strategy.relative_overtaking import RelativeCandidate  # noqa: E402
from strategy.responsibility import (  # noqa: E402
    PairPrediction, ResponsibilityResult, center_gap_now, collision_length, leader_penalty,
    responsibility_constraint,
)

RBF = "models/compact/paper_gp_v1.npz"
PERIOD = 0.05
INTERVAL = 0.06          # 週期 0.05 s 在 0.02 s 模擬步上實際每 0.06 s 決策一次
SHADOW_HARD = (0.3, 0.5)  # 校準時影子評估的切點
TOLERANCE = 1e-9


def run_name(hard: float, weight: float) -> str:
    return "paper" if hard >= 1.0 - TOLERANCE else f"staged_h{hard:g}_w{weight:g}"


@dataclass(frozen=True)
class StagedCandidate(RelativeCandidate):
    """軟段有侵入的可行候選：soft_raw＝P（未加權），soft_cost＝w·P，soft_depth＝軟段最深侵入，soft_first＝第一次侵入時間。"""

    soft_cost: float = 0.0
    soft_raw: float = 0.0
    soft_depth: float = 0.0
    soft_first: float | None = None

    @property
    def total_cost(self) -> float:
        return super().total_cost + self.soft_cost


class StagedPaper(PaperRolloutOvertakingStrategy):
    t_hard = 1.0
    weight = 0.0
    calibrate = False
    records: list = []   # 每場執行前換成新串列

    # ---------- 分段避撞 ----------
    def _staged(self) -> bool:
        return self.t_hard < self.config.prediction_horizon - TOLERANCE

    def _responsibility_result(self, vehicle, prediction, others, track):
        self._soft = None
        config = self.config.responsibility
        if not self._staged() or config is None or not others:
            return super()._responsibility_result(vehicle, prediction, others, track)
        if not config.overlap_rule or config.shape != "ellipse":
            raise ValueError("staged responsibility assumes overlap_rule and shape='ellipse' (main 設定)")
        length = track_length(track)
        pairs = [PairPrediction(other.vehicle_id, other.geometry,
                                states_at_times(self.last_other_predictions[other.vehicle_id], prediction.times),
                                self._relative_progress(vehicle, other, prediction, length),
                                self._pair_uncertainty(other.vehicle_id, prediction.times))
                 for other in others]
        times = np.asarray(prediction.times, dtype=float)
        future = np.arange(len(times)) >= 1
        hard = future & (times <= self.t_hard + TOLERANCE)
        soft = future & ~hard
        count = int(np.sum(future))
        lateral = config.ellipse_lateral
        violation, free, raw, depth, first = None, [], 0.0, 0.0, None
        for pair in sorted(pairs, key=lambda item: item.vehicle_id):
            half_sum = (collision_length(vehicle.geometry) + collision_length(pair.geometry)) / 2.0
            if center_gap_now(vehicle.geometry, pair) <= -half_sum:
                free.append(pair)   # 自車已完全領先：不負責，只計 leader 懲罰（同原版）
                continue
            if pair.uncertainty is not None:
                raise ValueError("staged responsibility assumes no position uncertainty (ellipse_sigma=0)")
            values = responsibility_constraint(prediction.states, vehicle.geometry, pair, config, use_bound=False)
            hit = np.flatnonzero(hard & (values < 0.0))
            if hit.size:
                time = float(times[hit[0]])
                if violation is None or time < violation.time_seconds:
                    violation = PredictedCollision(pair.vehicle_id, time, kind="responsibility")
                continue
            rho = np.sqrt(np.maximum(1.0 + values / lateral**2, 0.0))
            intrusion = np.where(soft, np.maximum(1.0 - rho, 0.0), 0.0)
            raw += float(np.sum(intrusion**2)) / count
            if np.any(intrusion > 0.0):
                depth = max(depth, float(np.max(intrusion)))
                at = float(times[np.flatnonzero(intrusion > 0.0)[0]])
                first = at if first is None else min(first, at)
        self._soft = (raw, depth, first)
        return ResponsibilityResult(violation, sum(leader_penalty(prediction.states, vehicle.geometry, pair, config)
                                                   for pair in free))

    def _evaluate_candidate(self, vehicle, track, target_d, gap, obstacles, others=(), speed_limit=None):
        self._soft = None
        candidate = super()._evaluate_candidate(vehicle, track, target_d, gap, obstacles, others,
                                                speed_limit=speed_limit)
        if self._soft is None or not candidate.feasible:
            return candidate
        raw, depth, first = self._soft
        values = {item.name: getattr(candidate, item.name) for item in fields(RelativeCandidate)}
        return StagedCandidate(**values, soft_cost=self.weight * raw, soft_raw=raw, soft_depth=depth,
                               soft_first=first)

    def _cost_terms(self, candidate):
        terms = super()._cost_terms(candidate)
        if self._staged() and candidate.feasible:
            terms += (("soft_violation", getattr(candidate, "soft_cost", 0.0)),)
        return terms

    # ---------- 紀錄與影子評估 ----------
    def update(self, vehicle, others, track, time_seconds):
        self._context = (others, track)
        try:
            return super().update(vehicle, others, track, time_seconds)
        finally:
            self._context = None

    def _snapshot(self, vehicle, time_seconds, best):
        if best is not None and self.target_state is not None:
            feasible = [c for c in self.last_candidates if c.feasible]
            penalized = [c for c in feasible if getattr(c, "soft_raw", 0.0) > 0.0]
            record = {"t": round(time_seconds, 3), "gap": round(self.target_state.gap, 4),
                      "chosen": [best.maneuver.target_d, best.speed_limit], "feasible": len(feasible),
                      "chosen_soft_raw": round(getattr(best, "soft_raw", 0.0), 6) if best.feasible else None,
                      "chosen_soft_depth": round(getattr(best, "soft_depth", 0.0), 4) if best.feasible else None,
                      "chosen_soft_first": getattr(best, "soft_first", None) if best.feasible else None,
                      "penalized": [[c.maneuver.target_d, c.speed_limit, round(c.soft_raw, 6), round(c.soft_depth, 4)]
                                    for c in penalized]}
            if self.calibrate:
                record["shadow"] = self._shadow(vehicle, best)
            self.records.append(record)
        return super()._snapshot(vehicle, time_seconds, best)

    def _shadow(self, vehicle, best) -> dict:
        """不影響行為：以 T_hard 0.3／0.5、w=0 重評所有候選；列出原版被剔除、軟化後可行者的 J₀ 與 P。"""
        others, track = self._context
        obstacles = tuple(PredictedVehicle(o.vehicle_id, o.geometry, self.last_other_predictions[o.vehicle_id])
                          for o in others)
        chosen = None if not best.feasible else round(best.total_cost, 6)
        result = {"chosen_cost": chosen}
        try:
            for hard in SHADOW_HARD:
                self.t_hard, self.weight = hard, 0.0
                rows = []
                for original in self.last_candidates:
                    if original.feasible:
                        continue
                    again = self._evaluate_candidate(vehicle, track, original.maneuver.target_d,
                                                     self.target_state.gap, obstacles, others,
                                                     speed_limit=original.speed_limit)
                    if again.feasible:
                        rows.append([again.maneuver.target_d, again.speed_limit, round(again.total_cost, 6),
                                     round(getattr(again, "soft_raw", 0.0), 6)])
                result[f"h{hard:g}"] = rows
        finally:
            self.__dict__.pop("t_hard", None)   # 拿掉實例屬性，回到類別上的原版設定
            self.__dict__.pop("weight", None)
        return result


def run_one(scenario: dict, hard: float, weight: float, calibrate: bool = False) -> dict:
    records: list = []
    staged = type("StagedRun", (StagedPaper,), {"t_hard": hard, "weight": weight, "calibrate": calibrate,
                                                 "records": records})
    with patch.multiple(main, PAPER_GP_MODEL_PATH=RBF), \
            patch.object(assignment, "PaperRolloutOvertakingStrategy", staged):
        result = dp.run_one("paper", scenario, PERIOD)
    result["strategy"] = run_name(hard, weight)
    result["staged"] = {"t_hard": hard, "weight": weight, "calibrate": calibrate}
    result["staged_records"] = records
    return result


def main_scenario() -> dict:
    return pc.main_scenario()


def _chosen(shard: str) -> list[dict]:
    index, count = (int(part) for part in shard.split("/"))
    track_len = dp.base.track_length(main.create_demo_track())
    return [item for number, item in enumerate(dp.base.scenarios(track_len)) if number % count == index]


def run(hard: float, weight: float, shard: str, calibrate: bool = False) -> None:
    index, count = (int(part) for part in shard.split("/"))
    name, results = run_name(hard, weight), []
    for scenario in _chosen(shard):
        results.append(run_one(scenario, hard, weight, calibrate))
        print(f"{name} {scenario['episode']} done in {results[-1]['wall_seconds']:.0f} s", flush=True)
    folder = HERE / ("calibration" if calibrate else "runs")
    dp._write(folder / f"{name}_p{PERIOD:g}_{index}of{count}.json", name, PERIOD, results)


def run_main_scene(hard: float, weight: float, calibrate: bool = False) -> None:
    name = run_name(hard, weight)
    result = run_one(main_scenario(), hard, weight, calibrate)
    folder = HERE / ("calibration_main" if calibrate else "runs_main")
    dp._write(folder / f"{name}_p{PERIOD:g}.json", name, PERIOD, [result])
    print(f"main {name}: {json.dumps(dp.episode_metrics(result))}", flush=True)


# ---------- 核對與權重 ----------

def selftest() -> None:
    """兩車同向（yaw 0）：並排橫向中心距 0.40 m → ρ=0.40/0.45；同線縱向 0.60 m → ρ=0.60/0.65。"""
    geometry = main.VEHICLE_GEOMETRY
    config = main.RESPONSIBILITY_CONFIG
    origin = VehicleState(0.0, 0.0, 0.0, 4.0)
    report = {}
    for name, own, expected in (("side_by_side_0.40", VehicleState(0.0, 0.40, 0.0, 4.0), 0.40 / 0.45),
                                ("in_line_0.60", VehicleState(-0.60, 0.0, 0.0, 4.0), 0.60 / 0.65)):
        pair = PairPrediction("other", geometry, (origin,), np.zeros(1))
        values = responsibility_constraint((own,), geometry, pair, config, use_bound=False)
        rho = math.sqrt(1.0 + float(values[0]) / config.ellipse_lateral**2)
        report[name] = {"rho": round(rho, 6), "expected": round(expected, 6), "intrusion": round(1.0 - rho, 4),
                        "ok": abs(rho - expected) < 1e-9}
    print(json.dumps(report, indent=2))
    if not all(item["ok"] for item in report.values()):
        raise SystemExit("selftest failed")


def _load(folder: Path) -> dict[tuple[str, float], dict[str, dict]]:
    return dp._load(folder)


def _critical_weights(items: list[dict]) -> dict:
    """每個攻方在後的決策：軟化後可行的候選 i，J₀_i < J* 時 w*_i = (J* − J₀_i)/P_i；
    決策的臨界權重 w_c = max_i w*_i（權重低於它，單步選擇就會改變）。P=0 且 J₀<J* 的候選不受權重影響，另計。"""
    result = {}
    for hard in SHADOW_HARD:
        critical, free_wins, any_soft, decisions, no_feasible_rescued = [], 0, 0, 0, 0
        for item in items:
            for record in item["staged_records"]:
                if record["gap"] <= 0.0:
                    continue
                decisions += 1
                shadow = record["shadow"]
                rows = shadow[f"h{hard:g}"]
                any_soft += bool(rows)
                chosen = shadow["chosen_cost"]
                if chosen is None:
                    no_feasible_rescued += bool(rows)
                    continue
                winners = [(chosen - cost) / raw for _, _, cost, raw in rows if cost < chosen and raw > 0.0]
                free_wins += any(cost < chosen and raw == 0.0 for _, _, cost, raw in rows)
                if winners:
                    critical.append(max(winners))
        result[f"h{hard:g}"] = {
            "decisions_behind": decisions, "decisions_with_softened_candidates": any_soft,
            "decisions_where_softened_could_win": len(critical),
            "decisions_softened_wins_without_penalty": free_wins,
            "no_feasible_decisions_with_softened_candidate": no_feasible_rescued,
            "critical_weight_p10_25_50_75_90": None if not critical else
            [round(float(v), 2) for v in np.percentile(critical, [10, 25, 50, 75, 90])],
            "_values": critical}
    return result


def weights() -> None:
    items = [item for runs in _load(HERE / "calibration").values() for item in runs.values()]
    critical = _critical_weights(items)
    pooled = np.concatenate([np.asarray(value.pop("_values")) for value in critical.values()])
    quartiles = np.percentile(pooled, [25, 50, 75])
    report = {"episodes": len(items), "shadow": critical,
              "pooled_critical_weight_p25_50_75": [round(float(v), 3) for v in quartiles],
              "chosen_weights": [float(f"{float(v):.1g}") for v in quartiles],   # 一位有效數字
              "reference_cost_m": {}, "reproduces_12_08": reproduction_check()}
    for weight in report["chosen_weights"]:
        # 參考侵入：0.1 持續整個軟段（0.3 切點 35 點、0.5 切點 25 點）；0.34 持續 0.4 s（20 點）。N=50。
        report["reference_cost_m"][f"w{weight:g}"] = {
            "e0.1_whole_soft_h0.3": round(weight * 0.1**2 * 35 / 50, 4),
            "e0.1_whole_soft_h0.5": round(weight * 0.1**2 * 25 / 50, 4),
            "e0.34_for_0.4s": round(weight * 0.34**2 * 20 / 50, 4)}
    (HERE / "calibration.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def reproduction_check() -> dict:
    """校準（T_hard=1.0）閉迴路須與 12/08 paper_p0.05 逐項相同。"""
    report = {}
    for scope, mine, theirs in (("paired_20", "calibration", "runs"), ("main_scene", "calibration_main", "runs_main")):
        new = _load(HERE / mine).get(("paper", PERIOD), {})
        old = dp._load(BASE / theirs).get(("paper", PERIOD), {})
        same = [all(new[e][key] == old[e][key] for key in ("relative_gap", "collision_steps", "body_contact_steps"))
                and [d["target_d"] for d in new[e]["decisions"]] == [d["target_d"] for d in old[e]["decisions"]]
                for e in new if e in old]
        report[scope] = {"compared": len(same), "identical": int(sum(same))}
    return report


# ---------- 彙整 ----------

def _soft_metrics(item: dict, lead_t: float | None) -> dict:
    """首次領先前：選中候選帶軟段侵入的決策、可行候選中帶侵入者；換邊中「原側同速度候選帶侵入仍可行」者。"""
    records = item.get("staged_records", [])
    before = [r for r in records if lead_t is None or r["t"] < lead_t]
    chosen = [r for r in before if r["chosen_soft_raw"]]
    decisions = [d for d in item["decisions"] if lead_t is None or d["t"] < lead_t]
    by_t = {r["t"]: r for r in records}
    kept_penalized = 0
    for previous, current in zip(decisions, decisions[1:]):
        if current["target_d"] == previous["target_d"] or dp.ev._side(previous["target_d"]) * dp.ev._side(
                current["target_d"]) >= 0:
            continue
        record = by_t.get(current["t"])
        if record is None:
            continue
        kept_penalized += any(c[0] == previous["target_d"] and c[1] == current["speed_limit"]
                              for c in record["penalized"])
    return {"chosen_soft_decisions_before_lead": len(chosen),
            "chosen_soft_depth_values": [r["chosen_soft_depth"] for r in chosen],
            "chosen_soft_first_values": [r["chosen_soft_first"] for r in chosen],
            "chosen_soft_deep_before_lead": sum(r["chosen_soft_depth"] >= 0.1 for r in chosen),
            "side_switches_same_speed_penalized_before_lead": kept_penalized}


def summarize() -> None:
    sources = {"paired_20": dict(dp._load(BASE / "runs")), "main_scene": dict(dp._load(BASE / "runs_main"))}
    sources = {scope: {key: value for key, value in loaded.items() if key[1] == PERIOD}
               for scope, loaded in sources.items()}
    sources["paired_20"].update(_load(HERE / "runs"))
    sources["main_scene"].update(_load(HERE / "runs_main"))
    summary: dict = {"paired_20": {}, "main_scene": {}, "paired_vs_original": {}, "settings_check": {}}
    rows, metrics = [], {}
    for scope, source in sources.items():
        for (strategy, period), items in sorted(source.items()):
            ms = {e: dp.episode_metrics(item) for e, item in items.items()}
            aggregate = dp._aggregate(list(ms.values()))
            success = [m for m in ms.values() if pc._success(m)]
            soft = {e: _soft_metrics(items[e], ms[e]["first_lead_s"]) for e in items}
            depths = [v for s in soft.values() for v in s["chosen_soft_depth_values"]]
            firsts = [v for s in soft.values() for v in s["chosen_soft_first_values"]]
            aggregate.update({
                "success": len(success), "success_rate": round(len(success) / len(ms), 3),
                "success_first_lead_median_s": None if not success else round(float(np.median(
                    [m["first_lead_s"] for m in success])), 3),
                "side_switches_per_s_before_lead": round(
                    aggregate["side_switches_before_lead_total"] / max(aggregate["decisions_before_lead"] * INTERVAL,
                                                                       1e-9), 3),
                "chosen_soft_decisions_before_lead": sum(s["chosen_soft_decisions_before_lead"] for s in soft.values()),
                "chosen_soft_deep_before_lead": sum(s["chosen_soft_deep_before_lead"] for s in soft.values()),
                "chosen_soft_depth_p50_90": None if not depths else
                [round(float(v), 3) for v in np.percentile(depths, [50, 90])],
                "chosen_soft_first_p50": None if not firsts else round(float(np.median(firsts)), 3),
                "side_switches_same_speed_penalized_before_lead": sum(
                    s["side_switches_same_speed_penalized_before_lead"] for s in soft.values()),
                "feasible_count_median_before_lead": float(np.median(
                    [d["feasible_count"] for e, item in items.items() for d in item["decisions"]
                     if ms[e]["first_lead_s"] is None or d["t"] < ms[e]["first_lead_s"]])),
            })
            summary[scope][strategy] = aggregate
            for e, m in sorted(ms.items()):
                extra = {k: v for k, v in soft[e].items() if not k.endswith("_values")}
                rows.append({"scope": scope, "strategy": strategy, "episode": e, "success": pc._success(m), **m, **extra})
            if scope == "paired_20":
                metrics[strategy] = ms
                checks = {(json.dumps(item["settings"]["attacker"], sort_keys=True, default=str),
                           item["settings"]["paper_model"], json.dumps(item.get("staged"), sort_keys=True))
                          for item in items.values()}
                summary["settings_check"][strategy] = {"distinct_settings": len(checks),
                                                       "paper_model": sorted({c[1] for c in checks}, key=str),
                                                       "decision_period": sorted({
                                                           item["settings"]["attacker"]["decision_period"]
                                                           for item in items.values()})}
    for strategy, ms in metrics.items():
        if strategy.startswith("staged") and "paper" in metrics:
            summary["paired_vs_original"][strategy] = _paired(metrics["paper"], ms)
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields_ = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields_)
        writer.writeheader()
        writer.writerows(rows)
    plot(summary["paired_20"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _paired(first: dict[str, dict], second: dict[str, dict]) -> dict:
    """second 相對 first：逐組較少／相同／較多與符號檢定 p；另加首次領先前換邊總數與 no_feasible。"""
    result = pc._paired(first, second)
    episodes = sorted(set(first) & set(second))
    measures = {"side_switches_before_lead_total":
                lambda m: sum(m[f"side_switches_before_lead_{c}"] for c in dp.ev.SWITCH_CLASSES),
                "no_feasible": lambda m: m["no_feasible"]}
    for name, value in measures.items():
        diff = [value(second[e]) - value(first[e]) for e in episodes]
        lower, higher = sum(d < 0 for d in diff), sum(d > 0 for d in diff)
        result[name] = {"lower": lower, "same": sum(d == 0 for d in diff), "higher": higher,
                        "sign_test_p": pc._sign_p(lower, higher)}
    return result


def plot(paired: dict) -> None:
    """20 組合計：車身接觸步數、首次領先前換邊、零接觸成功；橫軸權重（對數），兩條線為切點 0.3／0.5，水平虛線為原版。"""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    surface, ink, muted, grid = "#ffffff", "#191919", "#666666", "#e6e6e6"
    # 參考色票的前兩個分類槽位（依固定順序）；兩條線另以標記形狀區分。
    series = ((0.3, "hard 0-0.3 s, soft after", "#257de0", "o"), (0.5, "hard 0-0.5 s, soft after", "#f47230", "^"))
    panels = (("body_contact_steps_total", "body contact steps (0.02 s each)"),
              ("side_switches_before_lead_total", "side switches before first lead"),
              ("success", "contact-free overtakes (of 20)"))
    figure, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), layout="constrained", facecolor=surface)
    for axis, (key, title) in zip(axes, panels):
        axis.set_facecolor(surface)
        if "paper" in paired:
            axis.axhline(paired["paper"][key], color=muted, linewidth=1.5, linestyle="--",
                         label="original: hard 0-1 s")
        lines = {}
        for hard, label, color, marker in series:
            points = sorted((float(name.split("_w")[1]), value[key]) for name, value in paired.items()
                            if name.startswith(f"staged_h{hard:g}_w"))
            if not points:
                continue
            x, y = zip(*points)
            lines[hard] = dict(points)
            axis.plot(x, y, color=color, linewidth=2, marker=marker, markersize=8, markeredgecolor=surface,
                      markeredgewidth=2, label=label)
        # 同一權重下，值較大的數字標在點上方、較小的標在下方，避免兩條線的標籤重疊。
        for hard, points in lines.items():
            for px, py in points.items():
                others = [p[px] for h, p in lines.items() if h != hard and px in p]
                above = not others or py > max(others) or (py == max(others) and hard == max(lines))
                axis.annotate(f"{py}", (px, py), textcoords="offset points", xytext=(0, 7 if above else -14),
                              ha="center", fontsize=8, color=ink)
        axis.set_xscale("log")
        ticks = sorted({px for points in lines.values() for px in points})
        axis.set_xticks(ticks, [f"{t:g}" for t in ticks])
        axis.minorticks_off()
        axis.set_xlim(ticks[0] / 1.8, ticks[-1] * 1.8)
        top = max([paired["paper"][key]] + [v for points in lines.values() for v in points.values()])
        axis.set_ylim(0, top * 1.2)
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_title(title, color=ink, fontsize=10, loc="left")
        axis.set_xlabel("soft-penalty weight w (m)", color=muted, fontsize=9)
        axis.grid(True, color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, labelsize=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8, labelcolor=ink)
    figure.suptitle("20 episodes, attacker period 0.05 s, shared GP rollout (RBF, mean only)", color=muted,
                    fontsize=9, x=0.01, ha="left")
    figure.savefig(HERE / "staged_responsibility.png", dpi=150, facecolor=surface)


# ---------- 正式版（strategy/ 的 hard_horizon、soft_violation_weight）與實驗版的核對 ----------

OFFICIAL_CASES = ((None, 0.0), (0.3, 300.0), (0.5, 50.0))
OFFICIAL_EPISODES = ("main", "pv-000", "pv-015")


def _official_name(hard: float | None, weight: float) -> str:
    return "paper" if hard is None else f"staged_h{hard:g}_w{weight:g}"


def run_official(hard: float | None, weight: float, episode: str) -> None:
    """不用 StagedPaper，只改 main 的 PAPER_ROLLOUT_OVERTAKING_CONFIG（正式欄位），其餘同實驗。"""
    scenario = main_scenario() if episode == "main" else next(
        item for item in dp.base.scenarios(dp.base.track_length(main.create_demo_track())) if item["episode"] == episode)
    paper = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
    official = replace(paper, relative=replace(paper.relative, hard_horizon=hard, soft_violation_weight=weight))
    with patch.multiple(main, PAPER_GP_MODEL_PATH=RBF, PAPER_ROLLOUT_OVERTAKING_CONFIG=official):
        result = dp.run_one("paper", scenario, PERIOD)
    name = _official_name(hard, weight)
    result["strategy"] = name
    dp._write(HERE / "official" / f"{name}_{episode}.json", name, PERIOD, [result])
    print(f"official {name} {episode} done in {result['wall_seconds']:.0f} s", flush=True)


def official_check() -> None:
    """正式版與實驗版（StagedPaper；原版為 12/08）逐項比對：車距序列、碰撞框與車身接觸步數、每次決策的目標與速度。"""
    experiment = {scope: _load(HERE / folder) for scope, folder in (("pv", "runs"), ("main", "runs_main"))}
    original = {"pv": dp._load(BASE / "runs"), "main": dp._load(BASE / "runs_main")}
    report = {}
    for hard, weight in OFFICIAL_CASES:
        name = _official_name(hard, weight)
        for episode in OFFICIAL_EPISODES:
            path = HERE / "official" / f"{name}_{episode}.json"
            if not path.exists():
                continue
            new = json.loads(path.read_text(encoding="utf-8"))["results"][0]
            scope = "main" if episode == "main" else "pv"
            source = original if hard is None else experiment
            old = source[scope][(name, PERIOD)][episode]
            report[f"{name}_{episode}"] = {
                **{key: new[key] == old[key] for key in ("relative_gap", "collision_steps", "body_contact_steps")},
                "decisions_identical": [(d["target_d"], d["speed_limit"]) for d in new["decisions"]]
                == [(d["target_d"], d["speed_limit"]) for d in old["decisions"]],
                "hard_horizon": new["settings"]["attacker"]["hard_horizon"],
                "soft_violation_weight": new["settings"]["attacker"]["soft_violation_weight"],
                "paper_model": new["settings"]["paper_model"]}
    (HERE / "official_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("selftest", "calibrate", "calibrate-main", "weights", "run", "main",
                                            "summarize", "official", "official-check"))
    parser.add_argument("--hard", type=float, choices=(0.3, 0.5))
    parser.add_argument("--weight", type=float)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--episode", default="main")
    args = parser.parse_args()
    if args.command == "official":
        run_official(args.hard, args.weight or 0.0, args.episode)
        raise SystemExit
    if args.command == "official-check":
        official_check()
        raise SystemExit
    if args.command == "selftest":
        selftest()
    elif args.command == "calibrate":
        run(1.0, 0.0, args.shard, calibrate=True)
    elif args.command == "calibrate-main":
        run_main_scene(1.0, 0.0, calibrate=True)
    elif args.command == "weights":
        weights()
    elif args.command == "run":
        run(args.hard, args.weight, args.shard)
    elif args.command == "main":
        run_main_scene(args.hard, args.weight)
    else:
        summarize()
