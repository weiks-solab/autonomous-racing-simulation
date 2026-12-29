"""逐條候選推演 × 分段式避撞限制：2×2 閉迴路比較中的「逐條＋分段」。

逐條推演沿用 2026-12-09_per_candidate_rollout 的 PerCandidatePaper（每條候選用自己的 1 s 軌跡批次推演前車，
只算 GP 平均；候選評分時換上自己那份前車預測）；分段避撞用 strategy/ 的正式欄位
RelativeOvertakingConfig.hard_horizon、soft_violation_weight（2026-12-28 接入）。
其餘同 12/08、12/09、12/28：RBF paper_gp_v1、只用平均、攻方週期 0.05 s、守方 0.05 s、並排獎勵 0。
共用×硬＝12/08 paper_p0.05，逐條×硬＝12/09 paper_own_p0.05，共用×分段＝12/28 staged_h*_w*，直接讀取。

    python evaluate.py check                                     兩項閉迴路核對，寫入 closed_loop_check.json
    python evaluate.py run --hard <0.3|0.5> --weight W [--shard i/n]   20 組，寫入 runs/
    python evaluate.py main --hard <0.3|0.5> --weight W                main 預設場景，寫入 runs_main/
    python evaluate.py summarize                                 summary.json、per_episode.csv、per_candidate_staged.png
    python evaluate.py official --rollout <shared|per_candidate> [--hard H --weight W] --episode <main|pv-000|pv-015>
                                                                 正式欄位 PaperRolloutOvertakingConfig.rollout 單場，寫入 official/
    python evaluate.py official-check                            正式版與實驗版逐項比對，寫入 official_check.json
"""

import argparse
import csv
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
STAGED = EXPERIMENTS / "2026-12-28_staged_responsibility"
PER_CANDIDATE = EXPERIMENTS / "2026-12-09_per_candidate_rollout"
BASE = EXPERIMENTS / "2026-12-08_decision_period"

_spec = importlib.util.spec_from_file_location("staged_responsibility_evaluate", STAGED / "evaluate.py")
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)   # 連帶載入 12/09（st.pc）、12/08（st.dp）與 main
pc, dp = st.pc, st.dp

import numpy as np  # noqa: E402

import main  # noqa: E402

PERIOD = 0.05
INTERVAL = 0.06
HARDS = (0.3, 0.5)
WEIGHTS = (50.0, 300.0, 3000.0)


def run_name(hard: float | None, weight: float, own: bool = True) -> str:
    prefix = "own_" if own else ""
    return f"{prefix}staged_h{hard:g}_w{weight:g}" if hard is not None else ("paper_own" if own else "paper")


class StagedPerCandidate(pc.PerCandidatePaper):
    """逐條推演＋正式分段避撞；另以 12/28 的 StagedPaper 計算重算侵入深度，並核對 soft_penalty 一致。"""

    staged_records: list = []
    _staged = st.StagedPaper._staged

    @property
    def t_hard(self) -> float:
        hard = self.config.hard_horizon
        return self.config.prediction_horizon if hard is None else hard

    def _select_target(self, vehicle, others, track):
        self._depths = {}
        return super()._select_target(vehicle, others, track)

    def _responsibility_result(self, vehicle, prediction, others, track):
        result = super()._responsibility_result(vehicle, prediction, others, track)
        self._diag_soft = None
        if self.config.hard_horizon is not None and self.config.responsibility is not None and others:
            st.StagedPaper._responsibility_result(self, vehicle, prediction, others, track)
            self._diag_soft = self._soft
            if result.violation is None:
                mismatch = abs(self._soft[0] - result.soft_penalty)
                type(self).max_soft_mismatch = max(getattr(type(self), "max_soft_mismatch", 0.0), mismatch)
        return result

    def _evaluate_candidate(self, vehicle, track, target_d, gap, obstacles, others=(), speed_limit=None):
        self._diag_soft = None
        candidate = super()._evaluate_candidate(vehicle, track, target_d, gap, obstacles, others,
                                                speed_limit=speed_limit)
        if candidate.feasible and self._diag_soft is not None:
            self._depths[id(candidate)] = self._diag_soft
        return candidate

    def _snapshot(self, vehicle, time_seconds, best):
        if best is not None and self.target_state is not None:
            weight = self.config.soft_violation_weight

            def info(candidate):
                raw, depth, first = self._depths.get(id(candidate), (0.0, 0.0, None))
                return raw, depth, first

            feasible = [c for c in self.last_candidates if c.feasible]
            penalized = [c for c in feasible if info(c)[0] > 0.0]
            raw, depth, first = info(best) if best.feasible else (None, None, None)
            self.staged_records.append({
                "t": round(time_seconds, 3), "gap": round(self.target_state.gap, 4),
                "chosen": [best.maneuver.target_d, best.speed_limit], "feasible": len(feasible),
                "chosen_soft_raw": None if raw is None else round(raw, 6),
                "chosen_soft_depth": None if depth is None else round(depth, 4),
                "chosen_soft_first": first,
                "chosen_soft_cost": None if raw is None else round(best.soft_violation_cost, 6),
                "weight": weight,
                "penalized": [[c.maneuver.target_d, c.speed_limit, round(info(c)[0], 6), round(info(c)[1], 4)]
                              for c in penalized]})
        return super()._snapshot(vehicle, time_seconds, best)


class StagedSharedViaBatch(StagedPerCandidate):
    own = False   # 全部候選用第 0 列（上一步計畫），等同共用推演；核對用


def run_one(scenario: dict, hard: float | None, weight: float, own: bool = True) -> dict:
    staged = type("StagedRun", (StagedPerCandidate if own else StagedSharedViaBatch,),
                  {"staged_records": [], "max_soft_mismatch": 0.0})
    paper = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
    config = replace(paper, relative=replace(paper.relative, hard_horizon=hard, soft_violation_weight=weight))
    with patch.object(main, "PAPER_ROLLOUT_OVERTAKING_CONFIG", config):
        result = pc.run_one(scenario, PERIOD, "own", 0.0, strategy_class=staged)
    result["strategy"] = run_name(hard, weight, own)
    result["staged"] = {"hard_horizon": hard, "soft_violation_weight": weight, "own": own,
                        "max_soft_mismatch": staged.max_soft_mismatch}
    result["staged_records"] = staged.staged_records
    return result


def run(hard: float, weight: float, shard: str) -> None:
    index, count = (int(part) for part in shard.split("/"))
    name, results = run_name(hard, weight), []
    for scenario in st._chosen(shard):
        results.append(run_one(scenario, hard, weight))
        print(f"{name} {scenario['episode']} done in {results[-1]['wall_seconds']:.0f} s", flush=True)
    dp._write(HERE / "runs" / f"{name}_p{PERIOD:g}_{index}of{count}.json", name, PERIOD, results)


def run_main_scene(hard: float, weight: float) -> None:
    name = run_name(hard, weight)
    result = run_one(pc.main_scenario(), hard, weight)
    dp._write(HERE / "runs_main" / f"{name}_p{PERIOD:g}.json", name, PERIOD, [result])
    print(f"main {name}: {json.dumps(dp.episode_metrics(result))}", flush=True)


# ---------- 核對 ----------

def _same(new: dict, old: dict) -> dict:
    return {**{key: new[key] == old[key] for key in ("relative_gap", "collision_steps", "body_contact_steps")},
            "decisions_identical": [(d["target_d"], d["speed_limit"]) for d in new["decisions"]]
            == [(d["target_d"], d["speed_limit"]) for d in old["decisions"]]}


def check(which: str) -> None:
    """own_hard：逐條＋hard_horizon=None 對 12/09 paper_own；shared_staged：共用（第 0 列）＋0.3／w300 對 12/28。"""
    if which == "own_hard":
        new = run_one(pc.main_scenario(), None, 0.0, own=True)
        old = json.loads((PER_CANDIDATE / "runs_main" / "paper_own_p0.05.json").read_text(encoding="utf-8"))
    else:
        new = run_one(pc.main_scenario(), 0.3, 300.0, own=False)
        old = json.loads((STAGED / "runs_main" / "staged_h0.3_w300_p0.05.json").read_text(encoding="utf-8"))
    report = {**_same(new, old["results"][0]), "settings": new["staged"],
              "paper_model": new["settings"]["paper_model"],
              "decision_period": new["settings"]["attacker"]["decision_period"],
              "wall_seconds": round(new["wall_seconds"], 1)}
    path = HERE / "closed_loop_check.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[which] = report
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


# ---------- 彙整 ----------

def _sources(scope: str) -> dict:
    folder = "runs" if scope == "paired_20" else "runs_main"
    loaded = {}
    for path, keep in ((BASE, ("paper", "relative")), (PER_CANDIDATE, ("paper_own",)), (STAGED, None), (HERE, None)):
        for (strategy, period), items in dp._load(path / folder).items():
            if period == PERIOD and (keep is None or strategy in keep):
                loaded[strategy] = items
    return loaded


def _aggregate(items: dict[str, dict]) -> tuple[dict, dict]:
    ms = {e: dp.episode_metrics(item) for e, item in items.items()}
    aggregate = dp._aggregate(list(ms.values()))
    success = [m for m in ms.values() if pc._success(m)]
    soft = {e: st._soft_metrics(items[e], ms[e]["first_lead_s"]) for e in items}
    depths = [v for s in soft.values() for v in s["chosen_soft_depth_values"]]
    rollout = [r["rollout_ms"] for item in items.values() for r in item.get("per_candidate", [])]
    mismatch = [item.get("staged", {}).get("max_soft_mismatch") for item in items.values()]
    aggregate.update({
        "success": len(success), "success_rate": round(len(success) / len(ms), 3),
        "success_first_lead_median_s": None if not success else round(float(np.median(
            [m["first_lead_s"] for m in success])), 3),
        "side_switches_per_s_before_lead": round(
            aggregate["side_switches_before_lead_total"] / max(aggregate["decisions_before_lead"] * INTERVAL, 1e-9), 3),
        "chosen_soft_decisions_before_lead": sum(s["chosen_soft_decisions_before_lead"] for s in soft.values()),
        "chosen_soft_deep_before_lead": sum(s["chosen_soft_deep_before_lead"] for s in soft.values()),
        "chosen_soft_depth_p50_90": None if not depths else [round(float(v), 3) for v in np.percentile(depths, [50, 90])],
        "side_switches_same_speed_penalized_before_lead": sum(
            s["side_switches_same_speed_penalized_before_lead"] for s in soft.values()),
        "rollout_ms_median": None if not rollout else round(float(np.median(rollout)), 1),
        "max_soft_mismatch": max([m for m in mismatch if m is not None], default=None),
    })
    return aggregate, ms


TWO_BY_TWO_KEYS = ("side_switches_before_lead_total", "body_contact_steps_total", "success", "first_lead_s_median",
                   "no_feasible", "episodes_with_body_contact")


def summarize() -> None:
    summary: dict = {"paired_20": {}, "main_scene": {}, "two_by_two": {}, "paired": {}, "settings_check": {}}
    rows, metrics = [], {}
    for scope in ("paired_20", "main_scene"):
        for strategy, items in sorted(_sources(scope).items()):
            aggregate, ms = _aggregate(items)
            summary[scope][strategy] = aggregate
            for e, m in sorted(ms.items()):
                rows.append({"scope": scope, "strategy": strategy, "episode": e, "success": pc._success(m), **m})
            if scope == "paired_20":
                metrics[strategy] = ms
                summary["settings_check"][strategy] = {
                    "paper_model": sorted({str(item["settings"]["paper_model"]) for item in items.values()}),
                    "decision_period": sorted({item["settings"]["attacker"]["decision_period"] for item in items.values()}),
                    "hard_horizon": sorted({str(item["settings"]["attacker"].get("hard_horizon")) for item in items.values()}),
                    "soft_violation_weight": sorted({item["settings"]["attacker"].get("soft_violation_weight", 0.0)
                                                     for item in items.values()}),
                    "per_candidate": any(item.get("per_candidate") for item in items.values())}
    paired = summary["paired_20"]
    for hard in HARDS:
        for weight in WEIGHTS:
            setting = f"h{hard:g}_w{weight:g}"
            cells = {"shared_hard": "paper", "own_hard": "paper_own", "shared_staged": f"staged_{setting}",
                     "own_staged": f"own_staged_{setting}"}
            if not all(name in paired for name in cells.values()):
                continue
            table = {cell: {key: paired[name][key] for key in TWO_BY_TWO_KEYS} for cell, name in cells.items()}
            table["interaction"] = {key: round((table["own_staged"][key] - table["shared_staged"][key])
                                               - (table["own_hard"][key] - table["shared_hard"][key]), 3)
                                    for key in TWO_BY_TWO_KEYS if None not in (table[c][key] for c in cells)}
            summary["two_by_two"][setting] = table
            for other in ("shared_staged", "own_hard", "shared_hard"):
                summary["paired"][f"own_staged_{setting}_vs_{other}"] = st._paired(metrics[cells[other]],
                                                                                    metrics[cells["own_staged"]])
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / "per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    plot(paired)
    print(json.dumps({k: v for k, v in summary.items() if k != "paired"}, ensure_ascii=False, indent=2))


def plot(paired: dict) -> None:
    """20 組合計：車身接觸步數、首次領先前換邊、零接觸成功；橫軸權重（對數）。
    顏色分切點（0.3 藍、0.5 橘，參考色票前兩槽）；實線＝共用推演、虛線＋空心標記＝逐條推演。
    水平線：灰虛線＝共用×硬、灰點線＝逐條×硬。數字只標逐條推演，共用推演的數字見 12/28 的圖。"""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    surface, ink, muted, grid = "#ffffff", "#191919", "#666666", "#e6e6e6"
    colors = {0.3: "#257de0", 0.5: "#f47230"}
    markers = {0.3: "o", 0.5: "^"}
    panels = (("body_contact_steps_total", "body contact steps (0.02 s each)"),
              ("side_switches_before_lead_total", "side switches before first lead"),
              ("success", "contact-free overtakes (of 20)"))
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained", facecolor=surface)
    for axis, (key, title) in zip(axes, panels):
        axis.set_facecolor(surface)
        axis.axhline(paired["paper"][key], color=muted, linewidth=1.5, linestyle="--", label="shared, hard 0-1 s")
        axis.axhline(paired["paper_own"][key], color=muted, linewidth=1.5, linestyle=":",
                     label="per-candidate, hard 0-1 s")
        values = [paired["paper"][key], paired["paper_own"][key]]
        own_lines = {}
        for own in (False, True):
            for hard in HARDS:
                points = [(w, paired[run_name(hard, w, own)][key]) for w in WEIGHTS if run_name(hard, w, own) in paired]
                if not points:
                    continue
                x, y = zip(*points)
                values += y
                label = f"{'per-candidate' if own else 'shared'}, hard 0-{hard:g} s + soft"
                axis.plot(x, y, color=colors[hard], linewidth=2, linestyle="--" if own else "-",
                          marker=markers[hard], markersize=8,
                          markerfacecolor=surface if own else colors[hard], markeredgecolor=colors[hard] if own else surface,
                          markeredgewidth=2, label=label)
                if own:
                    own_lines[hard] = dict(points)
        for hard, points in own_lines.items():
            for px, py in points.items():
                others = [p[px] for h, p in own_lines.items() if h != hard and px in p]
                above = not others or py > max(others) or (py == max(others) and hard == max(own_lines))
                axis.annotate(f"{py}", (px, py), textcoords="offset points", xytext=(0, 8 if above else -15),
                              ha="center", fontsize=8, color=ink)
        axis.set_xscale("log")
        axis.set_xticks(WEIGHTS, [f"{w:g}" for w in WEIGHTS])
        axis.minorticks_off()
        axis.set_xlim(WEIGHTS[0] / 1.8, WEIGHTS[-1] * 1.8)
        axis.set_ylim(0, max(values) * 1.2)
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
    figure.suptitle("20 episodes, attacker period 0.05 s, RBF mean-only GP; numbers label the per-candidate lines",
                    color=muted, fontsize=9, x=0.01, ha="left")
    figure.savefig(HERE / "per_candidate_staged.png", dpi=150, facecolor=surface)


# ---------- 正式版核對（strategy/ 的 rollout 欄位）----------

OFFICIAL_CASES = (("shared", None, 0.0), ("shared", 0.3, 300.0), ("per_candidate", None, 0.0),
                  ("per_candidate", 0.3, 300.0), ("per_candidate", 0.5, 50.0))
OFFICIAL_EPISODES = ("main", "pv-000", "pv-015")


def _official_name(rollout: str, hard: float | None, weight: float) -> str:
    return run_name(hard, weight, own=rollout == "per_candidate")


def run_official(rollout: str, hard: float | None, weight: float, episode: str) -> None:
    """不用實驗子類別，只改 main 的 PAPER_ROLLOUT_OVERTAKING_CONFIG（rollout、hard_horizon、soft_violation_weight）。"""
    scenario = pc.main_scenario() if episode == "main" else next(
        item for item in dp.base.scenarios(dp.base.track_length(main.create_demo_track())) if item["episode"] == episode)
    paper = main.PAPER_ROLLOUT_OVERTAKING_CONFIG
    official = replace(paper, rollout=rollout,
                       relative=replace(paper.relative, hard_horizon=hard, soft_violation_weight=weight))
    with patch.multiple(main, PAPER_GP_MODEL_PATH=st.RBF, PAPER_ROLLOUT_OVERTAKING_CONFIG=official):
        result = dp.run_one("paper", scenario, PERIOD)
    name = _official_name(rollout, hard, weight)
    result["strategy"] = name
    result["official"] = {"rollout": rollout, "hard_horizon": hard, "soft_violation_weight": weight}
    dp._write(HERE / "official" / f"{name}_{episode}.json", name, PERIOD, [result])
    print(f"official {name} {episode} done in {result['wall_seconds']:.0f} s", flush=True)


def official_check() -> None:
    """正式版對實驗版：共用×硬＝12/08、共用×分段＝12/28、逐條×硬＝12/09、逐條×分段＝本實驗。"""
    sources = {"paper": BASE, "paper_own": PER_CANDIDATE}
    report = {}
    for rollout, hard, weight in OFFICIAL_CASES:
        name = _official_name(rollout, hard, weight)
        folder = sources.get(name, STAGED if rollout == "shared" else HERE)
        for episode in OFFICIAL_EPISODES:
            path = HERE / "official" / f"{name}_{episode}.json"
            if not path.exists():
                continue
            new = json.loads(path.read_text(encoding="utf-8"))["results"][0]
            old = dp._load(folder / ("runs_main" if episode == "main" else "runs"))[(name, PERIOD)][episode]
            report[f"{name}_{episode}"] = {**_same(new, old), **new["official"],
                                           "paper_model": new["settings"]["paper_model"],
                                           "wall_seconds": round(new["wall_seconds"], 1)}
    (HERE / "official_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "run", "main", "summarize", "official", "official-check"))
    parser.add_argument("which", nargs="?", choices=("own_hard", "shared_staged"))
    parser.add_argument("--hard", type=float, choices=HARDS)
    parser.add_argument("--weight", type=float, choices=WEIGHTS)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--rollout", choices=("shared", "per_candidate"))
    parser.add_argument("--episode", choices=OFFICIAL_EPISODES)
    args = parser.parse_args()
    if args.command == "official":
        run_official(args.rollout, args.hard, args.weight or 0.0, args.episode)
    elif args.command == "official-check":
        official_check()
    elif args.command == "check":
        check(args.which)
    elif args.command == "run":
        run(args.hard, args.weight, args.shard)
    elif args.command == "main":
        run_main_scene(args.hard, args.weight)
    else:
        summarize()
