"""no_feasible 與車身接觸的時間序列分析（由 evaluate.py analyze 呼叫）。

資料：既有 900 場（../2026-12-29_staged_generalization/runs/）＋重跑補記的場次（detail/）。沒有重跑的場次
都沒有 no_feasible 也沒有車身接觸，只用於「可行決策之後是否接觸」的分母。
時間：決策時間 t 的狀態索引 j＝t/dt（relative_gap、front_d 同索引）；補記的每步陣列第 k 項對應 t=(k+1)·dt。
"""

import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "2026-12-29_staged_generalization"
DETAIL = HERE / "detail"
DT, INTERVAL = 0.02, 0.06
WINDOWS = (0.1, 0.3, 0.5, 1.0)
WIDTH, ALONGSIDE = 0.30, 0.6
ELLIPSE = (0.65, 0.45)   # 避撞橢圓半軸（縱向、橫向），main ③；ρ 以 Frenet 的 Δs、Δd 近似
SETTINGS = ("hard", "h0.3_w50", "h0.3_w300", "h0.3_w3000")
STRATEGIES = ("relative", "shared_hard", "own_hard", "shared_h0.3_w50", "shared_h0.3_w300", "shared_h0.3_w3000",
              "own_h0.3_w50", "own_h0.3_w300", "own_h0.3_w3000")
FAMILY = {s: ("relative" if s == "relative" else "shared" if s.startswith("shared") else "per_candidate")
          for s in STRATEGIES}
FAMILIES = ("relative", "shared", "per_candidate")
COUNT_BINS = ((0, 0, "0 (no_feasible)"), (1, 3, "1-3"), (4, 9, "4-9"), (10, 99, ">=10"))
LOOK = 17   # 首次 no_feasible 前回溯的決策數（含當次）：0、−0.06、…、−0.96 s
EPS = 1e-9


def rho(gap: float, lateral: float) -> float:
    """目前兩車中心差的橢圓正規化距離（Frenet 近似）：ρ < 1 表示已在避撞橢圓內。"""
    return math.hypot(gap / ELLIPSE[0], lateral / ELLIPSE[1])


def _side(value: float) -> int:
    return 0 if value == 0.0 else (1 if value > 0.0 else -1)


# ---------- 讀取 ----------

class Run:
    """一場：決策序列與（有補記時的）每步狀態。"""

    def __init__(self, strategy: str, stored: dict, detail: dict | None):
        self.strategy, self.episode = strategy, stored["episode"]
        self.family = FAMILY[strategy]
        self.gaps = np.asarray(stored["relative_gap"])
        self.front_d = np.asarray(stored["front_d"])
        self.decisions = stored["decisions"]
        self.t = np.array([d["t"] for d in self.decisions])
        self.nf = np.array([d["mode"] == "no_feasible_path" for d in self.decisions])
        self.count = np.array([d["feasible_count"] for d in self.decisions])
        self.detail = None if detail is None else detail["detail"]
        self.same = None if detail is None else all(detail["same_as_stored"].values())
        self.body_steps = stored["body_contact_steps"]
        self.events = self._events() if self.detail is not None else []
        if self.detail is not None:
            extra = self.detail["decisions"]
            assert [x["t"] for x in extra] == list(self.t), (strategy, self.episode)
            self.extra = extra
            body = np.asarray(self.detail["body"], dtype=bool)
            self.in_contact = np.array([bool(body[self._k(t)]) if self._k(t) >= 0 else False for t in self.t])
        else:
            assert self.body_steps == 0 and not self.nf.any(), (strategy, self.episode)
            self.extra = None
            self.in_contact = np.zeros(len(self.t), dtype=bool)

    @staticmethod
    def _j(t: float) -> int:
        return int(round(t / DT))

    def _k(self, t: float) -> int:
        return self._j(t) - 1

    def at(self, name: str, t: float) -> float:
        k = max(self._k(t), 0)
        return float(self.detail[name][k])

    def _events(self) -> list[dict]:
        body, out, k = self.detail["body"], [], 0
        while k < len(body):
            if body[k]:
                start = k
                while k + 1 < len(body) and body[k + 1]:
                    k += 1
                across, along = self.detail["across"][start], self.detail["along"][start]
                out.append({"onset": round((start + 1) * DT, 3), "end": round((k + 1) * DT, 3),
                            "steps": k - start + 1, "side": abs(across) >= WIDTH, "attacker_ahead": along > 0.0,
                            "across": across, "along": along})
            k += 1
        return out

    @property
    def first_contact(self) -> float | None:
        return self.events[0]["onset"] if self.events else None

    @property
    def first_nf(self) -> float | None:
        hit = np.flatnonzero(self.nf)
        return None if hit.size == 0 else float(self.t[hit[0]])


def load(partial: bool = False) -> dict[tuple[str, str], Run]:
    """partial：重跑尚未完成時只讀已補記或不需補記的場次（只供測試程式）。"""
    runs, mismatched = {}, []
    for strategy in STRATEGIES:
        for path in sorted((SOURCE / "runs" / strategy).glob("gv-*.json")):
            stored = json.loads(path.read_text(encoding="utf-8"))
            dpath = DETAIL / strategy / path.name
            detail = json.loads(dpath.read_text(encoding="utf-8")) if dpath.exists() else None
            try:
                run = Run(strategy, stored, detail)
            except AssertionError:
                if partial:
                    continue
                raise
            if run.same is False:
                mismatched.append(f"{strategy}/{run.episode}")
            runs[(strategy, run.episode)] = run
    if mismatched:
        raise SystemExit(f"rerun differs from stored: {mismatched}")
    return runs


# ---------- 1. 時間關係 ----------

def ordering(run: Run) -> str:
    n, c = run.first_nf, run.first_contact
    if n is None and c is None:
        return "neither"
    if c is None:
        return "nf_only"
    if n is None:
        return "contact_only"
    if abs(n - c) < INTERVAL - EPS:
        return "simultaneous"
    return "nf_first" if n < c else "contact_first"


def event_rows(runs) -> list[dict]:
    """每個接觸事件：起點前 W 秒內（不含接觸中做的決策）是否有 no_feasible，及其領先時間。"""
    rows = []
    for run in runs.values():
        for index, event in enumerate(run.events):
            onset = event["onset"]
            before = (run.t < onset - EPS) & ~run.in_contact
            row = {"strategy": run.strategy, "family": run.family, "episode": run.episode, "event": index,
                   **{k: event[k] for k in ("onset", "end", "steps", "side", "attacker_ahead")}}
            for w in WINDOWS:
                window = before & (run.t >= onset - w - EPS)
                row[f"nf_within_{w:g}s"] = bool(np.any(run.nf & window))
            # 起點前最後一次決策是否 no_feasible；no_feasible 連續段的開始到起點的時間
            idx = np.flatnonzero(run.t < onset - EPS)
            last = idx[-1] if idx.size else None
            row["last_decision_nf"] = None if last is None else bool(run.nf[last])
            lead = None
            if last is not None and run.nf[last]:
                start = last
                while start - 1 >= 0 and run.nf[start - 1]:
                    start -= 1
                lead = round(onset - float(run.t[start]), 3)
            row["nf_streak_lead_s"] = lead
            feasible = idx[~run.nf[idx]] if idx.size else idx
            row["since_last_feasible_s"] = None if feasible.size == 0 else round(onset - float(run.t[feasible[-1]]), 3)
            row["first_event"] = index == 0
            rows.append(row)
    return rows


def hazard(runs, before_first_contact: bool) -> dict:
    """接觸外的決策，(t, t+W] 內出現接觸起點的比例，依可行候選數分組。"""
    out = {}
    for group in (*STRATEGIES, *FAMILIES):
        members = [r for r in runs.values() if (r.strategy == group or r.family == group)]
        table = {}
        for low, high, label in COUNT_BINS:
            counts = {f"{w:g}": 0 for w in WINDOWS}
            n = 0
            for run in members:
                onsets = np.array([e["onset"] for e in run.events])
                limit = run.first_contact if before_first_contact and run.first_contact is not None else math.inf
                mask = (~run.in_contact) & (run.count >= low) & (run.count <= high) & (run.t < limit - EPS)
                n += int(mask.sum())
                for t in run.t[mask]:
                    later = onsets[onsets > t + EPS] if onsets.size else onsets
                    for w in WINDOWS:
                        counts[f"{w:g}"] += bool(later.size and later[0] <= t + w + EPS)
            table[label] = {"decisions": n, **{f"contact_within_{w}s": None if n == 0 else round(c / n, 4)
                                               for w, c in counts.items()}}
        out[group] = table
    return out


# ---------- 2. 形成過程 ----------

def lookback(run: Run, index: int) -> list[dict]:
    rows = []
    for back in range(LOOK - 1, -1, -1):
        i = index - back
        if i < 0:
            continue
        t, d = float(run.t[i]), run.decisions[i]
        j = Run._j(t)
        att_d, front_d = run.at("att_d", t), float(run.front_d[j])
        cands = run.extra[i]["cands"]
        rejected = [c[2] for c in cands if c[2] is not None]
        prev = run.decisions[i - 1] if i > 0 else None
        rows.append({
            "offset_s": round(-back * INTERVAL, 2), "t": t, "feasible": int(run.count[i]), "candidates": len(cands),
            "att_d": att_d, "front_d": front_d,
            "nf": bool(run.nf[i]), "gap": float(run.gaps[j]), "lateral": att_d - front_d,
            "abs_lateral": abs(att_d - front_d), "rho": rho(float(run.gaps[j]), att_d - front_d),
            "speed_diff": run.at("att_v", t) - run.at("front_v", t) if j > 0
            else None, "alongside": abs(float(run.gaps[j])) < ALONGSIDE,
            "speed_limit_rel": None if d["speed_limit"] is None else d["speed_limit"] - run.at("front_v", t),
            "cruise": d["speed_limit"] is None,
            "side_switch": prev is not None and _side(prev["target_d"]) * _side(d["target_d"]) < 0,
            "min_rejected_tcol": None if not rejected else min(rejected),
            "max_rejected_tcol": None if not rejected else max(rejected),
            "in_contact": bool(run.in_contact[i])})
    return rows


def first_nf_rows(runs) -> list[dict]:
    rows = []
    for run in runs.values():
        if run.first_nf is None:
            continue
        index = int(np.flatnonzero(run.nf)[0])
        look = lookback(run, index)
        before_contact = run.first_contact is None or run.t[index] < run.first_contact - EPS
        for row in look:
            rows.append({"strategy": run.strategy, "family": run.family, "episode": run.episode,
                         "first_nf_t": float(run.t[index]), "pre_contact": before_contact, **row})
    return rows


def streak_rows(runs) -> list[dict]:
    rows = []
    for run in runs.values():
        i, n = 0, len(run.t)
        onsets = np.array([e["onset"] for e in run.events])
        while i < n:
            if run.nf[i]:
                start = i
                while i + 1 < n and run.nf[i + 1]:
                    i += 1
                t0, t1 = float(run.t[start]), float(run.t[i])
                recovered = i + 1 < n
                in_window = onsets[(onsets >= t0 - EPS) & (onsets <= t1 + INTERVAL + EPS)] if onsets.size else onsets
                rows.append({"strategy": run.strategy, "family": run.family, "episode": run.episode, "start": t0,
                             "decisions": i - start + 1, "duration_s": round((i - start + 1) * INTERVAL, 3),
                             "recovered": recovered,
                             "started_in_contact": bool(run.in_contact[start]),
                             "contact_onset_during": bool(in_window.size),
                             "pre_first_contact": run.first_contact is None or t0 < run.first_contact - EPS,
                             "feasible_after": int(run.count[i + 1]) if recovered else None})
            i += 1
    return rows


def exposure(run: Run) -> dict | None:
    """首次領先（或整場）之前，兩車接近避撞橢圓邊界的時間：1 ≤ ρ < 1.2、ρ < 1，以及期間的換邊數。"""
    if run.detail is None:
        return None
    gaps = run.gaps[1:]
    lat = np.asarray(run.detail["att_d"]) - run.front_d[1:]
    r = np.hypot(gaps / ELLIPSE[0], lat / ELLIPSE[1])
    lead = np.flatnonzero(gaps < -ALONGSIDE)
    end = lead[0] if lead.size else len(gaps)
    window = slice(0, end)
    near = (r[window] >= 1.0) & (r[window] < 1.2)
    lead_t = (end + 1) * DT if lead.size else None
    before = [d for d in run.decisions if lead_t is None or d["t"] < lead_t]
    switches = sum(1 for a, b in zip(before, before[1:]) if _side(a["target_d"]) * _side(b["target_d"]) < 0)
    return {"near_boundary_s": round(float(near.sum()) * DT, 3), "inside_s": round(float((r[window] < 1.0).sum()) * DT, 3),
            "before_lead_s": round(end * DT, 3), "side_switches_before_lead": switches}


def prediction_bias(runs) -> dict:
    """攻方在後、首次領先前的決策：前車 d 實際值減選中候選所用的預測值（+0.5、+1 s），正值＝前車比預測更靠向攻方。
    分「首次 no_feasible（首次接觸前）前 1 s 內」與「其他決策」兩組。"""
    out = {}
    for group in (*STRATEGIES, *FAMILIES):
        pre, other = [], []
        for run in runs.values():
            if not (run.strategy == group or run.family == group) or run.detail is None:
                continue
            fnf, fc = run.first_nf, run.first_contact
            lead = np.flatnonzero(run.gaps < -ALONGSIDE)
            lead_t = lead[0] * DT if lead.size else math.inf
            target = fnf is not None and (fc is None or fnf < fc - EPS)
            for d in run.decisions:
                t, j = d["t"], Run._j(d["t"])
                if j == 0 or d["predicted_front_d"] is None or run.gaps[j] <= 0.0 or t >= lead_t:
                    continue
                sign = 1.0 if run.at("att_d", t) - run.front_d[j] >= 0.0 else -1.0
                errors = []
                for k, horizon in enumerate((0.5, 1.0)):
                    later = j + int(round(horizon / DT))
                    errors.append(None if later >= len(run.front_d) else
                                  sign * (float(run.front_d[later]) - d["predicted_front_d"][k]))
                if target and fnf - 1.0 - EPS <= t < fnf - EPS:
                    pre.append(errors)
                elif fnf is None or t < fnf - 1.0 - EPS:
                    other.append(errors)
        entry = {}
        for name, rows in (("before_first_nf_1s", pre), ("other_decisions", other)):
            for k, horizon in enumerate((0.5, 1.0)):
                values = np.array([r[k] for r in rows if r[k] is not None])
                entry[f"{name}_{horizon:g}s"] = {"n": int(values.size),
                                                 "median_m": None if not values.size else round(float(np.median(values)), 4),
                                                 "toward_rear_share": None if not values.size else
                                                 round(float(np.mean(values > 0.0)), 4)}
        out[group] = entry
    return out


# ---------- 3. fallback ----------

def fallback_rows(runs) -> list[dict]:
    rows = []
    for run in runs.values():
        if run.extra is None:
            continue
        onsets = np.array([e["onset"] for e in run.events])
        for i in np.flatnonzero(run.nf):
            t, d = float(run.t[i]), run.decisions[i]
            if Run._j(t) == 0:
                continue
            prev = run.decisions[i - 1] if i > 0 else None
            v = run.at("att_v", t)
            later = min(t + 0.3, (len(run.detail["att_v"])) * DT)
            lateral_now = abs(run.at("att_d", t) - float(run.front_d[Run._j(t)]))
            lateral_later = abs(run.at("att_d", later) - float(run.front_d[min(Run._j(later), len(run.front_d) - 1)]))
            nxt = np.flatnonzero((run.t > t + EPS) & (run.t <= t + 0.5 + EPS))
            next_onset = onsets[onsets > t + EPS] if onsets.size else onsets
            speed_request = None if d["speed_limit"] is None else d["speed_limit"] - v
            rows.append({
                "strategy": run.strategy, "family": run.family, "episode": run.episode, "t": t,
                "in_contact": bool(run.in_contact[i]),
                "pre_first_contact": run.first_contact is None or t < run.first_contact - EPS,
                "chosen_tcol": run.extra[i]["chosen_tcol"], "chosen_kind": run.extra[i]["chosen_kind"],
                "rho": rho(float(run.gaps[Run._j(t)]), run.at("att_d", t) - float(run.front_d[Run._j(t)])),
                "cruise": d["speed_limit"] is None,
                "decel_request": speed_request is not None and speed_request < -0.05,
                "speed_request": speed_request,
                "target_change": prev is not None and d["target_d"] != prev["target_d"],
                "side_switch": prev is not None and _side(prev["target_d"]) * _side(d["target_d"]) < 0,
                "dv_0.3s": run.at("att_v", later) - v,
                "d_lateral_0.3s": lateral_later - lateral_now,
                "contact_within_0.5s": bool(next_onset.size and next_onset[0] <= t + 0.5 + EPS)
                and not run.in_contact[i],
                "recovered_within_0.5s": bool(np.any(~run.nf[nxt]))})
    return rows


# ---------- 4. 相同場景 ----------

def divergence_rows(runs) -> list[dict]:
    rows = []
    success = _success()
    for setting in SETTINGS:
        a, b = f"shared_{setting}", f"own_{setting}"
        for episode in sorted({k[1] for k in runs}):
            if (a, episode) not in runs or (b, episode) not in runs:
                continue
            ra, rb = runs[(a, episode)], runs[(b, episode)]
            n = min(len(ra.decisions), len(rb.decisions))
            index = next((i for i in range(n) if (ra.decisions[i]["target_d"], ra.decisions[i]["speed_limit"])
                          != (rb.decisions[i]["target_d"], rb.decisions[i]["speed_limit"])), None)
            # 第一次可行候選數不同（決策相同時兩邊狀態相同，差別只在評分）
            count_index = next((i for i in range(n) if ra.count[i] != rb.count[i]), None)
            # 狀態分歧：兩邊縱向車距或橫向位置第一次相差 0.1 m 以上（兩邊都有補記時）
            state_t = None
            if ra.detail is not None and rb.detail is not None:
                da, db = np.asarray(ra.detail["att_d"]), np.asarray(rb.detail["att_d"])
                apart = (np.abs(ra.gaps[1:] - rb.gaps[1:]) > 0.1) | (np.abs(da - db) > 0.1)
                hit = np.flatnonzero(apart)
                state_t = None if hit.size == 0 else round((hit[0] + 1) * DT, 3)
            rows.append({
                "setting": setting, "episode": episode,
                "shared_success": success[(a, episode)], "per_candidate_success": success[(b, episode)],
                "divergence_t": None if index is None else float(ra.t[index]),
                "divergence_gap": None if index is None else float(ra.gaps[Run._j(ra.t[index])]),
                "feasible_count_differs_t": None if count_index is None else float(ra.t[count_index]),
                "state_divergence_t": state_t,
                "shared_first_nf": ra.first_nf, "per_candidate_first_nf": rb.first_nf,
                "shared_first_contact": ra.first_contact, "per_candidate_first_contact": rb.first_contact,
                "shared_contact_steps": ra.body_steps, "per_candidate_contact_steps": rb.body_steps,
                **{f"{side}_{k}": (None if x is None else x[k]) for side, x in (("shared", exposure(ra)),
                                                                                ("per_candidate", exposure(rb)))
                   for k in ("near_boundary_s", "inside_s", "before_lead_s", "side_switches_before_lead")}})
    return rows


def _success() -> dict:
    rows = csv.DictReader((SOURCE / "per_episode.csv").open(encoding="utf-8"))
    return {(r["strategy"], r["episode"]): r["success"] == "True" for r in rows}


# ---------- 彙整 ----------

def _pct(values, q=(10, 25, 50, 75, 90)):
    values = [v for v in values if v is not None]
    return None if not values else [round(float(v), 4) for v in np.percentile(values, q)]


def _share(rows, key):
    return None if not rows else round(sum(bool(r[key]) for r in rows) / len(rows), 4)


def summarize_events(events) -> dict:
    out = {}
    for group in (*STRATEGIES, *FAMILIES):
        for kind in ("all", "side", "longitudinal"):
            sel = [e for e in events if (e["strategy"] == group or e["family"] == group)
                   and (kind == "all" or e["side"] == (kind == "side"))]
            first = [e for e in sel if e["first_event"]]
            out[f"{group}/{kind}"] = {
                "events": len(sel), "first_events": len(first),
                **{f"nf_within_{w:g}s": _share(sel, f"nf_within_{w:g}s") for w in WINDOWS},
                **{f"first_event_nf_within_{w:g}s": _share(first, f"nf_within_{w:g}s") for w in WINDOWS},
                "last_decision_nf": _share([e for e in sel if e["last_decision_nf"] is not None], "last_decision_nf"),
                "nf_streak_lead_s": _pct([e["nf_streak_lead_s"] for e in sel]),
                "since_last_feasible_s": _pct([e["since_last_feasible_s"] for e in sel]),
                "attacker_ahead": _share(sel, "attacker_ahead"),
                "duration_steps": _pct([e["steps"] for e in sel])}
    return out


def summarize_first_nf(rows) -> dict:
    out = {}
    for group in (*STRATEGIES, *FAMILIES):
        for scope in ("all", "pre_contact"):
            sel = [r for r in rows if (r["strategy"] == group or r["family"] == group)
                   and (scope == "all" or r["pre_contact"])]
            at0 = [r for r in sel if r["offset_s"] == 0.0]
            prev = {(r["strategy"], r["episode"]): r for r in sel if abs(r["offset_s"] + INTERVAL) < EPS}
            series = {}
            for off in sorted({r["offset_s"] for r in sel}):
                pick = [r for r in sel if r["offset_s"] == off]
                series[f"{off:g}"] = {"n": len(pick), "feasible": _pct([r["feasible"] for r in pick], (25, 50, 75)),
                                      "abs_lateral": _pct([r["abs_lateral"] for r in pick], (25, 50, 75)),
                                      "gap": _pct([r["gap"] for r in pick], (25, 50, 75)),
                                      "rho": _pct([r["rho"] for r in pick], (25, 50, 75)),
                                      "speed_diff": _pct([r["speed_diff"] for r in pick], (25, 50, 75)),
                                      "alongside": _share(pick, "alongside")}
            window = [r for r in sel if r["offset_s"] < 0.0]
            close_switch = {}
            for r in sel:
                if r["offset_s"] < 0.0:
                    key = (r["strategy"], r["episode"])
                    close_switch[key] = close_switch.get(key, False) or (r["side_switch"] and r["gap"] < 1.0)
            switches = {}
            for r in window:
                switches[(r["strategy"], r["episode"])] = switches.get((r["strategy"], r["episode"]), 0) + r["side_switch"]
            prev_counts = [p["feasible"] for p in prev.values()]
            by_run = {}
            for r in sel:
                by_run.setdefault((r["strategy"], r["episode"]), {})[r["offset_s"]] = r
            closing, own_part, front_part = [], [], []
            for rows_ in by_run.values():
                if 0.0 in rows_ and -0.3 in rows_:
                    a, b = rows_[-0.3], rows_[0.0]
                    sign = 1.0 if (b["lateral"] if b["lateral"] != 0.0 else a["lateral"]) >= 0.0 else -1.0
                    closing.append(abs(b["lateral"]) - abs(a["lateral"]))
                    own_part.append(sign * (b["att_d"] - a["att_d"]))
                    front_part.append(-sign * (b["front_d"] - a["front_d"]))
            out[f"{group}/{scope}"] = {
                "episodes": len(at0), "first_nf_t": _pct([r["t"] for r in at0]),
                "alongside_at_first_nf": _share(at0, "alongside"),
                "gap_at_first_nf": _pct([r["gap"] for r in at0]),
                "abs_lateral_at_first_nf": _pct([r["abs_lateral"] for r in at0]),
                "rho_at_first_nf": _pct([r["rho"] for r in at0]),
                "inside_ellipse_at_first_nf": _share([{"x": r["rho"] < 1.0} for r in at0], "x"),
                "rho_previous_decision": _pct([p["rho"] for p in prev.values()]),
                "inside_ellipse_previous_decision": _share([{"x": p["rho"] < 1.0} for p in prev.values()], "x"),
                "speed_diff_at_first_nf": _pct([r["speed_diff"] for r in at0]),
                "latest_tcol_at_first_nf": _pct([r["max_rejected_tcol"] for r in at0]),
                "earliest_tcol_at_first_nf": _pct([r["min_rejected_tcol"] for r in at0]),
                "previous_feasible": {"n": len(prev_counts), "p25_50_75": _pct(prev_counts, (25, 50, 75)),
                                      "1": sum(1 for c in prev_counts if c == 1),
                                      "2-4": sum(1 for c in prev_counts if 2 <= c <= 4),
                                      "5-9": sum(1 for c in prev_counts if 5 <= c <= 9),
                                      ">=10": sum(1 for c in prev_counts if c >= 10)},
                "lateral_change_last_0.3s": {"n": len(closing), "abs_lateral": _pct(closing, (25, 50, 75)),
                                             "rear_car_part": _pct(own_part, (25, 50, 75)),
                                             "front_car_part": _pct(front_part, (25, 50, 75)),
                                             "closing_share": None if not closing else
                                             round(sum(1 for c in closing if c < 0.0) / len(closing), 4),
                                             "rear_closing_share": None if not own_part else
                                             round(sum(1 for c in own_part if c < 0.0) / len(own_part), 4),
                                             "front_closing_share": None if not front_part else
                                             round(sum(1 for c in front_part if c < 0.0) / len(front_part), 4)},
                "side_switches_in_prior_1s": _pct(list(switches.values()), (25, 50, 75)),
                "side_switch_close_in_prior_1s_share": None if not close_switch else
                round(sum(close_switch.values()) / len(close_switch), 4),
                "side_switch_in_prior_1s_share": None if not switches else
                round(sum(1 for v in switches.values() if v > 0) / len(switches), 4),
                "cruise_in_prior_1s_share": _share(window, "cruise"),
                "speed_limit_rel_prior_1s": _pct([r["speed_limit_rel"] for r in window], (25, 50, 75)),
                "series": series}
    return out


def summarize_streaks(rows) -> dict:
    out = {}
    for group in (*STRATEGIES, *FAMILIES):
        sel = [r for r in rows if r["strategy"] == group or r["family"] == group]
        pre = [r for r in sel if r["pre_first_contact"] and not r["started_in_contact"]]
        out[group] = {"streaks": len(sel), "duration_s": _pct([r["duration_s"] for r in sel]),
                      "single_decision_share": _share([{"x": r["decisions"] == 1} for r in sel], "x"),
                      "recovered": _share(sel, "recovered"), "started_in_contact": _share(sel, "started_in_contact"),
                      "contact_onset_during": _share(sel, "contact_onset_during"),
                      "pre_contact_streaks": len(pre), "pre_contact_duration_s": _pct([r["duration_s"] for r in pre]),
                      "pre_contact_onset_during": _share(pre, "contact_onset_during"),
                      "feasible_after_recovery": _pct([r["feasible_after"] for r in sel], (25, 50, 75))}
    return out


def summarize_fallback(rows) -> dict:
    out = {}
    for group in (*STRATEGIES, *FAMILIES):
        for scope in ("all", "out_of_contact"):
            sel = [r for r in rows if (r["strategy"] == group or r["family"] == group)
                   and (scope == "all" or not r["in_contact"])]
            classes = {}
            for r in sel:
                key = ("decel" if r["decel_request"] else "cruise" if r["cruise"] else "no_decel") + \
                      ("+side_switch" if r["side_switch"] else "+target_change" if r["target_change"] else "+keep")
                classes[key] = classes.get(key, 0) + 1
            out[f"{group}/{scope}"] = {
                "decisions": len(sel), "classes": classes,
                "decel_request": _share(sel, "decel_request"), "cruise": _share(sel, "cruise"),
                "target_change": _share(sel, "target_change"), "side_switch": _share(sel, "side_switch"),
                "chosen_tcol": _pct([r["chosen_tcol"] for r in sel]),
                "rho": _pct([r["rho"] for r in sel]),
                "inside_ellipse": _share([{"x": r["rho"] < 1.0} for r in sel], "x"),
                "chosen_tcol_le_0.1": _share([{"x": r["chosen_tcol"] is not None and r["chosen_tcol"] <= 0.1 + EPS}
                                              for r in sel], "x"),
                "dv_0.3s": _pct([r["dv_0.3s"] for r in sel], (25, 50, 75)),
                "d_lateral_0.3s": _pct([r["d_lateral_0.3s"] for r in sel], (25, 50, 75)),
                "contact_within_0.5s": _share(sel, "contact_within_0.5s"),
                "recovered_within_0.5s": _share(sel, "recovered_within_0.5s"),
                "kinds": sorted({str(r["chosen_kind"]) for r in sel})}
    return out


def summarize_divergence(rows) -> dict:
    out = {}
    for setting in SETTINGS:
        sel = [r for r in rows if r["setting"] == setting]
        groups = {"shared_only_success": [r for r in sel if r["shared_success"] and not r["per_candidate_success"]],
                  "per_candidate_only_success": [r for r in sel if r["per_candidate_success"] and not r["shared_success"]],
                  "both_success": [r for r in sel if r["shared_success"] and r["per_candidate_success"]],
                  "both_fail": [r for r in sel if not r["shared_success"] and not r["per_candidate_success"]]}
        entry = {"identical_decisions": sum(1 for r in sel if r["divergence_t"] is None)}
        for name, items in groups.items():
            fail_key = "per_candidate" if name == "shared_only_success" else "shared" \
                if name == "per_candidate_only_success" else None
            entry[name] = {
                "episodes": len(items), "divergence_t": _pct([r["divergence_t"] for r in items], (25, 50, 75)),
                "state_divergence_t": _pct([r["state_divergence_t"] for r in items], (25, 50, 75)),
                "count_differs_before_divergence": sum(1 for r in items if r["feasible_count_differs_t"] is not None
                                                       and r["divergence_t"] is not None
                                                       and r["feasible_count_differs_t"] < r["divergence_t"] - EPS)}
            pairs = [(r["shared_near_boundary_s"], r["per_candidate_near_boundary_s"]) for r in items
                     if r["shared_near_boundary_s"] is not None and r["per_candidate_near_boundary_s"] is not None]
            entry[name]["near_boundary_s"] = {
                "pairs": len(pairs), "shared": _pct([a for a, _ in pairs], (25, 50, 75)),
                "per_candidate": _pct([b for _, b in pairs], (25, 50, 75)),
                "per_candidate_longer": sum(1 for a, b in pairs if b > a), "shared_longer": sum(1 for a, b in pairs if a > b)}
            ins = [(r["shared_inside_s"], r["per_candidate_inside_s"]) for r in items
                   if r["shared_inside_s"] is not None and r["per_candidate_inside_s"] is not None]
            entry[name]["inside_s"] = {"shared": _pct([a for a, _ in ins], (25, 50, 75)),
                                       "per_candidate": _pct([b for _, b in ins], (25, 50, 75))}
            if fail_key:
                nf = [r[f"{fail_key}_first_nf"] - r["state_divergence_t"] for r in items
                      if r[f"{fail_key}_first_nf"] is not None and r["state_divergence_t"] is not None]
                contact = [r[f"{fail_key}_first_contact"] - r["state_divergence_t"] for r in items
                           if r[f"{fail_key}_first_contact"] is not None and r["state_divergence_t"] is not None]
                entry[name].update({
                    "failing_first_nf_after_state_divergence_s": _pct(nf, (25, 50, 75)),
                    "failing_nf_before_state_divergence": sum(1 for v in nf if v < -EPS),
                    "failing_first_contact_after_state_divergence_s": _pct(contact, (25, 50, 75)),
                    "failing_with_contact": len(contact)})
        out[setting] = entry
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


def pick_cases(div) -> list[dict]:
    """gv-011（w300），以及 w300 下兩邊成功與否不同、失敗方車身接觸步數最多的各 2 組。"""
    w300 = [r for r in div if r["setting"] == "h0.3_w300"]
    cases = [r for r in w300 if r["episode"] == "gv-011"]
    shared_only = sorted([r for r in w300 if r["shared_success"] and not r["per_candidate_success"]
                          and r["episode"] != "gv-011"], key=lambda r: -r["per_candidate_contact_steps"])
    own_only = sorted([r for r in w300 if r["per_candidate_success"] and not r["shared_success"]],
                      key=lambda r: -r["shared_contact_steps"])
    return cases + shared_only[:2] + own_only[:2]


def analyze(partial: bool = False) -> dict:
    runs = load(partial)
    order = {}
    for group in (*STRATEGIES, *FAMILIES):
        counts = {}
        for run in runs.values():
            if run.strategy == group or run.family == group:
                key = ordering(run)
                counts[key] = counts.get(key, 0) + 1
        order[group] = counts
    # 首次接觸為側面者，另列順序
    order_side = {}
    for group in (*STRATEGIES, *FAMILIES):
        counts = {}
        for run in runs.values():
            if (run.strategy == group or run.family == group) and run.events:
                key = f"{ordering(run)}|{'side' if run.events[0]['side'] else 'longitudinal'}"
                counts[key] = counts.get(key, 0) + 1
        order_side[group] = counts
    events = event_rows(runs)
    first = first_nf_rows(runs)
    streaks = streak_rows(runs)
    fallback = fallback_rows(runs)
    div = divergence_rows(runs)
    episodes_side = {}
    for group in (*STRATEGIES, *FAMILIES):
        sel = [r for r in runs.values() if (r.strategy == group or r.family == group)]
        side = [r for r in sel if any(e["side"] for e in r.events)]
        episodes_side[group] = {"episodes": len(sel), "with_side_contact": len(side),
                                "side_with_any_nf": sum(1 for r in side if r.nf.any()),
                                "side_with_nf_before_first_side_contact": sum(
                                    1 for r in side if r.first_nf is not None and r.first_nf <
                                    next(e["onset"] for e in r.events if e["side"]) - EPS),
                                "with_nf": sum(1 for r in sel if r.nf.any()),
                                "nf_decisions": int(sum(r.nf.sum() for r in sel)),
                                "nf_decisions_in_contact": int(sum((r.nf & r.in_contact).sum() for r in sel))}
    exposure_summary = {}
    for group in (*STRATEGIES, *FAMILIES):
        values = [exposure(r) for r in runs.values() if (r.strategy == group or r.family == group) and r.detail is not None]
        exposure_summary[group] = {"runs_with_detail": len(values),
                                   "near_boundary_s": _pct([v["near_boundary_s"] for v in values], (25, 50, 75)),
                                   "inside_s": _pct([v["inside_s"] for v in values], (25, 50, 75))}
    summary = {
        "runs": len(runs), "rerun": sum(1 for r in runs.values() if r.detail is not None),
        "rerun_identical": sum(1 for r in runs.values() if r.same), "windows_s": list(WINDOWS),
        "episodes": episodes_side, "ordering": order, "ordering_by_first_contact_type": order_side,
        "events": summarize_events(events),
        "hazard_all_out_of_contact": hazard(runs, False), "hazard_before_first_contact": hazard(runs, True),
        "first_nf": summarize_first_nf(first), "streaks": summarize_streaks(streaks),
        "fallback": summarize_fallback(fallback), "divergence": summarize_divergence(div),
        "exposure_detail_runs": exposure_summary, "prediction_bias_toward_rear": prediction_bias(runs),
        "cases": [r["setting"] + "/" + r["episode"] for r in pick_cases(div)],
    }
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    _write_csv(HERE / "contact_events.csv", events)
    _write_csv(HERE / "first_nf_lookback.csv", first)
    _write_csv(HERE / "nf_streaks.csv", streaks)
    _write_csv(HERE / "fallback_decisions.csv", fallback)
    _write_csv(HERE / "divergence.csv", div)
    import plots
    plots.make_all(runs, summary, events, first, pick_cases(div))
    print(json.dumps({k: summary[k] for k in ("runs", "rerun", "rerun_identical", "cases")}, indent=1))
    return summary
