"""四輸出 RBF GP（paper_gp_v1）在目前防守設定下的多步準度；給定後車實際軌跡，前車只用平均遞迴推演 1 s。

    python replay.py     先重放 100 場（states/，只在本機）
    python analysis.py   推演、統計、圖：summary.json、tables.md、errors.csv、horizon.png、defense_effect.png、nf_blocking.png

推演不使用前車未來真值：第 0 步用前車真實狀態與過去 0.4 s 的真實 d，之後的狀態與歷史都來自推演本身。
"""

from concurrent.futures import ProcessPoolExecutor
import csv
import importlib.util
import json
import math
import os
import pickle
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache/matplotlib"))

import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import main  # noqa: E402
from core.track_geometry import track_length, track_to_world_points_unchecked  # noqa: E402
from strategy.interaction_features import PAPER_FEATURES, heading_error  # noqa: E402
from strategy.paper_gp import PaperGpModel, training_inputs  # noqa: E402

MODEL = "models/compact/paper_gp_v1.npz"
DT, STRIDE, NODES, BACK = 0.02, 5, 10, 4
HORIZONS = (1, 3, 5, 10)                    # 節點：0.1、0.3、0.5、1.0 s
OUTPUTS = ("s", "d", "heading", "speed")
UNITS = {"s": "m", "d": "m", "heading": "rad", "speed": "m/s"}
GROUPS = (("1～2 m", 1.0, 2.0), ("0.8～1 m", 0.8, 1.0), ("0.6～0.8 m", 0.6, 0.8),
          ("0～0.6 m", 0.0, 0.6), ("−0.6～0 m", -0.6, 0.0))
BOOT, SEED = 1000, 20261231


def wrap(a):
    return np.remainder(a + math.pi, 2 * math.pi) - math.pi


# ---------- 起點 ----------

def progress_of(s, length):
    step = (np.diff(s, axis=1) + length / 2) % length - length / 2
    return np.concatenate((np.zeros((len(s), 1)), np.cumsum(step, axis=1)), axis=1)


def build(episode, rear, front, steps, gap, flags, length, extra=None) -> dict:
    """把一場的逐步紀錄切成起點：後車 1 s 軌跡、兩車過去 0.4 s 的 d、前車真值（只用來算誤差）。"""
    j = np.asarray(steps, dtype=int)
    nodes = j[:, None] + STRIDE * np.arange(NODES + 1)
    past = j[:, None] - STRIDE * np.arange(BACK, 0, -1)          # −0.4、−0.3、−0.2、−0.1 s
    window = j[:, None] + np.arange(NODES * STRIDE + 1)
    truth = front[nodes].copy()
    truth[:, :, 0] = progress_of(front[nodes][:, :, 0], length)
    return {"episode": np.full(len(j), episode), "step": j, "gap": gap[j], "rear": rear[nodes],
            "rear_past": rear[past][:, :, 1], "front0": front[j], "front_past": front[past][:, :, 1], "truth": truth,
            **{k: v[window].any(axis=1) for k, v in flags.items()}, **(extra or {})}


def stack(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def current_moments(length):
    parts = []
    for path in sorted((HERE / "states").glob("gv-[0-9][0-9][0-9].npz")):
        z = np.load(path)
        steps = z["moment_step"]
        train = z["train_front"].copy()
        train[:, :, 0] = progress_of(train[:, :, 0], length)
        nf = np.flatnonzero(z["decision_nf"])
        first = round(float(z["decision_t"][nf[0]]) / DT) if nf.size else -1
        body = np.flatnonzero(z["body"])
        contact = int(body[0]) if body.size else 10**6
        on_grid = (steps - 20) % STRIDE == 0
        decision = np.isin(steps, np.round(z["decision_t"] / DT).astype(int))
        n = len(steps)
        parts.append(build(path.stem, z["rear"], z["front"], steps, z["gap"], {"box": z["box"], "body": z["body"]},
                           length, {"train_truth": train, "grid": on_grid, "decision": decision,
                                    "first_nf": np.full(n, first), "first_contact": np.full(n, contact)}))
    return stack(parts)


def old_moments():
    """11/25 離線多步評估的近距離測試集：同 12 場、同 735 個起點（0～2 m、窗內碰撞框未重疊）。"""
    folder = PROJECT_ROOT / "reports/experiments/2026-11-25_paper_multistep_offline"
    spec = importlib.util.spec_from_file_location("paper_multistep", folder / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = PROJECT_ROOT / "data/training/close_range_20261124"
    track, _, episodes = module.load_recordings(data)
    metadata = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    _, test = module.train_eval_module().close_split({i["id"]: i for i in metadata["run"]["scenarios"]})
    length, parts = track_length(track), []
    chosen = {}
    for episode, _, step, _ in module.moments(episodes, track, set(test), STRIDE, (0.0, 2.0)):
        chosen.setdefault(episode, []).append(step)
    for item in episodes:
        if item.episode_id not in chosen:
            continue
        def table(name):
            obs = [f.observations[name] for f in item.frames]
            return np.array([(o.track_position.s, o.track_position.d, heading_error(o, track), o.state.velocity)
                             for o in obs])
        rear, front = table("rear"), table("front")
        gap = (front[:, 0] - rear[:, 0] + length / 2) % length - length / 2
        box = np.array([bool(f.collision_pairs) for f in item.frames])
        parts.append(build(item.episode_id, rear, front, chosen[item.episode_id], gap, {"box": box}, length))
    return track, stack(parts), metadata["run"]["configs"]["defense_config"], metadata["track"]["width"]


# ---------- 推演 ----------

def curvature(track, s, spacing=0.5):
    """centerline_curvature 的批次版。"""
    def point(offset):
        return np.asarray(track_to_world_points_unchecked((s + offset) % track_length(track), np.zeros(len(s)), track))
    a, b, c = point(-spacing), point(0.0), point(spacing)
    u, v = b - a, c - a
    den = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) * np.linalg.norm(c - b, axis=1)
    return 2 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / den


def rollout(model, track, m):
    """批次版的 PaperRolloutOvertakingStrategy._mean_rollouts（自車未來＝實際軌跡），另保留航向誤差與車速。"""
    n, length = len(m["step"]), track_length(track)
    s, d, psi, v = (m["front0"][:, i].copy() for i in range(4))
    out = np.zeros((n, NODES + 1, 4))
    out[:, 0, 1:] = m["front0"][:, 1:]
    front_d = np.concatenate((m["front_past"], np.zeros((n, NODES + 1))), axis=1)   # 索引 k+BACK；未來欄位只放推演值
    front_d[:, BACK] = d
    rear_d = np.concatenate((m["rear_past"], m["rear"][:, :, 1]), axis=1)
    active, exit_step = np.ones(n, dtype=bool), np.full(n, -1)
    exit_reason = np.full(n, "", dtype=object)
    first_rows = None
    for k in range(NODES):
        i = k + BACK
        rear = m["rear"][:, k]
        gap = (s - rear[:, 0] + length / 2) % length - length / 2
        X = np.column_stack((gap, d, psi, v, rear[:, 1], rear[:, 2], rear[:, 3],
                             *(curvature(track, s + z * model.curvature_lookahead) for z in range(3)),
                             rear_d[:, i - 2] - rear_d[:, i - 4], front_d[:, i - 2] - front_d[:, i - 4],
                             rear_d[:, i] - rear_d[:, i - 2], d - front_d[:, i - 2]))
        if k == 0:
            first_rows = X
        reasons = np.array([r or "" for r in model.check_rows(X)], dtype=object)
        leaving = active & (reasons != "")
        exit_step[leaving], exit_reason[leaving] = k, reasons[leaving]
        active &= ~leaving
        delta = np.zeros((n, 4))
        delta[:, 0] = v * 0.1                                  # 退出者：等速、等 d、航向誤差與車速不變（同線上）
        rows = np.flatnonzero(active)
        for part in np.array_split(rows, max(1, len(rows) // 1000)):
            if len(part):
                delta[part] = model.predict_mean(X[part])
        s, d = (s + delta[:, 0]) % length, d + delta[:, 1]
        psi, v = wrap(psi + delta[:, 2]), np.maximum(v + delta[:, 3], 0.0)
        out[:, k + 1] = np.column_stack((out[:, k, 0] + delta[:, 0], d, psi, v))
        front_d[:, i + 1] = d
    return out, exit_step, exit_reason, first_rows


def rollout_part(part, check):
    """子程序：推演一段起點；check=True 時另抽樣與線上程式比對。賽道與 11/25 相同（只有路寬不同，推演不用路寬）。"""
    model, track = PaperGpModel.load(MODEL), main.create_demo_track()
    result = rollout(model, track, part)
    return (*result, check_rollout(model, track, part, result[0], count=10) if check else None)


def parallel_rollout(pool, m, chunk=500):
    n = len(m["step"])
    order = np.random.default_rng(SEED).permutation(n)      # 打散，讓各段的抽樣核對涵蓋不同場次
    pieces = np.array_split(order, max(1, math.ceil(n / chunk)))
    futures = [pool.submit(rollout_part, {k: v[p] for k, v in m.items()}, i < 4) for i, p in enumerate(pieces)]
    return pieces, futures


def collect(pieces, futures):
    results = [f.result() for f in futures]
    back = np.argsort(np.concatenate(pieces))
    checks = [r[4] for r in results if r[4]]
    return (*(np.concatenate([r[i] for r in results])[back] for i in range(4)),
            {"compared": sum(c["compared"] for c in checks), "max_abs_diff_m": max(c["max_abs_diff_m"] for c in checks)})


def constant(m):
    """定速、定橫向：Δs＝v·t、d 不變；航向誤差與車速也不變（同 11/25 的基準）。"""
    out = np.repeat(m["front0"][:, None, :], NODES + 1, axis=1)
    out[:, :, 0] = m["front0"][:, 3][:, None] * np.arange(NODES + 1) * 0.1
    return out


def error(prediction, truth):
    e = prediction - truth
    e[..., 2] = wrap(e[..., 2])
    return e


def check_rollout(model, track, m, prediction, count=40) -> dict:
    """抽樣與線上程式 _mean_rollouts 比對 s、d；第 0 步超出範圍者線上會退回，不比。"""
    from core.pure_pursuit import PurePursuitConfig
    from core.track_geometry import track_tangent_angle, track_to_world
    from core.vehicle_state import VehicleState
    from strategy.bicycle_prediction import BicyclePrediction, BicyclePredictionConfig
    from strategy.interaction_features import LateralHistory
    from strategy.observations import create_vehicle_observation
    from strategy.paper_rollout_overtaking import PaperRolloutOvertakingStrategy
    controller = PurePursuitConfig(1.0, 5.0, 1.5, 5.0, main.MODEL_CONFIG.max_steering_angle, max_deceleration=5.0)
    config = BicyclePredictionConfig(main.MODEL_CONFIG, controller, main.OFFSET_PATH_CONFIG)
    strategy = PaperRolloutOvertakingStrategy(main.PAPER_ROLLOUT_OVERTAKING_CONFIG, config,
                                              {"r": config, "f": config}, model)
    def state(row):
        x, y = track_to_world(row[0], row[1], track)
        return VehicleState(float(x), float(y), track_tangent_angle(row[0], track) + row[2], float(row[3]))
    rng, worst, used = np.random.default_rng(SEED), 0.0, 0
    for i in rng.choice(len(m["step"]), count, replace=False):
        rear = [create_vehicle_observation("r", state(r), main.VEHICLE_GEOMETRY, track) for r in m["rear"][i]]
        front = create_vehicle_observation("f", state(m["front0"][i]), main.VEHICLE_GEOMETRY, track)
        strategy.history = LateralHistory(1.0)
        for b in range(BACK):   # LateralHistory 只需要 d
            strategy.history._records.setdefault("r", __import__("collections").deque()).append(
                (1.0 - 0.1 * (BACK - b), float(m["rear_past"][i, b])))
            strategy.history._records.setdefault("f", __import__("collections").deque()).append(
                (1.0 - 0.1 * (BACK - b), float(m["front_past"][i, b])))
        plan = BicyclePrediction(tuple(o.state for o in rear), tuple(np.arange(NODES + 1) * 0.1),
                                 tuple(round(0.1 * k, 10) for k in range(NODES + 1)),
                                 tuple(o.track_position.d for o in rear))
        result, reason = strategy._mean_rollouts(rear[0], front, track, 1.0, [(plan, 0.0)])
        if result is None:
            continue
        used += 1
        worst = max(worst, float(np.abs(result[0].mean_d - prediction[i, :, 1]).max()),
                    float(np.abs(result[0].mean_progress - prediction[i, :, 0]).max()))
    return {"compared": used, "max_abs_diff_m": worst}


# ---------- 統計 ----------

def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 5)


def stats(e):
    a = np.abs(e)
    return {"n": int(len(e)), "mae": r4(a.mean()), "p90": r4(np.percentile(a, 90)), "bias": r4(e.mean())} if len(e) \
        else {"n": 0, "mae": None, "p90": None, "bias": None}


def in_group(gap, low, high):
    return (gap >= low) & ((gap < high) | ((high == 2.0) & (gap <= high)))


def group_table(m, errors, keep):
    out = {}
    for name, low, high in GROUPS:
        sel = keep & in_group(m["gap"], low, high)
        out[name] = {"n": int(sel.sum()), "episodes": len(set(m["episode"][sel])),
                     **{method: {f"{k / 10:g}s": {o: stats(e[sel, k, i]) for i, o in enumerate(OUTPUTS)}
                                 for k in HORIZONS} for method, e in errors.items()}}
    return out


def boot(values, episodes, statistic=np.mean):
    """以場為單位重抽的 95% 區間。values 可為 (n,) 或 (n, c)。"""
    ids, inverse = np.unique(episodes, return_inverse=True)
    if len(ids) < 2:
        return None
    members = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    rng = np.random.default_rng(SEED)
    draws = [statistic(values[np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])])
             for _ in range(BOOT)]
    return [r4(v) for v in np.nanpercentile(draws, [2.5, 97.5])]


def blocking(m, prediction, sel, truth=None):
    """前車朝後車方向的位移。方向取推演終點時後車相對前車起點的那一側（rear_at_h）或起點當下（rear_now）。"""
    truth = m["truth"] if truth is None else truth
    out = {"n": int(sel.sum()), "episodes": len(set(m["episode"][sel]))}
    if out["n"] == 0:
        return out
    for k in HORIZONS:
        entry = {}
        for name, rear_d in (("rear_now", m["rear"][:, 0, 1]), ("rear_at_h", m["rear"][:, k, 1])):
            sign = np.where(rear_d - m["front0"][:, 1] >= 0, 1.0, -1.0)
            actual = (sign * (truth[:, k, 1] - m["front0"][:, 1]))[sel]
            predicted = (sign * (prediction[:, k, 1] - m["front0"][:, 1]))[sel]
            under, ids = actual - predicted, m["episode"][sel]
            entry[name] = {"actual_mean": r4(actual.mean()), "predicted_mean": r4(predicted.mean()),
                           "under_mean": r4(under.mean()), "under_mean_ci": boot(under, ids),
                           "under_median": r4(np.median(under)), "under_share": r4((under > 0).mean()),
                           "under_p10": r4(np.percentile(under, 10)), "under_p90": r4(np.percentile(under, 90)),
                           "under_gt_5cm": r4((under > 0.05).mean()), "over_gt_5cm": r4((under < -0.05).mean()),
                           "ratio": r4(predicted.sum() / actual.sum()),
                           "slope": r4((predicted * actual).sum() / (actual**2).sum())}
        out[f"{k / 10:g}s"] = entry
    return out


def distribution(X, training):
    """各欄位的 5／50／95 百分位，以及到最近訓練輸入的距離（各欄以訓練標準差正規化的歐氏距離）。"""
    return {name: [r4(v) for v in np.percentile(X[:, i], [5, 50, 95])] for i, name in enumerate(PAPER_FEATURES)}


def main_analysis():
    started = time.perf_counter()
    model = PaperGpModel.load(MODEL)
    training = training_inputs(model.predictors[0])
    scale = training.std(axis=0)
    tree = cKDTree(training / scale)
    track = main.create_demo_track()
    new = current_moments(track_length(track))
    old_track, old, _, _ = old_moments()
    summary = {"model": MODEL, "training_rows": len(training), "curvature_same_track": bool(
        np.array_equal(np.asarray(track.centerline), np.asarray(old_track.centerline)))}
    assert summary["curvature_same_track"]
    data = {}
    # 推演結果存在本機 states/rollout.pkl；重放或模型改變時加 --fresh 重算
    cache = HERE / "states" / "rollout.pkl"
    if cache.exists() and "--fresh" not in sys.argv:
        jobs = pickle.loads(cache.read_bytes())
        assert all(np.array_equal(jobs[k][0]["step"], m["step"]) for k, m in (("current", new), ("old", old)))
    else:
        with ProcessPoolExecutor(8) as pool:
            jobs = {name: (m, *parallel_rollout(pool, m)) for name, m in (("current", new), ("old", old))}
            jobs = {name: (m, collect(pieces, futures)) for name, (m, pieces, futures) in jobs.items()}
        cache.write_bytes(pickle.dumps(jobs))
    for name, (m, (prediction, exit_step, reason, rows, check)) in jobs.items():
        usable = exit_step != 0
        near = tree.query(rows / scale)[0]
        data[name] = {"m": m, "gp": prediction, "constant": constant(m), "exit": exit_step, "usable": usable,
                      "reason": reason, "rows": rows, "near": near}
        summary[f"{name}_rollout_check"] = check
        print(name, len(m["step"]), "moments", summary[f"{name}_rollout_check"], f"{time.perf_counter() - started:.0f} s",
              flush=True)
    c, o = data["current"], data["old"]
    m = c["m"]
    keep = m["grid"] & c["usable"] & ~m["body"]
    keep_box = keep & ~m["box"]
    keep_old = o["usable"]
    c["errors"] = {k: error(c[k], m["truth"]) for k in ("gp", "constant")}
    o["errors"] = {k: error(o[k], old["truth"]) for k in ("gp", "constant")}
    # 樣本篩選
    summary["samples"] = {}
    for name, low, high in GROUPS:
        g = m["grid"] & in_group(m["gap"], low, high)
        go = in_group(old["gap"], low, high)
        reasons = {}
        for r in c["reason"][g & ~m["body"] & ~c["usable"]]:
            reasons[r] = reasons.get(r, 0) + 1
        summary["samples"][name] = {
            "moments": int(g.sum()), "body_contact_in_window": int((g & m["body"]).sum()),
            "out_of_range_at_start": int((g & ~m["body"] & ~c["usable"]).sum()), "out_of_range_reasons": reasons,
            "used": int((g & keep).sum()), "box_overlap_in_window": int((g & keep & m["box"]).sum()),
            "left_range_midway_share": r4((c["exit"][g & keep] > 0).mean()) if (g & keep).any() else None,
            "old_used": int((go & keep_old).sum()),
            "old_left_range_midway_share": r4((o["exit"][go & keep_old] > 0).mean()) if (go & keep_old).any() else None,
            "training_rows": int(in_group(training[:, 0], low, high).sum()),
            "nearest_training_median": r4(np.median(c["near"][g & keep])) if (g & keep).any() else None,
            "nearest_training_p90": r4(np.percentile(c["near"][g & keep], 90)) if (g & keep).any() else None,
            "old_nearest_training_median": r4(np.median(o["near"][go & keep_old])) if (go & keep_old).any() else None}
    summary["current"] = group_table(m, c["errors"], keep)
    summary["current_no_box_overlap"] = group_table(m, c["errors"], keep_box)
    summary["old"] = group_table(old, o["errors"], keep_old)
    whole = in_group(old["gap"], 0.0, 2.0)
    summary["old_reproduction"] = {
        "used": int(keep_old.sum()), **{f"{k / 10:g}s_{out}_mae": r4(np.abs(o["errors"]["gp"][keep_old & whole, k, i]).mean())
                                        for k in (5, 10) for i, out in ((0, "s"), (1, "d"))}}
    # GP 減定速的 d MAE 差（負值表示 GP 較準），以場為單位的 95% 區間
    summary["gp_minus_constant_d"] = {}
    for name, low, high in GROUPS:
        sel = keep & in_group(m["gap"], low, high)
        diff = np.abs(c["errors"]["gp"][sel][:, :, 1]) - np.abs(c["errors"]["constant"][sel][:, :, 1])
        summary["gp_minus_constant_d"][name] = {f"{k / 10:g}s": {"diff": r4(diff[:, k].mean()),
                                                               "ci": boot(diff[:, k], m["episode"][sel])} for k in HORIZONS}
    # 訓練時守方設定的影子真值：同一起點、同一後車軌跡
    shadow_err = error(c["gp"], m["train_truth"])
    difference = m["truth"][..., 1] - m["train_truth"][..., 1]
    summary["defense_effect"] = {}
    for name, low, high in GROUPS:
        sel = keep & in_group(m["gap"], low, high)
        ids, entry = m["episode"][sel], {"n": int(sel.sum()),
                                         "same_behaviour_share": r4((np.abs(difference[sel]).max(axis=1) < 1e-9).mean())}
        for k in HORIZONS:
            a, b = np.abs(c["errors"]["gp"][sel, k, 1]), np.abs(shadow_err[sel, k, 1])
            entry[f"{k / 10:g}s"] = {
                "gp_mae_current": r4(a.mean()), "gp_mae_training_defense": r4(b.mean()),
                "p90_current": r4(np.percentile(a, 90)), "p90_training_defense": r4(np.percentile(b, 90)),
                "mae_diff": r4((a - b).mean()), "mae_diff_ci": boot(a - b, ids),
                "defense_abs_d_diff_mean": r4(np.abs(difference[sel, k]).mean()),
                "defense_abs_d_diff_p90": r4(np.percentile(np.abs(difference[sel, k]), 90)),
                "defense_differs_gt_5cm": r4((np.abs(difference[sel, k]) > 0.05).mean())}
        changed = sel & (np.abs(difference).max(axis=1) >= 0.05)
        entry["when_defenses_differ_gt_5cm"] = {
            "n": int(changed.sum()), **{f"{k / 10:g}s": {
                "current": r4(np.abs(c["errors"]["gp"][changed, k, 1]).mean()),
                "training_defense": r4(np.abs(shadow_err[changed, k, 1]).mean())} for k in (5, 10) if changed.any()}}
        summary["defense_effect"][name] = entry
    # 分布：與訓練輸入的距離、相同距離下的誤差
    summary["distribution"] = {name: {"training": distribution(training[in_group(training[:, 0], low, high)], training)
                                      if in_group(training[:, 0], low, high).any() else None,
                                      "current": distribution(c["rows"][keep & in_group(m["gap"], low, high)], training),
                                      "old": distribution(o["rows"][keep_old & in_group(old["gap"], low, high)], training)
                                      if (keep_old & in_group(old["gap"], low, high)).any() else None}
                               for name, low, high in GROUPS}
    edges = [0, 0.5, 1.0, 1.5, 2.0, np.inf]
    summary["error_by_training_distance"] = {}
    for name, d, sel, gap in (("current", c, keep, m["gap"]), ("old", o, keep_old, old["gap"])):
        sel = sel & in_group(gap, 0.0, 2.0)
        summary["error_by_training_distance"][name] = [
            {"from": a, "to": None if np.isinf(b) else b, "n": int(x.sum()),
             "d_mae_0.5s": r4(np.abs(d["errors"]["gp"][x, 5, 1]).mean()) if x.any() else None,
             "d_mae_1s": r4(np.abs(d["errors"]["gp"][x, 10, 1]).mean()) if x.any() else None}
            for a, b in zip(edges, edges[1:]) for x in [sel & (d["near"] >= a) & (d["near"] < b)]]
    # 兩車橫向距離 |rear_d − front_d| 的涵蓋；欄位 4 為 rear_d、1 為 front_d
    summary["lateral_separation"] = {}
    for name, low, high in GROUPS:
        entry = {}
        for label, X, sel in (("training", training, np.ones(len(training), bool)), ("current", c["rows"], keep),
                              ("old", o["rows"], keep_old)):
            v = np.abs(X[:, 4] - X[:, 1])[sel & in_group(X[:, 0], low, high)]
            entry[label] = {"n": len(v), **({"p5_50_95": [r4(q) for q in np.percentile(v, [5, 50, 95])],
                                             "below_0.3": r4((v < 0.3).mean()), "0.3_to_0.6": r4(((v >= 0.3) & (v < 0.6)).mean())}
                                            if len(v) else {})}
        summary["lateral_separation"][name] = entry
    summary["error_by_separation"] = {}
    separation = np.abs(m["rear"][:, 0, 1] - m["front0"][:, 1])
    for name, low, high in GROUPS[3:]:
        summary["error_by_separation"][name] = []
        for a, b in ((0.0, 0.3), (0.3, 0.5), (0.5, 0.6), (0.6, 2.0)):
            x = keep & in_group(m["gap"], low, high) & (separation >= a) & (separation < b)
            t = in_group(training[:, 0], low, high) & (np.abs(training[:, 4] - training[:, 1]) >= a) \
                & (np.abs(training[:, 4] - training[:, 1]) < b)
            summary["error_by_separation"][name].append({"from": a, "to": b, "n": int(x.sum()), "training_rows": int(t.sum()), **(
                {f"{key}_{k / 10:g}s": r4(np.abs(e[x, k, 1]).mean()) for k in HORIZONS for key, e in (
                    ("gp", c["errors"]["gp"]), ("constant", c["errors"]["constant"]),
                    ("gp_vs_training_defense", shadow_err))} if x.any() else {})})
    # 後車在 0.5 s 內橫移量相近時的誤差（0～2 m）
    summary["error_by_rear_motion"] = {}
    for label, d, sel in (("current", c, keep), ("old", o, keep_old)):
        path = d["m"]["rear"][:, :6, 1]
        travel = path.max(axis=1) - path.min(axis=1)
        sel = sel & in_group(d["m"]["gap"], 0.0, 2.0)
        summary["error_by_rear_motion"][label] = [
            {"from": a, "to": b, "n": int(x.sum()), "d_mae_0.5s": r4(np.abs(d["errors"]["gp"][x, 5, 1]).mean()) if x.any() else None,
             "constant_d_mae_0.5s": r4(np.abs(d["errors"]["constant"][x, 5, 1]).mean()) if x.any() else None}
            for a, b in ((0, 0.02), (0.02, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 2.0))
            for x in [sel & (travel >= a) & (travel < b)]]
    # 首次 no_feasible 前 1 s（決策時刻，不含當次）；首次接觸之前
    lag = m["first_nf"] - m["step"]
    has = (m["first_nf"] >= 0) & (m["first_nf"] < m["first_contact"])
    before = has & m["decision"] & (lag > 0) & (lag <= 50) & c["usable"]
    other = m["grid"] & c["usable"] & (m["step"] < m["first_contact"]) & ((m["first_nf"] < 0) | (lag > 50))
    behind = m["gap"] >= 0.0
    firsts = {e: (f, k) for e, f, k in zip(m["episode"], m["first_nf"], m["first_contact"])}
    nf = {"episodes_with_nf": int(sum(f >= 0 for f, _ in firsts.values())),
          "nf_before_first_contact": int(sum(0 <= f < k for f, k in firsts.values())),
          "before_nf": blocking(m, c["gp"], before & ~m["body"]),
          "before_nf_contact_included": blocking(m, c["gp"], before),
          "before_nf_rear_behind": blocking(m, c["gp"], before & ~m["body"] & behind),
          "before_nf_vs_training_defense": blocking(m, c["gp"], before & ~m["body"], m["train_truth"]),
          "before_nf_constant": blocking(m, c["constant"], before & ~m["body"]),
          "other_moments": blocking(m, c["gp"], other & ~m["body"])}
    nf["errors_before_nf"] = {method: {f"{k / 10:g}s": {name: stats(e[before & ~m["body"], k, i])
                                                        for i, name in enumerate(OUTPUTS)} for k in HORIZONS}
                              for method, e in c["errors"].items()}
    nf["by_group"] = {name: {"before_nf": blocking(m, c["gp"], before & ~m["body"] & in_group(m["gap"], low, high)),
                             "other": blocking(m, c["gp"], other & ~m["body"] & in_group(m["gap"], low, high))}
                      for name, low, high in GROUPS}
    nf["by_lead"] = {f"{a / 50:g}-{b / 50:g}s": blocking(m, c["gp"], before & ~m["body"] & (lag > a) & (lag <= b))
                     for a, b in ((0, 15), (15, 30), (30, 50))}
    summary["no_feasible"] = nf
    summary["all_moments_blocking"] = {name: blocking(m, c["gp"], keep & in_group(m["gap"], low, high))
                                       for name, low, high in GROUPS}
    summary["wall_seconds"] = round(time.perf_counter() - started, 1)
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_csv(c, o, keep, keep_old)
    np.savez_compressed(HERE / "states" / "analysis.npz", gp=c["gp"], truth=m["truth"], train=m["train_truth"],
                        gap=m["gap"], episode=m["episode"], step=m["step"], keep=keep, before=before)
    write_tables(summary)
    import plots
    plots.draw(summary)
    print(f"done in {time.perf_counter() - started:.0f} s")
    return summary


def write_tables(summary):
    """tables.md：各組 4 個輸出 × 4 個時域的 MAE／P90，目前、定速與 11/25。"""
    def cell(entry, method, h, out):
        v = entry[method][h][out]
        return "–" if v["n"] < 20 else f"{v['mae']:.3f}／{v['p90']:.3f}"
    names = {"s": "s（m）", "d": "d（m）", "heading": "航向誤差（rad）", "speed": "速度（m/s）"}
    lines = ["# 分組比較表", "", "由 analysis.py 產生。每格為 MAE／P90。樣本數少於 20 者不列。",
             "GP 與定速用同一批起點；11/25 為原離線測試集以同一程式重算。", ""]
    for out, title in names.items():
        lines += [f"## {title}", "", "| 車距（前－後） | 預測時間 | 樣本數 | GP | 定速定橫向 | 11/25 樣本數 | 11/25 GP | 11/25 定速 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for name, _, _ in GROUPS:
            a, b = summary["current"][name], summary["old"][name]
            for h in ("0.1s", "0.3s", "0.5s", "1s"):
                lines.append(f"| {name} | {float(h[:-1]):.1f} s | {a['n']} | {cell(a, 'gp', h, out)} | {cell(a, 'constant', h, out)} "
                             f"| {b['n']} | {cell(b, 'gp', h, out)} | {cell(b, 'constant', h, out)} |")
        lines.append("")
    (HERE / "tables.md").write_text("\n".join(lines), encoding="utf-8")


def write_csv(c, o, keep, keep_old):
    with (HERE / "errors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["set", "gap_group", "horizon_s", "output", "unit", "method", "n", "mae", "p90", "bias"])
        for label, d, sel in (("current_20261229", c, keep), ("offline_20261125", o, keep_old)):
            for name, low, high in GROUPS:
                pick = sel & in_group(d["m"]["gap"], low, high)
                for k in range(1, NODES + 1):
                    for i, out in enumerate(OUTPUTS):
                        for method, e in d["errors"].items():
                            v = stats(e[pick, k, i])
                            writer.writerow([label, name, k / 10, out, UNITS[out], method, v["n"], v["mae"], v["p90"],
                                             v["bias"]])


if __name__ == "__main__":
    main_analysis()
