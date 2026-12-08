"""論文格式一步 GP（coverage 版）：用 coverage 賽道正向＋鏡像、main 目前設定收集的資料訓練，並在 kmdkl 上測試。

輸入、答案、kernel、取樣與訓練樣本選取規則都同論文格式 v1
（reports/experiments/2026-11-25_paper_format_gp/train_eval.py），只換資料來源：
- 攻方資料（relative_overtake 對 defend）：每個「速度區間 × 偏離權重」格的最後一場測試，其餘訓練；
  訓練場 gap −2～3 m 的樣本最多 3000 筆。
- 試探資料（probe_follow 對 defend）：split_groups(seed=42) 的 train 補到共 5000 筆，validation＋test 保留。
- 正向與鏡像各自切分後合併；kmdkl 兩份資料只用來測試。
4 個答案的 GP 以 4 個行程平行擬合。完整 pkl 與逐筆預測存 models/gp/（.gitignore）。

執行：python reports/experiments/2026-12-07_coverage_gp/train_eval.py
模型已存在時核對訓練選取並沿用，只重做評估。
"""

from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import pickle
import platform
import subprocess
import sys
import time
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache/matplotlib"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import sklearn  # noqa: E402

from interaction_gp import split_groups  # noqa: E402
from strategy.interaction_features import (  # noqa: E402
    CURVATURE_LOOKAHEAD, PAPER_FEATURE_UNITS, PAPER_FEATURES, PAPER_TARGET_UNITS, PAPER_TARGETS,
)
from strategy.paper_gp import PaperGpModel  # noqa: E402
from train_gp import TrainingConfig, create_model  # noqa: E402
from training_data.curvature_coverage import classify  # noqa: E402
from training_data.interaction import HISTORY_SEGMENT_SECONDS  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "paper_v1_train_eval", PROJECT_ROOT / "reports/experiments/2026-11-25_paper_format_gp/train_eval.py")
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)

DATA = PROJECT_ROOT / "data/training"
TRAIN_SOURCES = {   # 名稱: (資料夾, 種類, 是否鏡像)
    "attack_fwd": ("coverage_attack_fwd_20261207", "attack", False),
    "attack_mir": ("coverage_attack_mir_20261207", "attack", True),
    "probe_fwd": ("coverage_probe_fwd_20261207", "probe", False),
    "probe_mir": ("coverage_probe_mir_20261207", "probe", True),
}
TEST_SOURCES = {
    "kmdkl_attack": ("kmdkl_attack_test_20261207", "attack", False),
    "kmdkl_probe": ("kmdkl_probe_test_20261207", "probe", False),
}
MODEL_DIR = PROJECT_ROOT / "models/gp/paper_format_coverage_20261207"
V1_MODEL = PROJECT_ROOT / "models/compact/paper_gp_v1.npz"
CAP_TOTAL, CAP_CLOSE, SEED = v1.CAP_TOTAL, v1.CAP_CLOSE, v1.SEED
GAP_RANGE, PAPER_GAP = v1.GAP_RANGE, v1.PAPER_GAP
COLUMN = v1.COLUMN
CURVATURE = slice(COLUMN["front_curvature_0"], COLUMN["front_curvature_2"] + 1)
TRAINING_CONFIG = v1.TRAINING_CONFIG
KERNEL_SETUP = v1.KERNEL_SETUP
SIDES = ("straight", "left", "right", "reversal")


def load(sources: dict) -> dict:
    data = {}
    for name, (folder, kind, mirror) in sources.items():
        item = v1.load_source(DATA / folder)
        run = json.loads((DATA / folder / "metadata.json").read_text(encoding="utf-8"))["run"]
        if run["track"]["mirror"] != mirror:
            raise ValueError(f"{name}: expected mirror={mirror}, metadata says {run['track']['mirror']}")
        item.update({"folder": folder, "kind": kind, "run_track": run["track"],
                     "attacker": run.get("attacker"), "probe_randomization": run.get("probe_randomization"),
                     "configs": run["configs"], "base_commit": run["base_commit"]})
        data[name] = item
        print(f"{name}: {len(item['ids'])} samples from {item['episodes']} episodes; skipped={item['skipped']}",
              flush=True)
    return data


def check_sources(data: dict) -> None:
    """所有來源須為同一組防守、車輛與控制設定與同一路寬；賽道本身可以不同（正向、鏡像、kmdkl）。"""
    first = next(iter(data.values()))
    for name, item in data.items():
        for key in ("defense_config", "model_config", "geometry", "controller_config", "offset_path_config"):
            if item["configs"][key] != first["configs"][key]:
                raise ValueError(f"{name} uses a different {key}")
        if item["track"].width != first["track"].width:
            raise ValueError(f"{name} uses a different track width")


def splits(data: dict) -> dict:
    result = {}
    for name, item in data.items():
        if item["kind"] == "attack":
            train, test = v1.close_split(item["scenarios"])
            result[name] = {"train": sorted(train), "heldout": sorted(test)}
        else:
            groups = {key: sorted(set(item["ids"][index])) for key, index in split_groups(item["ids"], SEED).items()}
            result[name] = {"train": groups["train"], "heldout": sorted(groups["validation"] + groups["test"])}
    return result


def select_training(data: dict, split: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """同 v1 的抽樣順序：先取攻方資料訓練場 gap −2～3 m 的樣本（上限 3000），再由試探資料訓練場補到 5000。"""
    rng = np.random.default_rng(SEED)
    attack = [name for name in data if data[name]["kind"] == "attack"]
    probe = [name for name in data if data[name]["kind"] == "probe"]
    close_X, close_Y, close_from = [], [], []
    for name in attack:
        item = data[name]
        gap = item["X"][:, COLUMN["gap"]]
        mask = np.isin(item["ids"], split[name]["train"]) & (gap >= GAP_RANGE[0]) & (gap <= GAP_RANGE[1])
        close_X.append(item["X"][mask])
        close_Y.append(item["Y"][mask])
        close_from += [name] * int(mask.sum())
    close_X, close_Y, close_from = np.vstack(close_X), np.vstack(close_Y), np.array(close_from)
    near = np.arange(len(close_Y))
    if len(near) > CAP_CLOSE:
        near = np.sort(rng.choice(near, CAP_CLOSE, replace=False))
    pool_X = np.vstack([data[name]["X"][np.isin(data[name]["ids"], split[name]["train"])] for name in probe])
    pool_Y = np.vstack([data[name]["Y"][np.isin(data[name]["ids"], split[name]["train"])] for name in probe])
    pool_from = np.concatenate([[name] * int(np.isin(data[name]["ids"], split[name]["train"]).sum())
                                for name in probe])
    fill = min(len(pool_Y), CAP_TOTAL - len(near))
    pool = np.sort(rng.choice(len(pool_Y), fill, replace=False))
    X = np.vstack((close_X[near], pool_X[pool]))
    Y = np.vstack((close_Y[near], pool_Y[pool]))
    origin = np.concatenate((close_from[near], pool_from[pool]))
    selection = {"close_samples": int(len(near)), "close_available": int(len(close_Y)),
                 "pool_samples": int(fill), "pool_available": int(len(pool_Y)), "fit_count": int(len(Y)),
                 "per_source": {name: int(np.sum(origin == name)) for name in data}}
    return X, Y, selection


def _fit_one(arguments):
    target, X, y, config = arguments
    model = create_model(X.shape[1], config)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    return target, model, {"fit_seconds": time.perf_counter() - started,
                           "fitted_kernel": str(model.named_steps["gp"].kernel_),
                           "warnings": [str(w.message) for w in caught]}


def fit_models(X: np.ndarray, Y: np.ndarray, selection: dict, training: dict) -> dict:
    jobs = [(target, X, Y[:, column], TRAINING_CONFIG) for column, target in enumerate(PAPER_TARGETS)]
    print(f"fit 4 targets in parallel: {len(Y)} samples x {X.shape[1]} features", flush=True)
    pipelines, fits = {}, {}
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        for target, model, fit in pool.map(_fit_one, jobs):
            pipelines[target], fits[target] = model, fit
            print(f"  {target}: {fit['fit_seconds']:.1f} s; warnings={len(fit['warnings'])}", flush=True)
    bundle = {"pipelines": pipelines, "feature_names": PAPER_FEATURES, "feature_units": PAPER_FEATURE_UNITS,
              "target_names": PAPER_TARGETS, "target_units": PAPER_TARGET_UNITS,
              "label_horizon_seconds": v1.SAMPLING.label_horizon_seconds,
              "history_segment_seconds": HISTORY_SEGMENT_SECONDS, "history_seconds": 2 * HISTORY_SEGMENT_SECONDS,
              "curvature_lookahead_m": CURVATURE_LOOKAHEAD, "curvature_spacing_m": 0.5,
              "model_kind": "paper_format_one_step",
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "sklearn": sklearn.__version__},
              "training": training, **selection, "fits": fits}
    MODEL_DIR.mkdir(parents=True, exist_ok=False)
    with (MODEL_DIR / "model.pkl").open("wb") as stream:
        pickle.dump(bundle, stream)
    return bundle


def load_or_fit(X: np.ndarray, Y: np.ndarray, selection: dict, training: dict) -> dict:
    path = MODEL_DIR / "model.pkl"
    if not path.is_file():
        return fit_models(X, Y, selection, training)
    with path.open("rb") as stream:
        bundle = pickle.load(stream)   # 只載入本腳本產生的模型
    if bundle["fit_count"] != selection["fit_count"] or bundle["training"] != training:
        raise ValueError("saved model does not match the current training selection")
    for column, target in enumerate(PAPER_TARGETS):
        gp = bundle["pipelines"][target].named_steps["gp"]
        if not np.allclose(gp.y_train_ * gp._y_train_std + gp._y_train_mean, Y[:, column]):
            raise ValueError(f"saved {target} model was fitted on different samples")
    print("reusing saved model", flush=True)
    return bundle


def side_labels(X: np.ndarray) -> np.ndarray:
    return np.array([label if label in ("straight", "reversal") else label.split("_")[1]
                     for label in classify(X[:, CURVATURE])])


def evaluate(models: dict[str, PaperGpModel], data: dict, sets: dict) -> tuple[dict, list[dict], list[dict]]:
    summary, per_episode, rows = {}, [], []
    for key, members in sets.items():
        parts = [(name, np.isin(data[name]["ids"], episodes)) for name, episodes in members]
        X = np.vstack([data[name]["X"][mask] for name, mask in parts])
        Y = np.vstack([data[name]["Y"][mask] for name, mask in parts])
        ids = np.concatenate([data[name]["ids"][mask] for name, mask in parts])
        source = np.concatenate([[name] * int(mask.sum()) for name, mask in parts])
        steps = np.concatenate([data[name]["steps"][mask] for name, mask in parts])
        predictions = {label: model.predict(X) for label, model in models.items()}
        in_range = {label: np.array([reason is None for reason in model.check_rows(X)])
                    for label, model in models.items()}
        baseline = v1.constant_velocity(X)
        gap = X[:, COLUMN["gap"]]
        sides = side_labels(X)
        groups = {"all": np.ones(len(Y), bool),
                  f"paper_gap[{PAPER_GAP[0]:g},{PAPER_GAP[1]:g}]": (gap >= PAPER_GAP[0]) & (gap <= PAPER_GAP[1]),
                  "gap<-2": gap < GAP_RANGE[0], "gap[-2,3)": (gap >= GAP_RANGE[0]) & (gap < GAP_RANGE[1]),
                  "gap>=3": gap >= GAP_RANGE[1],
                  **{f"curv_{side}": sides == side for side in SIDES}}
        summary[key] = {"members": {name: list(episodes) for name, episodes in members}, "n": int(len(Y)),
                        "in_range": {label: float(mask.mean()) for label, mask in in_range.items()},
                        "groups": {}}
        for label, selected in groups.items():
            entry = {"n": int(selected.sum()),
                     "in_range": {name: float(in_range[name][selected].mean()) if selected.any() else None
                                  for name in models}}
            for c, target in enumerate(PAPER_TARGETS):
                entry[target] = {"constant_velocity": v1.metrics(Y[selected, c], baseline[selected, c]),
                                 **{name: v1.metrics(Y[selected, c], mean[selected, c], std[selected, c])
                                    for name, (mean, std) in predictions.items()}}
            summary[key]["groups"][label] = entry
        for episode in sorted(set(ids)):
            selected = ids == episode
            row = {"set": key, "source": str(source[selected][0]), "episode": episode, "n": int(selected.sum())}
            for c, target in enumerate(PAPER_TARGETS):
                row[f"{target}_cv_mae"] = round(float(np.mean(np.abs(baseline[selected, c] - Y[selected, c]))), 6)
                for name, (mean, std) in predictions.items():
                    gp = v1.metrics(Y[selected, c], mean[selected, c], std[selected, c])
                    row[f"{target}_{name}_mae"] = round(gp["mae"], 6)
                    row[f"{target}_{name}_cov"] = round(gp["coverage_2std"], 4)
            per_episode.append(row)
        for i in range(len(Y)):
            row = {"set": key, "source": str(source[i]), "episode": ids[i], "step_index": int(steps[i]),
                   "curvature_side": str(sides[i]),
                   **{name: float(X[i, j]) for j, name in enumerate(PAPER_FEATURES)}}
            for c, target in enumerate(PAPER_TARGETS):
                row[f"{target}_actual"] = float(Y[i, c])
                row[f"{target}_cv"] = float(baseline[i, c])
                for name, (mean, std) in predictions.items():
                    row.update({f"{target}_{name}_mean": float(mean[i, c]), f"{target}_{name}_std": float(std[i, c]),
                                f"{name}_in_range": bool(in_range[name][i])})
            rows.append(row)
    return summary, per_episode, rows


def print_tables(summary: dict, models: tuple[str, ...]) -> None:
    for target in PAPER_TARGETS:
        print(f"\n### {target}\n")
        header = " | ".join(f"{name} MAE | {name} ±2σ" for name in models)
        print(f"| 測試集 | 分組 | n | 等速 MAE | {header} | 範圍內 {'/'.join(models)} |")
        print("| --- | --- | ---: | ---: | " + " | ".join("---: | ---:" for _ in models) + " | --- |")
        for key, item in summary.items():
            for label, entry in item["groups"].items():
                if entry["n"] == 0:
                    continue
                cells = " | ".join(f"{entry[target][name]['mae']:.5f} | {entry[target][name]['coverage_2std']:.1%}"
                                   for name in models)
                ranges = "/".join(f"{entry['in_range'][name]:.0%}" for name in models)
                print(f"| {key} | {label} | {entry['n']} | {entry[target]['constant_velocity']['mae']:.5f} | "
                      f"{cells} | {ranges} |")


def plot(summary: dict) -> None:
    """kmdkl（未見過的賽道）各曲率類別的 MAE：等速、v1、coverage。"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    surface, ink, muted, grid = "#fcfcfb", "#1f1f1d", "#6b6a63", "#e4e3dd"
    series = (("constant_velocity", "constant velocity", "#a3a29b"), ("v1", "paper GP v1 (rounded rectangle)", "#e07b25"),
              ("coverage", "paper GP coverage (this run)", "#2a6fdb"))
    labels = {"front_delta_s": "Δs MAE (m)", "front_delta_d": "Δd MAE (m)",
              "front_delta_heading_error": "Δ heading error MAE (rad)", "front_delta_speed": "Δv MAE (m/s)"}
    figure = Figure(figsize=(10.5, 7.2), layout="constrained", facecolor=surface)
    FigureCanvasAgg(figure)
    groups = summary["kmdkl_all"]["groups"]
    present = [side for side in SIDES if groups[f"curv_{side}"]["n"] > 0]
    for axis, target in zip(figure.subplots(2, 2).ravel(), PAPER_TARGETS):
        axis.set_facecolor(surface)
        axis.grid(True, axis="y", color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        width = 0.26
        for offset, (key, name, color) in enumerate(series):
            values = [groups[f"curv_{side}"][target][key]["mae"] for side in present]
            axis.bar(np.arange(len(present)) + (offset - 1) * width, values, width * 0.92, color=color, label=name)
        axis.set_xticks(range(len(present)),
                        [f"{side}\nn={groups[f'curv_{side}']['n']}" for side in present], color=ink, fontsize=8)
        axis.tick_params(colors=muted, labelsize=8)
        axis.set_title(labels[target], color=ink, fontsize=10, loc="left")
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.legend(*figure.axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3,
                  frameon=False, labelcolor=ink, fontsize=9)
    figure.suptitle("kmdkl (unseen track), one-step (0.1 s) front-vehicle prediction by curvature class",
                    color=ink, fontsize=11)
    figure.savefig(HERE / "evaluation.png", dpi=140, facecolor=surface)


def main() -> None:
    data = {**load(TRAIN_SOURCES), **load(TEST_SOURCES)}
    check_sources(data)
    train_data = {name: data[name] for name in TRAIN_SOURCES}
    split = splits(train_data)
    training = {"splits": split, "gap_range": list(GAP_RANGE), "cap_close": CAP_CLOSE, "cap_total": CAP_TOTAL,
                "seed": SEED, "sources": {name: TRAIN_SOURCES[name][0] for name in TRAIN_SOURCES}}
    X, Y, selection = select_training(train_data, split)
    print(f"fit set: {selection['close_samples']}/{selection['close_available']} close-range + "
          f"{selection['pool_samples']}/{selection['pool_available']} probe = {selection['fit_count']}; "
          f"per source {selection['per_source']}", flush=True)
    bundle = load_or_fit(X, Y, selection, training)
    pipelines = tuple(bundle["pipelines"][target] for target in PAPER_TARGETS)
    models = {"coverage": PaperGpModel.from_training_inputs(pipelines, X),
              "v1": PaperGpModel.load(V1_MODEL.relative_to(PROJECT_ROOT))}
    attack_test = [(name, split[name]["heldout"]) for name in ("attack_fwd", "attack_mir")]
    probe_test = [(name, split[name]["heldout"]) for name in ("probe_fwd", "probe_mir")]
    kmdkl = [(name, sorted(set(data[name]["ids"]))) for name in TEST_SOURCES]
    sets = {"coverage_attack_test": attack_test, "coverage_probe_heldout": probe_test,
            "kmdkl_attack": kmdkl[:1], "kmdkl_probe": kmdkl[1:], "kmdkl_all": kmdkl}
    summary, per_episode, rows = evaluate(models, data, sets)
    train_sides = side_labels(X)
    report = {
        "model": str((MODEL_DIR / "model.pkl").relative_to(PROJECT_ROOT)),
        "model_sha256": v1.sha256(MODEL_DIR / "model.pkl"),
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "worktree": "含未提交修改",
        "features": list(PAPER_FEATURES), "targets": list(PAPER_TARGETS),
        "label_horizon_seconds": v1.SAMPLING.label_horizon_seconds, "curvature_lookahead_m": CURVATURE_LOOKAHEAD,
        "kernel_setup": KERNEL_SETUP, "comparison_model": str(V1_MODEL.relative_to(PROJECT_ROOT)),
        "baselines": {"constant_velocity": "ds=front_speed*0.1, dd=front_dd_late*0.1/0.2, dheading=0, dv=0"},
        "sources": {name: {"path": f"data/training/{item['folder']}", "raw_states_sha256": item["raw_sha256"],
                           "kind": item["kind"], "track": item["run_track"], "episodes": item["episodes"],
                           "samples": int(len(item["ids"])), "skipped": item["skipped"],
                           "collected_at_commit": item["base_commit"]}
                    for name, item in data.items()},
        "defense_config": data["attack_fwd"]["configs"]["defense_config"],
        "attacker": data["attack_fwd"]["attacker"],
        "probe_randomization": data["probe_fwd"]["probe_randomization"],
        "training": training, "selection": selection,
        "training_curvature_sides": {side: float(np.mean(train_sides == side)) for side in SIDES},
        "training_input_range": {name: [float(models["coverage"].lower[j]), float(models["coverage"].upper[j])]
                                 for j, name in enumerate(PAPER_FEATURES)},
        "fits": bundle["fits"], "versions": bundle["versions"], "predict_timing": v1.timing(bundle, X),
        "test_sets": summary,
    }
    (HERE / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    v1.write_csv(HERE / "per_episode.csv", per_episode)
    v1.write_csv(MODEL_DIR / "predictions.csv", rows)
    print_tables(summary, tuple(models))
    print("\ntraining curvature sides:", report["training_curvature_sides"])
    print("predict timing:", report["predict_timing"])
    plot(summary)


if __name__ == "__main__":
    main()
