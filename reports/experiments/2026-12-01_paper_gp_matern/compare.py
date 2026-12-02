"""比較論文格式一步 GP 的 RBF（v1）與 Matérn ν=1.5：單步與多步離線結果並列，輸出 compare.md。

執行：python reports/experiments/2026-12-01_paper_gp_matern/compare.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
ONE_STEP = {"RBF": EXPERIMENTS / "2026-11-25_paper_format_gp/summary.json", "Matérn": HERE / "summary.json"}
MULTI_STEP = {"RBF": EXPERIMENTS / "2026-11-25_paper_multistep_offline/summary.json",
              "Matérn": HERE / "multistep/summary.json"}
TARGETS = {"front_delta_s": "Δs (m)", "front_delta_d": "Δd (m)",
           "front_delta_heading_error": "Δe_ψ (rad)", "front_delta_speed": "Δv (m/s)"}
GROUPS = (("close_test", "all"), ("close_test", "paper_gap[0,2]"), ("old_heldout", "all"), ("speed06_test", "all"))


def load(paths: dict) -> dict:
    return {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items() if path.is_file()}


def one_step_table(data: dict) -> list[str]:
    lines = []
    for target, label in TARGETS.items():
        lines += [f"\n### {label}\n", "| 測試集／分組 | n | kernel | MAE | RMSE | ±2σ 涵蓋 | 平均 4σ 寬 |",
                  "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
        for key, group in GROUPS:
            for name, summary in data.items():
                gp = summary["test_sets"][key]["groups"][group][target]["gp"]
                lines.append(f"| {key}／{group} | {gp['n']} | {name} | {gp['mae']:.5f} | {gp['rmse']:.5f} | "
                             f"{gp['coverage_2std']:.1%} | {gp['mean_interval_width']:.5f} |")
    return lines


def fit_table(data: dict) -> list[str]:
    lines = ["| kernel | 輸出 | 擬合秒數 | 擬合結果 |", "| --- | --- | ---: | --- |"]
    for name, summary in data.items():
        for target, label in TARGETS.items():
            fit = summary["fits"][target]
            lines.append(f"| {name} | {label} | {fit['fit_seconds']:.0f} | `{fit['fitted_kernel']}` |")
    lines += ["", "| kernel | 4 個 GP 預測 1 列（ms） | 預測 25 列（ms） |", "| --- | ---: | ---: |"]
    for name, summary in data.items():
        timing = summary["predict_timing"]
        lines.append(f"| {name} | {timing['rows_1_ms']:.1f} | {timing['rows_25_ms']:.1f} |")
    return lines


def flatten(value, prefix=""):
    """把多步 summary 的巢狀數字攤平成「路徑 → 數值」，只比較兩邊都有的項目。"""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from flatten(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield prefix, value


def multi_step_table(data: dict) -> list[str]:
    if len(data) < 2:
        return ["尚未量測（缺少其中一份多步結果）。"]
    flat = {name: dict(flatten(summary["sets"])) for name, summary in data.items()}
    names = list(flat)
    # 定速基準與模型無關，不列；只列兩個 GP 推演方式的誤差、涵蓋率與分散，以及可評估時刻與退回比例。
    keys = [key for key in flat[names[0]] if key in flat[names[1]] and ".constant." not in key
            and ("sampled" in key or "mean." in key or key.endswith((".used", "switched_to_constant_share")))]
    lines = [f"| 項目 | {' | '.join(names)} |", "| --- | " + " | ".join("---:" for _ in names) + " |"]
    for key in keys:
        values = [flat[name][key] for name in names]
        lines.append(f"| {key} | " + " | ".join(f"{value:.4g}" for value in values) + " |")
    return lines


def main() -> None:
    one = load(ONE_STEP)
    lines = ["# RBF 對 Matérn ν=1.5：論文格式一步 GP", "", "## 單步（0.1 s）留出測試"]
    lines += one_step_table(one)
    lines += ["", "## 擬合與預測時間", ""] + fit_table(one)
    lines += ["", "## 多步（1.0 s）離線推演，自車未來取實際紀錄", ""] + multi_step_table(load(MULTI_STEP))
    (HERE / "compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
