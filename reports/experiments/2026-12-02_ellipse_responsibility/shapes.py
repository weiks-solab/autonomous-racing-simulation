"""避撞範圍形狀比較：圓 r=0.5、橢圓 0.6／0.45、多圓（每車 n 個圓），對照兩個 0.6×0.4 m 碰撞框真正相碰的區域。

    python shapes.py    輸出 shapes.json（保守程度、漏判面積、計時）與 shapes.png

- 幾何：兩車車頭平行，以對方碰撞框中心為原點、車頭為 +x，自車中心在 (Δt, Δn)。
  真正相碰：|Δt| < 0.6 且 |Δn| < 0.4（兩框的 Minkowski 和，1.2×0.8 m）。
- 多圓：每車沿車長等分 n 段，每段中心放一個圓，半徑 √((L/2n)² + (W/2)²) 剛好蓋住該段；
  任兩圓中心距離 < 2r 即判定違反（n² 對）。
- 計時：51 個檢查點（1.0 s、dt 0.02，一個候選的量），計入由後軸狀態算中心的步驟。
"""

import json
import math
from pathlib import Path
import sys
import timeit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import numpy as np  # noqa: E402

from core.vehicle_geometry import CollisionConfig, VehicleGeometry  # noqa: E402
from core.vehicle_state import VehicleState  # noqa: E402
from strategy.responsibility import PairPrediction, ResponsibilityConfig, responsibility_constraint  # noqa: E402

LENGTH, WIDTH = 0.6, 0.4
GEOMETRY = VehicleGeometry(0.55, 0.30, 0.12, collision=CollisionConfig(LENGTH, WIDTH))
CIRCLE = ResponsibilityConfig(collision_radius=0.5, overlap_rule=True)
ELLIPSE = ResponsibilityConfig(collision_radius=0.5, overlap_rule=True, shape="ellipse",
                               ellipse_longitudinal=0.6, ellipse_lateral=0.45)
POINTS = 51


def multi_circle_layout(count: int) -> tuple[np.ndarray, float]:
    """沿車長的圓心位置（相對碰撞框中心）與半徑。"""
    segment = LENGTH / count
    centers = -LENGTH / 2.0 + segment * (np.arange(count) + 0.5)
    return centers, math.hypot(segment / 2.0, WIDTH / 2.0)


def forbidden(shape: str, dt: np.ndarray, dn: np.ndarray, count: int = 4) -> np.ndarray:
    """車頭平行時，自車中心在 (dt, dn) 是否被判定違反。"""
    if shape == "true":
        return (np.abs(dt) < LENGTH) & (np.abs(dn) < WIDTH)
    if shape == "circle":
        return dt**2 + dn**2 < CIRCLE.collision_radius**2
    if shape == "ellipse":
        return (dt / ELLIPSE.ellipse_longitudinal)**2 + (dn / ELLIPSE.ellipse_lateral)**2 < 1.0
    centers, radius = multi_circle_layout(count)
    hit = np.zeros(np.broadcast(dt, dn).shape, dtype=bool)
    for own in centers:
        for other in centers:
            hit |= (dt + own - other)**2 + dn**2 < (2.0 * radius)**2
    return hit


def required_gap(shape: str, direction: str, count: int = 4) -> float:
    """同一條線（沿 x）或並排（沿 y）時，不違反所需的最小中心距離。"""
    distances = np.linspace(0.0, 2.0, 200001)
    zeros = np.zeros_like(distances)
    blocked = forbidden(shape, distances, zeros, count) if direction == "in_line" else \
        forbidden(shape, zeros, distances, count)
    return float(distances[np.flatnonzero(blocked)[-1]]) if blocked.any() else 0.0


def area_comparison(shape: str, count: int = 4) -> dict:
    """相對真正相碰區域：漏判面積（相碰但允許）與多擋面積（不相碰卻剔除），m²。"""
    step = 0.002
    axis = np.arange(-1.2, 1.2 + step / 2, step)
    dt, dn = np.meshgrid(axis, axis)
    truth, judged = forbidden("true", dt, dn), forbidden(shape, dt, dn, count)
    cell = step * step
    missed = truth & ~judged
    # 漏判時兩框最大重疊深度：min(0.6−|Δt|, 0.4−|Δn|) 的最大值。
    depth = np.where(missed, np.minimum(LENGTH - np.abs(dt), WIDTH - np.abs(dn)), 0.0)
    return {"missed_area_m2": round(float(missed.sum() * cell), 4),
            "extra_area_m2": round(float((judged & ~truth).sum() * cell), 4),
            "max_missed_depth_m": round(float(depth.max()), 3)}


def states(rng: np.random.Generator) -> tuple[VehicleState, ...]:
    xs, ys, yaws = rng.uniform(-1, 1, POINTS), rng.uniform(-1, 1, POINTS), rng.uniform(-0.3, 0.3, POINTS)
    return tuple(VehicleState(float(x), float(y), float(yaw), 3.0) for x, y, yaw in zip(xs, ys, yaws))


def multi_circle_constraint(own: tuple[VehicleState, ...], other: tuple[VehicleState, ...], count: int) -> np.ndarray:
    """多圓版本：每車 count 個圓沿各自車頭方向排列，回傳每個時間點最小的 ‖Δc‖² − (2r)²。"""
    centers, radius = multi_circle_layout(count)
    shift = centers + GEOMETRY.rear_axle_to_center  # 後軸到各圓心的距離
    def circles(values):
        array = np.array([(s.x, s.y, s.yaw) for s in values], dtype=float)
        cos, sin = np.cos(array[:, 2:3]), np.sin(array[:, 2:3])
        return np.stack((array[:, 0:1] + shift * cos, array[:, 1:2] + shift * sin), axis=-1)  # (N, n, 2)
    gaps = circles(own)[:, :, None, :] - circles(other)[:, None, :, :]  # (N, n, n, 2)
    return np.min(np.sum(gaps**2, axis=-1), axis=(1, 2)) - (2.0 * radius)**2


def timing() -> dict:
    rng = np.random.default_rng(0)
    own, other_states = states(rng), states(rng)
    other = PairPrediction("other", GEOMETRY, other_states, np.full(POINTS, 1.0))
    cases = {
        "circle_r0.5": lambda: responsibility_constraint(own, GEOMETRY, other, CIRCLE, use_bound=False),
        "ellipse_0.6_0.45": lambda: responsibility_constraint(own, GEOMETRY, other, ELLIPSE, use_bound=False),
        "two_circles": lambda: multi_circle_constraint(own, other_states, 2),
        "four_circles": lambda: multi_circle_constraint(own, other_states, 4),
    }
    result = {}
    for name, call in cases.items():
        number = 2000
        best = min(timeit.repeat(call, number=number, repeat=7)) / number
        result[name] = round(best * 1e6, 1)
    return result


def plot() -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    surface, ink, muted, grid = "#fcfcfb", "#1f1f1d", "#6b6a63", "#e4e3de"
    figure = Figure(figsize=(8.5, 5.0), layout="constrained", facecolor=surface)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    step = 0.002
    axis_values = np.arange(-1.1, 1.1 + step / 2, step)
    dt, dn = np.meshgrid(axis_values, axis_values)
    axis.contourf(dt, dn, forbidden("true", dt, dn).astype(float), levels=[0.5, 1.5], colors=["#d9d7cf"])
    styles = (("circle", "Circle r = 0.5 m (now)", "#2a78d6", "-"),
              ("ellipse", "Ellipse 0.6 / 0.45 m", "#1baf7a", "-"),
              ("four", "Four circles per car", "#eb6834", "--"))
    for shape, label, color, line in styles:
        axis.contour(dt, dn, forbidden(shape, dt, dn).astype(float), levels=[0.5], colors=[color],
                     linestyles=[line], linewidths=1.6)
        axis.plot([], [], color=color, linestyle=line, label=label)
    axis.fill([], [], color="#d9d7cf", label="True overlap of two 0.6×0.4 boxes")
    axis.set_aspect("equal")
    axis.set_xlabel("Δt along other car heading (m)", color=muted)
    axis.set_ylabel("Δn lateral (m)", color=muted)
    axis.set_title("Rejected centre offsets (headings parallel)", color=ink, fontsize=10, loc="left")
    axis.set_facecolor(surface)
    axis.grid(True, color=grid, linewidth=0.8)
    axis.tick_params(colors=muted, labelsize=8)
    for spine in axis.spines.values():
        spine.set_visible(False)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=8, labelcolor=ink, loc="outside right upper")
    figure.savefig(HERE / "shapes.png", dpi=150, facecolor=surface)


def main() -> None:
    report = {"box_m": [LENGTH, WIDTH], "shapes": {}}
    for name, shape, count in (("circle_r0.5", "circle", 0), ("ellipse_0.6_0.45", "ellipse", 0),
                               ("two_circles", "multi", 2), ("four_circles", "multi", 4)):
        entry = {"in_line_m": round(required_gap(shape, "in_line", count), 3),
                 "beside_m": round(required_gap(shape, "beside", count), 3), **area_comparison(shape, count)}
        if shape == "multi":
            entry["circle_radius_m"] = round(multi_circle_layout(count)[1], 4)
            entry["pairs_per_point"] = count * count
        report["shapes"][name] = entry
    report["truth"] = {"in_line_m": LENGTH, "beside_m": WIDTH}
    report["timing_us_per_candidate_check"] = timing()
    (HERE / "shapes.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    plot()


if __name__ == "__main__":
    main()
