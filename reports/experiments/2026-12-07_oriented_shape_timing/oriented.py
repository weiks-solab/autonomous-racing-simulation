"""避撞判定考慮兩車各自方向時的計算量與準確度（不改策略程式）。

    python oriented.py    輸出 oriented.json

比較的判定（兩車碰撞框皆 0.6×0.4 m，以碰撞框中心為準）：
- ellipse_now：目前 main 的作法。自車中心不可落在「以對方中心為圓心、沿對方 yaw、半軸 0.6／0.45 m」的合計橢圓內。
- two_ellipses_exact：兩車各自一個橢圓（半軸 0.3／0.225 m，沿各自 yaw），以代數條件精確判斷是否重疊。
  兩橢圓的二次式矩陣 A、B（內部 XᵀAX ≤ 0），det(λA + B)=0 有兩個相異正根 ⇔ 兩者分離
  （Wang, Wang & Kim 2001 的條件，二維情形）。根即 −A⁻¹B 的特徵值，以 NumPy 批次計算；
  正負號另以明顯分離／重疊的案例與 2048 點密集取樣核對。
- two_ellipses_sampledK：同樣兩個橢圓，各取 K 個邊界點，檢查是否落入對方橢圓（雙向）。
- sat_vectorized：兩個帶方向的碰撞矩形，SAT 向量化，與模擬的碰撞判定相同。
- sat_loop：同上，但逐時間點呼叫 core.vehicle_geometry.rectangles_overlap（Python 迴圈）。

計時：一個候選 × 一台對手，51 個檢查點（攻方 1.0 s、dt 0.02）與 11 個（守方 1.0 s、0.1 s 取樣），
含由後軸狀態換算中心與 yaw 的步驟；取 7 次重複中的最小值。
準確度：對方中心在原點、yaw=0；自車中心均勻取樣於 [−1.3,1.3]×[−0.9,0.9] m，車頭差 ±φ 均勻；
以 SAT（實際碰撞框）為準，統計「漏判」（相碰卻允許）與「多擋」（不相碰卻剔除）的面積（m²）。
"""

import json
import math
from pathlib import Path
import sys
import timeit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import numpy as np  # noqa: E402

from core.vehicle_geometry import CollisionConfig, VehicleGeometry, rectangles_overlap  # noqa: E402
from core.vehicle_state import VehicleState  # noqa: E402
from strategy.responsibility import (  # noqa: E402
    PairPrediction, ResponsibilityConfig, body_centers, responsibility_constraint,
)

LENGTH, WIDTH = 0.6, 0.4
GEOMETRY = VehicleGeometry(0.55, 0.30, 0.12, collision=CollisionConfig(LENGTH, WIDTH))
ELLIPSE = ResponsibilityConfig(collision_radius=0.5, overlap_rule=True, shape="ellipse",
                               ellipse_longitudinal=0.6, ellipse_lateral=0.45)
HALF_A, HALF_B = 0.3, 0.225  # 每車自己的橢圓；兩車同向時合計即 0.6／0.45，與 ellipse_now 相同
ROOT_TOLERANCE = 1e-9


# ---------- 幾何 ----------

def pose_arrays(states, geometry=GEOMETRY) -> tuple[np.ndarray, np.ndarray]:
    """後軸狀態 → 碰撞框中心 (N,2) 與 yaw (N,)。"""
    return body_centers(states, geometry), np.array([state.yaw for state in states], dtype=float)


def ellipse_now_hit(own_c, other_c, other_yaw) -> np.ndarray:
    gaps = own_c - other_c
    cos, sin = np.cos(other_yaw), np.sin(other_yaw)
    along = gaps[:, 0] * cos + gaps[:, 1] * sin
    across = -gaps[:, 0] * sin + gaps[:, 1] * cos
    return (along / 0.6)**2 + (across / 0.45)**2 < 1.0


def _shape_matrix(yaw, a=HALF_A, b=HALF_B) -> np.ndarray:
    """M = R diag(1/a², 1/b²) Rᵀ，形狀 (N,2,2)。"""
    cos, sin = np.cos(yaw), np.sin(yaw)
    inv_a, inv_b = 1.0 / a**2, 1.0 / b**2
    matrix = np.empty(yaw.shape + (2, 2))
    matrix[..., 0, 0] = cos**2 * inv_a + sin**2 * inv_b
    matrix[..., 1, 1] = sin**2 * inv_a + cos**2 * inv_b
    matrix[..., 0, 1] = matrix[..., 1, 0] = cos * sin * (inv_a - inv_b)
    return matrix


def _conic(center, yaw) -> np.ndarray:
    """齊次座標二次式 (N,3,3)：XᵀAX = (x−c)ᵀM(x−c) − 1，內部 ≤ 0。"""
    shape = _shape_matrix(yaw)
    shifted = np.einsum("nij,nj->ni", shape, center)
    conic = np.empty(yaw.shape + (3, 3))
    conic[..., :2, :2] = shape
    conic[..., :2, 2] = conic[..., 2, :2] = -shifted
    conic[..., 2, 2] = np.einsum("ni,ni->n", center, shifted) - 1.0
    return conic


def two_ellipses_exact_hit(own_c, own_yaw, other_c, other_yaw) -> np.ndarray:
    """det(λA + B)=0 有兩個相異正根表示分離；其餘（含接觸的重根）視為重疊。

    det(λA + B)=0 的根是 −A⁻¹B 的特徵值。
    """
    roots = -np.linalg.eigvals(np.linalg.solve(_conic(own_c, own_yaw), _conic(other_c, other_yaw)))
    real = np.abs(roots.imag) <= ROOT_TOLERANCE * (1.0 + np.abs(roots.real))
    positive = np.where(real & (roots.real > 0.0), roots.real, np.nan)
    positive = np.sort(positive, axis=1)  # NaN 排在最後
    count = np.sum(~np.isnan(positive), axis=1)
    distinct = np.abs(positive[:, 1] - positive[:, 0]) > 1e-9 * (1.0 + np.abs(positive[:, 1]))
    return ~((count >= 2) & distinct)


def _boundary(center, yaw, count) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    local = np.stack((HALF_A * np.cos(theta), HALF_B * np.sin(theta)), axis=-1)  # (K,2)
    cos, sin = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    x = center[:, None, 0] + local[None, :, 0] * cos - local[None, :, 1] * sin
    y = center[:, None, 1] + local[None, :, 0] * sin + local[None, :, 1] * cos
    return np.stack((x, y), axis=-1)  # (N,K,2)


def _inside(points, center, yaw) -> np.ndarray:
    gaps = points - center[:, None, :]
    shape = _shape_matrix(yaw)
    return np.einsum("nki,nij,nkj->nk", gaps, shape, gaps) < 1.0


def two_ellipses_sampled_hit(own_c, own_yaw, other_c, other_yaw, count) -> np.ndarray:
    own_in_other = _inside(_boundary(own_c, own_yaw, count), other_c, other_yaw).any(axis=1)
    other_in_own = _inside(_boundary(other_c, other_yaw, count), own_c, own_yaw).any(axis=1)
    return own_in_other | other_in_own


def _corners(center, yaw) -> np.ndarray:
    local = np.array(((1, 1), (1, -1), (-1, -1), (-1, 1)), dtype=float) * (LENGTH / 2.0, WIDTH / 2.0)
    cos, sin = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    x = center[:, None, 0] + local[None, :, 0] * cos - local[None, :, 1] * sin
    y = center[:, None, 1] + local[None, :, 0] * sin + local[None, :, 1] * cos
    return np.stack((x, y), axis=-1)  # (N,4,2)


def sat_vectorized_hit(own_c, own_yaw, other_c, other_yaw) -> np.ndarray:
    """與 rectangles_overlap 相同：四個軸上的投影都重疊（含接觸）才算重疊。"""
    own_corners, other_corners = _corners(own_c, own_yaw), _corners(other_c, other_yaw)
    axes = np.stack((
        np.stack((np.cos(own_yaw), np.sin(own_yaw)), -1), np.stack((-np.sin(own_yaw), np.cos(own_yaw)), -1),
        np.stack((np.cos(other_yaw), np.sin(other_yaw)), -1), np.stack((-np.sin(other_yaw), np.cos(other_yaw)), -1),
    ), axis=1)  # (N,4,2)
    own_projection = np.einsum("nci,nai->nac", own_corners, axes)
    other_projection = np.einsum("nci,nai->nac", other_corners, axes)
    tolerance = 1e-12
    separated = ((own_projection.max(-1) < other_projection.min(-1) - tolerance)
                 | (other_projection.max(-1) < own_projection.min(-1) - tolerance))
    return ~separated.any(axis=1)


# ---------- 計時 ----------

def random_states(rng, points) -> tuple[VehicleState, ...]:
    xs, ys, yaws = rng.uniform(-1, 1, points), rng.uniform(-1, 1, points), rng.uniform(-0.3, 0.3, points)
    return tuple(VehicleState(float(x), float(y), float(yaw), 3.0) for x, y, yaw in zip(xs, ys, yaws))


def timing(points: int) -> dict:
    rng = np.random.default_rng(0)
    own, other = random_states(rng, points), random_states(rng, points)
    pair = PairPrediction("other", GEOMETRY, other, np.full(points, 1.0))

    def poses():
        return (*pose_arrays(own), *pose_arrays(other))

    cases = {
        "ellipse_now": lambda: responsibility_constraint(own, GEOMETRY, pair, ELLIPSE, use_bound=False),
        "two_ellipses_exact": lambda: two_ellipses_exact_hit(*poses()),
        "two_ellipses_sampled16": lambda: two_ellipses_sampled_hit(*poses(), 16),
        "two_ellipses_sampled32": lambda: two_ellipses_sampled_hit(*poses(), 32),
        "sat_vectorized": lambda: sat_vectorized_hit(*poses()),
        "sat_loop": lambda: [rectangles_overlap(a, GEOMETRY, b, GEOMETRY) for a, b in zip(own, other)],
    }
    result = {}
    for name, call in cases.items():
        number = 500
        best = min(timeit.repeat(call, number=number, repeat=7)) / number
        result[name] = round(best * 1e6, 1)
    return result


# ---------- 準確度 ----------

def accuracy(max_heading: float, samples: int = 400_000) -> dict:
    rng = np.random.default_rng(1)
    width_x, width_y = 2.6, 1.8
    own_c = np.column_stack((rng.uniform(-1.3, 1.3, samples), rng.uniform(-0.9, 0.9, samples)))
    own_yaw = rng.uniform(-max_heading, max_heading, samples)
    other_c, other_yaw = np.zeros((samples, 2)), np.zeros(samples)
    truth = sat_vectorized_hit(own_c, own_yaw, other_c, other_yaw)
    cell = width_x * width_y / samples
    judged = {
        "ellipse_now": ellipse_now_hit(own_c, other_c, other_yaw),
        "two_ellipses_exact": two_ellipses_exact_hit(own_c, own_yaw, other_c, other_yaw),
        "two_ellipses_sampled16": two_ellipses_sampled_hit(own_c, own_yaw, other_c, other_yaw, 16),
        "two_ellipses_sampled32": two_ellipses_sampled_hit(own_c, own_yaw, other_c, other_yaw, 32),
    }
    result = {name: {"missed_area_m2": round(float((truth & ~hit).sum() * cell), 4),
                     "extra_area_m2": round(float((hit & ~truth).sum() * cell), 4)}
              for name, hit in judged.items()}
    result["truth_overlap_area_m2"] = round(float(truth.sum() * cell), 4)
    return result


def checks() -> dict:
    """核對：向量化 SAT 對照正式的 rectangles_overlap；精確橢圓對照 2048 點密集取樣。"""
    rng = np.random.default_rng(2)
    own, other = random_states(rng, 5000), random_states(rng, 5000)
    poses = (*pose_arrays(own), *pose_arrays(other))
    reference = np.array([rectangles_overlap(a, GEOMETRY, b, GEOMETRY) for a, b in zip(own, other)])
    count = 20_000
    own_c = np.column_stack((rng.uniform(-0.8, 0.8, count), rng.uniform(-0.6, 0.6, count)))
    own_yaw, zeros = rng.uniform(-math.pi, math.pi, count), np.zeros(count)
    exact = two_ellipses_exact_hit(own_c, own_yaw, np.zeros((count, 2)), zeros)
    dense = two_ellipses_sampled_hit(own_c, own_yaw, np.zeros((count, 2)), zeros, 2048)
    # 平行時：精確判定應與目前的合計橢圓一致（邊界上的點除外）。
    parallel = two_ellipses_exact_hit(own_c, zeros, np.zeros((count, 2)), zeros)
    summed = ellipse_now_hit(own_c, np.zeros((count, 2)), zeros)
    return {
        "sat_vectorized_vs_rectangles_overlap_mismatch": int((sat_vectorized_hit(*poses) != reference).sum()),
        "sat_cases": len(reference),
        "exact_vs_dense2048_mismatch": int((exact != dense).sum()),
        "exact_vs_summed_ellipse_parallel_mismatch": int((parallel != summed).sum()),
        "ellipse_cases": count,
    }


def main() -> None:
    report = {
        "box_m": [LENGTH, WIDTH],
        "own_ellipse_half_axes_m": [HALF_A, HALF_B],
        "timing_us_per_candidate_51_points": timing(51),
        "timing_us_per_candidate_11_points": timing(11),
        "accuracy_by_max_heading_rad": {str(phi): accuracy(phi) for phi in (0.0, 0.15, 0.3)},
        "checks": checks(),
    }
    (HERE / "oriented.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
