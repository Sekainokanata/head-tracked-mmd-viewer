"""奥行き感を強めるための部屋（箱）のグリッドとデモ用の立方体。"""

from __future__ import annotations

import math

import numpy as np

from htviewer.render.projection import ScreenRect

WALL_COLORS = {
    "floor": (0.20, 0.21, 0.24),
    "ceiling": (0.15, 0.15, 0.17),
    "left": (0.17, 0.17, 0.20),
    "right": (0.17, 0.17, 0.20),
    "back": (0.18, 0.18, 0.21),
}
LINE_COLOR = (0.32, 0.50, 0.68)
INSET = 0.5  # グリッド線を壁から少し内側に浮かせて、壁との Z ファイティングを避ける


def _quad(a, b, c, d, n, color) -> list[list[float]]:
    return [[*p, *n, *color] for p in (a, b, c, a, c, d)]


def _steps(lo: float, hi: float, center: float, step: float) -> list[float]:
    """center を通り step 間隔で並ぶ、lo〜hi の範囲の値。"""
    k0 = math.ceil((lo - center) / step)
    k1 = math.floor((hi - center) / step)
    return [center + k * step for k in range(k0, k1 + 1)]


def build_room(rect: ScreenRect, depth: float, grid: float) -> tuple[np.ndarray, np.ndarray]:
    """(壁の三角形, グリッドの線分) を [pos3, normal3, color3] の float32 配列で返す。"""
    l, r, b, t, z = rect.x_l, rect.x_r, rect.y_b, rect.y_t, -depth
    tris: list[list[float]] = []
    tris += _quad((l, b, 0), (r, b, 0), (r, b, z), (l, b, z), (0, 1, 0), WALL_COLORS["floor"])
    tris += _quad((l, t, z), (r, t, z), (r, t, 0), (l, t, 0), (0, -1, 0), WALL_COLORS["ceiling"])
    tris += _quad((l, b, z), (l, t, z), (l, t, 0), (l, b, 0), (1, 0, 0), WALL_COLORS["left"])
    tris += _quad((r, b, 0), (r, t, 0), (r, t, z), (r, b, z), (-1, 0, 0), WALL_COLORS["right"])
    tris += _quad((l, b, z), (r, b, z), (r, t, z), (l, t, z), (0, 0, 1), WALL_COLORS["back"])

    cx, cy = rect.center
    li, ri, bi, ti, zi = l + INSET, r - INSET, b + INSET, t - INSET, z + INSET
    lines: list[tuple] = []
    zs = [-k * grid for k in range(int(depth // grid) + 1)]
    if zs[-1] > z + 1e-6:
        zs.append(z)
    for zz in zs:  # 奥行き方向の輪（壁4面を一周）
        zz = min(zz, -INSET) if zz == 0 else zz
        lines += [((li, bi, zz), (ri, bi, zz)), ((ri, bi, zz), (ri, ti, zz)),
                  ((ri, ti, zz), (li, ti, zz)), ((li, ti, zz), (li, bi, zz))]
    for x in _steps(l, r, cx, grid):  # 床・天井・奥壁の縦線
        lines += [((x, bi, 0), (x, bi, zi)), ((x, ti, 0), (x, ti, zi)), ((x, bi, zi), (x, ti, zi))]
    for y in _steps(b, t, cy, grid):  # 左右の壁・奥壁の横線
        lines += [((li, y, 0), (li, y, zi)), ((ri, y, 0), (ri, y, zi)), ((li, y, zi), (ri, y, zi))]
    line_data = [[*p, 0, 0, 0, *LINE_COLOR] for seg in lines for p in seg]
    return np.array(tris, np.float32), np.array(line_data, np.float32)


def build_cube() -> np.ndarray:
    """原点中心・一辺 1 の立方体（白）。[pos3, normal3, color3]。"""
    faces = [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
        ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (0, 0, -1), (1, 0, 0)),
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
    ]
    out: list[list[float]] = []
    for n, u, v in faces:
        n, u, v = (np.array(a, float) for a in (n, u, v))
        c = n * 0.5
        a, b_, cc, d = c - u / 2 - v / 2, c + u / 2 - v / 2, c + u / 2 + v / 2, c - u / 2 + v / 2
        out += _quad(a, b_, cc, d, n, (1, 1, 1))
    return np.array(out, np.float32)


def demo_cubes(rect: ScreenRect, t: float) -> list[tuple[np.ndarray, float, tuple[float, float, float]]]:
    """(中心位置, 一辺, 色) のリスト。奥行きの違う位置に浮かべ、ゆっくり回す。"""
    cx, cy = rect.center
    w, h = rect.width, rect.height
    s = 0.16 * min(w, h)
    layout = [
        ((-0.28, -0.05, -220.0), 1.0, (0.85, 0.35, 0.35)),
        ((0.25, 0.12, -120.0), 0.8, (0.35, 0.75, 0.45)),
        ((0.0, -0.22, -40.0), 0.7, (0.35, 0.55, 0.90)),
        ((-0.05, 0.25, 30.0), 0.45, (0.95, 0.80, 0.30)),  # 少しだけ画面から飛び出す
    ]
    out = []
    for i, ((fx, fy, z), k, color) in enumerate(layout):
        bob = math.sin(t * 0.8 + i) * 0.02 * h
        out.append((np.array([cx + fx * w, cy + fy * h + bob, z]), s * k, color))
    return out
