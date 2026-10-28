"""物理スクリーンの計算とオフアクシス投影。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from htviewer import mathutil as mu

MM_PER_INCH = 25.4


@dataclass(frozen=True)
class ScreenRect:
    """ワールド座標（mm）での物理スクリーン。z = 0 の平面上にある。"""

    x_l: float
    x_r: float
    y_b: float
    y_t: float

    @property
    def width(self) -> float:
        return self.x_r - self.x_l

    @property
    def height(self) -> float:
        return self.y_t - self.y_b

    @property
    def center(self) -> tuple[float, float]:
        return (self.x_l + self.x_r) / 2, (self.y_b + self.y_t) / 2


def monitor_size_mm(cfg, monitor_name: str, res_px: tuple[int, int],
                    reported_mm: tuple[int, int] | None) -> tuple[float, float, str]:
    """モニタの物理サイズ (幅, 高さ, 根拠) を決める。

    優先順位: 定規キャリブレーションの保存値 → width_mm/height_mm → diagonal_inch → GLFW の報告値。
    """
    per_monitor = (cfg.get("display.monitors") or {}).get(monitor_name)
    if per_monitor and "width_mm" in per_monitor and "height_mm" in per_monitor:
        return float(per_monitor["width_mm"]), float(per_monitor["height_mm"]), "ruler"
    w, h = cfg.get("display.width_mm"), cfg.get("display.height_mm")
    if w and h:
        return float(w), float(h), "config"
    diag = cfg.get("display.diagonal_inch")
    if diag:
        rw, rh = res_px
        d = math.hypot(rw, rh)
        return diag * MM_PER_INCH * rw / d, diag * MM_PER_INCH * rh / d, "diagonal"
    if reported_mm and reported_mm[0] > 0 and reported_mm[1] > 0:
        return float(reported_mm[0]), float(reported_mm[1]), "reported"
    raise ValueError("ディスプレイの物理サイズが分かりません。config で diagonal_inch を指定してください。")


def window_rect_mm(win_pos_px: tuple[int, int], win_size_px: tuple[int, int],
                   mon_pos_px: tuple[int, int], mon_res_px: tuple[int, int],
                   mon_size_mm: tuple[float, float]) -> ScreenRect:
    """ウインドウの描画領域（スクリーン座標 px）を、モニタ中心原点のワールド座標（mm）に変換する。"""
    sx = mon_size_mm[0] / mon_res_px[0]
    sy = mon_size_mm[1] / mon_res_px[1]
    cx = mon_pos_px[0] + mon_res_px[0] / 2
    cy = mon_pos_px[1] + mon_res_px[1] / 2
    left = (win_pos_px[0] - cx) * sx
    right = (win_pos_px[0] + win_size_px[0] - cx) * sx
    top = -(win_pos_px[1] - cy) * sy
    bottom = -(win_pos_px[1] + win_size_px[1] - cy) * sy
    return ScreenRect(left, right, bottom, top)


def off_axis(rect: ScreenRect, eye: np.ndarray, near: float, far: float) -> tuple[np.ndarray, np.ndarray]:
    """目の位置 eye から rect を窓として見る (投影行列, ビュー行列)。"""
    ex, ey, ez = (float(v) for v in eye)
    k = near / ez
    proj = mu.frustum((rect.x_l - ex) * k, (rect.x_r - ex) * k,
                      (rect.y_b - ey) * k, (rect.y_t - ey) * k, near, far)
    view = mu.translate(-ex, -ey, -ez)
    return proj, view


def clamp_eye(eye: np.ndarray, min_z: float) -> np.ndarray:
    e = np.array(eye, dtype=np.float64)
    e[2] = max(e[2], min_z)
    return e


def front_offset(rect: ScreenRect, home: np.ndarray) -> np.ndarray:
    """「正面」とみなした目の位置 home が、ウインドウ中心の真正面に来るように足すずれ。

    奥行きは変えない（画面からの実際の距離をそのまま使う）。
    """
    cx, cy = rect.center
    return np.array([cx - home[0], cy - home[1], 0.0])
