"""画像上の目の位置から、ワールド座標（mm）の目の位置を推定する。

ワールド座標: 原点 = モニタ表示面の中心、+X = ユーザーから見て右、+Y = 上、+Z = 画面から手前。
カメラ座標（OpenCV）: +x = 画像の右、+y = 画像の下、+z = カメラの向き（ユーザーの方）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from htviewer.tracking.landmarker import FaceObservation

MIN_COS_YAW = 0.5   # 首振り補正の上限（60°）


@dataclass(frozen=True)
class CameraModel:
    image_width: int
    image_height: int
    hfov_deg: float
    position_mm: np.ndarray    # ワールド座標でのレンズの位置
    pitch_deg: float = 0.0     # 下向きが正
    flip_x: bool = False

    @property
    def f_px(self) -> float:
        return (self.image_width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    @property
    def principal(self) -> tuple[float, float]:
        return self.image_width / 2, self.image_height / 2

    def pixel_to_world(self, u: float, v: float, depth_mm: float) -> np.ndarray:
        cx, cy = self.principal
        f = self.f_px
        xc = (u - cx) * depth_mm / f
        yc = (v - cy) * depth_mm / f
        zc = depth_mm
        # 下向きのチルトを補正（x 軸まわりの回転）して水平なカメラの座標へ
        t = math.radians(self.pitch_deg)
        yl = yc * math.cos(t) + zc * math.sin(t)
        zl = -yc * math.sin(t) + zc * math.cos(t)
        # カメラはユーザーの方を向いているので x と y の向きが逆になる
        sx = 1.0 if self.flip_x else -1.0
        return np.array([sx * xc, -yl, zl]) + self.position_mm

    def world_to_pixel(self, p: np.ndarray) -> tuple[float, float, float]:
        """pixel_to_world の逆変換（テスト・確認用）。(u, v, depth) を返す。"""
        q = np.asarray(p, dtype=np.float64) - self.position_mm
        sx = 1.0 if self.flip_x else -1.0
        xc, yl, zl = sx * q[0], -q[1], q[2]
        t = math.radians(self.pitch_deg)
        yc = yl * math.cos(t) - zl * math.sin(t)
        zc = yl * math.sin(t) + zl * math.cos(t)
        cx, cy = self.principal
        f = self.f_px
        return cx + xc * f / zc, cy + yc * f / zc, zc


def camera_position(screen_height_mm: float, offset_from_top_center_mm) -> np.ndarray:
    return np.array([0.0, screen_height_mm / 2, 0.0]) + np.asarray(offset_from_top_center_mm, dtype=np.float64)


@dataclass(frozen=True)
class EyeMeasurement:
    left_mm: np.ndarray        # ユーザーの左目（ワールド x が小さい方）
    right_mm: np.ndarray
    distance_mm: float         # IPD 方式による距離（depth_scale 適用後）
    raw_distance_mm: float     # depth_scale 適用前（キャリブレーション用）
    iris_distance_mm: float    # 虹彩方式による距離（参考値）
    yaw_rad: float

    @property
    def center_mm(self) -> np.ndarray:
        return (self.left_mm + self.right_mm) / 2


def estimate(obs: FaceObservation, cam: CameraModel, ipd_mm: float, iris_mm: float,
             depth_scale: float, yaw_rad: float | None = None) -> EyeMeasurement:
    """yaw_rad を渡すと obs.yaw_rad の代わりに使う（平滑化した首振り角を使うため）。

    ipd_mm は左右の目の中心（目頭と目尻の中点）の間隔。瞳孔間距離とほぼ同じ。
    """
    sx = cam.image_width / obs.image_size[0]   # 設定と実際の解像度が違う場合に合わせる
    eyes = obs.eye_px * sx
    ipd_px = float(np.linalg.norm(eyes[1] - eyes[0]))
    yaw = obs.yaw_rad if yaw_rad is None else yaw_rad
    cos_yaw = max(math.cos(yaw), MIN_COS_YAW)
    ipd_px_corrected = max(ipd_px / cos_yaw, 1e-3)

    f = cam.f_px
    raw = f * ipd_mm / ipd_px_corrected
    depth = raw * depth_scale
    iris_px = float(np.mean(obs.iris_diam_px)) * sx
    iris_depth = f * iris_mm / iris_px * depth_scale if iris_px > 0 else float("nan")

    a = cam.pixel_to_world(eyes[0, 0], eyes[0, 1], depth)
    b = cam.pixel_to_world(eyes[1, 0], eyes[1, 1], depth)
    left, right = (a, b) if a[0] <= b[0] else (b, a)
    return EyeMeasurement(left, right, depth, raw, iris_depth, yaw)
