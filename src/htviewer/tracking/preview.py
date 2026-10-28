"""確認ウインドウ（Webカメラ映像に目の認識結果を重ねる）の描画。

OpenCV の putText は日本語を描けないため、画面上の文字は英語にする。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from htviewer.tracking.estimator import CameraModel, EyeMeasurement
from htviewer.tracking.landmarker import EYE_CONTOURS, FaceObservation

GREEN = (0, 220, 0)
RED = (0, 0, 255)
WHITE = (240, 240, 240)
GRAY = (150, 150, 150)
YELLOW = (0, 220, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class PreviewInfo:
    fps: float
    tracked: bool
    face_count: int
    measurement: EyeMeasurement | None
    eye_mm: np.ndarray            # フィルタ後の視点
    eye_mode: str
    calib_input: str | None       # キャリブレーションの入力中なら入力文字列
    message: str = ""
    update_hz: float = 0.0        # 直近 1 秒に顔を検出できた回数
    jitter: tuple[float, float] | None = None   # 直近 1 秒の視点の揺れ幅（横・縦, 奥行き）[mm]
    home_mm: np.ndarray | None = None   # 正面とみなしている目の位置（未設定なら None）


class PreviewDrawer:
    def __init__(self) -> None:
        self.mirror = True
        self.show_all = False
        self._last_obs: FaceObservation | None = None

    def draw(self, frame: np.ndarray, obs: FaceObservation | None, info: PreviewInfo,
             cam: CameraModel | None) -> np.ndarray:
        img = cv2.flip(frame, 1) if self.mirror else frame.copy()
        w = img.shape[1]

        def P(p) -> tuple[int, int]:
            x, y = float(p[0]), float(p[1])
            return (int(round(w - 1 - x)) if self.mirror else int(round(x)), int(round(y)))

        if obs is not None:
            self._last_obs = obs
            pts = obs.landmarks_px
            if self.show_all:
                for p in pts:
                    cv2.circle(img, P(p), 1, GRAY, -1, cv2.LINE_AA)
            for a, b in EYE_CONTOURS:
                cv2.line(img, P(pts[a]), P(pts[b]), GREEN, 1, cv2.LINE_AA)
            for c, d in zip(obs.iris_px, obs.iris_diam_px):
                cv2.circle(img, P(c), max(int(d / 2), 2), GREEN, 1, cv2.LINE_AA)
                cv2.circle(img, P(c), 3, GREEN, -1, cv2.LINE_AA)
            mid = obs.iris_px.mean(axis=0)
            if info.eye_mode != "center" and cam is not None and info.measurement is not None:
                # 片目モードでは、視点に使っている目に十字を出す
                target = info.measurement.left_mm if info.eye_mode == "left" else info.measurement.right_mm
                u, v, _ = cam.world_to_pixel(target)
                mid = np.array([u, v]) * (obs.image_size[0] / cam.image_width)
            cx, cy = P(mid)
            cv2.drawMarker(img, (cx, cy), GREEN, cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)
        elif self._last_obs is not None:
            mid = self._last_obs.iris_px.mean(axis=0)
            cv2.drawMarker(img, P(mid), RED, cv2.MARKER_TILTED_CROSS, 24, 2, cv2.LINE_AA)

        self._hud(img, info)
        return img

    def _hud(self, img: np.ndarray, info: PreviewInfo) -> None:
        h, w = img.shape[:2]
        bar = img[:34].copy()
        img[:34] = (bar * 0.4).astype(np.uint8)
        status, color = ("TRACKING", GREEN) if info.tracked else ("LOST", RED)
        cv2.circle(img, (16, 17), 7, color, -1, cv2.LINE_AA)
        _text(img, f"{status}   Camera {info.fps:4.1f} fps   Update {info.update_hz:4.1f} Hz   Eye: {info.eye_mode}",
              (30, 24), color)
        if info.jitter is not None:
            jx, jz = info.jitter
            _text(img, f"Jitter(1s): xy {jx:4.1f} mm  z {jz:4.1f} mm", (w - 290, 24), WHITE)
        if 0 < info.fps < 20:
            _text(img, "Low camera fps: make the room brighter", (10, 58), YELLOW, 0.6, 2)

        bottom = h - 74
        img[bottom:] = (img[bottom:] * 0.4).astype(np.uint8)
        e = info.eye_mm
        front = "Front: setting..." if info.home_mm is None else f"Front: X={info.home_mm[0]:+.0f} Y={info.home_mm[1]:+.0f}"
        _text(img, f"Eye(mm): X={e[0]:+7.1f}  Y={e[1]:+7.1f}  Z={e[2]:6.1f}   {front}", (10, bottom + 22), WHITE)
        m = info.measurement
        if m is not None:
            iris = f"{m.iris_distance_mm / 10:5.1f} cm" if np.isfinite(m.iris_distance_mm) else "--"
            _text(img, f"Distance: {m.distance_mm / 10:5.1f} cm  (iris: {iris})  Yaw: {np.degrees(m.yaw_rad):+4.0f} deg",
                  (10, bottom + 44), WHITE)
        if info.calib_input is not None:
            _text(img, f"CALIBRATE: type real eye-to-screen distance in cm, Enter=OK Esc=cancel: {info.calib_input}_",
                  (10, bottom + 66), YELLOW, 0.45)
        else:
            _text(img, info.message or "[C]calib  [M]mirror  [L]landmarks  [Q]quit", (10, bottom + 66), GRAY, 0.45)
        if info.measurement is None and not info.tracked and info.face_count == 0:
            _text(img, "No face", (w // 2 - 50, h // 2), RED, 0.8, 2)


def _text(img, s, org, color, scale=0.5, thick=1):
    # OpenCV 5 は線の太さで文字幅が変わるため、太い縁取りではなく同じ太さの影を 1px ずらして描く
    cv2.putText(img, s, (org[0] + 1, org[1] + 1), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def no_camera_image(width: int = 640, height: int = 360) -> np.ndarray:
    img = np.full((height, width, 3), 30, np.uint8)
    _text(img, "Camera not found", (width // 2 - 110, height // 2 - 10), RED, 0.8, 2)
    _text(img, "Mouse mode is active in the 3D window. [Q]quit", (20, height // 2 + 30), WHITE)
    return img
