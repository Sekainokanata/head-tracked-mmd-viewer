"""MediaPipe Face Landmarker のラッパー。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

# 虹彩の中心と外周（MediaPipe の 478 点モデル）
IRIS_A_CENTER, IRIS_A_RING = 468, (469, 470, 471, 472)
IRIS_B_CENTER, IRIS_B_RING = 473, (474, 475, 476, 477)
# 目頭と目尻（片目ずつ）。目の位置はこの中点とする。虹彩と違い、視線を動かしても位置が変わらない
EYE_A_CORNERS = (33, 133)
EYE_B_CORNERS = (362, 263)


def _contour(conns) -> list[tuple[int, int]]:
    return [(c.start, c.end) for c in conns]


EYE_CONTOURS = (
    _contour(vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE)
    + _contour(vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE)
)


@dataclass
class FaceObservation:
    landmarks_px: np.ndarray   # (478, 2) 生のカメラ画像上のピクセル座標
    iris_px: np.ndarray        # (2, 2) 虹彩中心。画像上の x が小さい順
    iris_diam_px: np.ndarray   # (2,) 虹彩の直径
    eye_px: np.ndarray         # (2, 2) 目の中心（目頭と目尻の中点）。画像上の x が小さい順
    yaw_rad: float             # 顔の左右の向き（0 = 正面）
    image_size: tuple[int, int]  # (幅, 高さ)


def _yaw_from_matrix(m: np.ndarray) -> float:
    r = np.asarray(m, dtype=np.float64)[:3, :3]
    r = r / np.linalg.norm(r, axis=0, keepdims=True)
    return math.atan2(r[0, 2], r[2, 2])


class Landmarker:
    def __init__(self, model_path: Path):
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} がありません。先に `python scripts/setup_models.py` を実行してください。"
            )
        # MediaPipe はパスに日本語を含むファイルを開けないため、中身を読んでバッファで渡す
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=2,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_facial_transformation_matrixes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def close(self) -> None:
        self._lm.close()

    def detect(self, frame_bgr: np.ndarray, timestamp_s: float) -> FaceObservation | None:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(timestamp_s * 1000), self._last_ts + 1)  # 単調増加が必須
        self._last_ts = ts
        result = self._lm.detect_for_video(image, ts)
        if not result.face_landmarks:
            return None

        faces = [np.array([(p.x * w, p.y * h) for p in lms]) for lms in result.face_landmarks]
        areas = [np.prod(f.max(axis=0) - f.min(axis=0)) for f in faces]
        best = int(np.argmax(areas))  # 複数人なら一番大きく映った顔
        pts = faces[best]
        if len(pts) < 478:
            return None

        centers = np.array([pts[IRIS_A_CENTER], pts[IRIS_B_CENTER]])
        diams = np.array([
            _iris_diameter(pts, IRIS_A_RING),
            _iris_diameter(pts, IRIS_B_RING),
        ])
        order = np.argsort(centers[:, 0])
        eyes = np.array([pts[list(EYE_A_CORNERS)].mean(axis=0), pts[list(EYE_B_CORNERS)].mean(axis=0)])
        eyes = eyes[np.argsort(eyes[:, 0])]
        yaw = 0.0
        if result.facial_transformation_matrixes:
            yaw = _yaw_from_matrix(result.facial_transformation_matrixes[best])
        return FaceObservation(pts, centers[order], diams[order], eyes, yaw, (w, h))


def _iris_diameter(pts: np.ndarray, ring: tuple[int, int, int, int]) -> float:
    a, b, c, d = (pts[i] for i in ring)
    # 外周の 4 点は上下左右に並ぶので、向かい合う 2 組の距離の平均を直径とする
    return float((np.linalg.norm(a - c) + np.linalg.norm(b - d)) / 2)
