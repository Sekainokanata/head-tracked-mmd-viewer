"""Webカメラの取得。

顔認証（Windows Hello）対応カメラは赤外線カメラが別デバイスとして見えることがあるため、
device_index = -1 のときはカラー映像を返すデバイスを自動で選ぶ。
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

log = logging.getLogger(__name__)

_BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
MAX_PROBE = 6


def is_color_frame(frame: np.ndarray | None) -> bool:
    """赤外線カメラはグレースケール（3チャンネルでも各チャンネルがほぼ同じ）になる。"""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return False
    small = frame[::8, ::8].astype(np.int16)
    diff = np.abs(small[..., 0] - small[..., 1]).mean() + np.abs(small[..., 1] - small[..., 2]).mean()
    return diff > 1.0


def _open(index: int, cfg) -> cv2.VideoCapture | None:
    backend = _BACKENDS.get(cfg.get("camera.backend", "dshow"), cv2.CAP_ANY)
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    fourcc = cfg.get("camera.fourcc", "")
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.get("camera.width", 1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.get("camera.height", 720))
    cap.set(cv2.CAP_PROP_FPS, cfg.get("camera.fps", 30))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    exposure = cfg.get("camera.exposure", "auto")
    if exposure != "auto":
        # 暗い部屋では自動露出が露光時間を延ばして 10 fps 程度に落ちるため、固定できるようにする
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
    return cap


def open_camera(cfg) -> tuple[cv2.VideoCapture | None, int]:
    """(cap, index) を返す。開けなければ (None, -1)。"""
    index = int(cfg.get("camera.device_index", -1))
    if index >= 0:
        cap = _open(index, cfg)
        if cap is not None:
            return cap, index
        log.error("カメラ %d を開けませんでした", index)
        return None, -1

    for i in range(MAX_PROBE):
        cap = _open(i, cfg)
        if cap is None:
            continue
        frame = None
        for _ in range(10):  # 起動直後は真っ黒なフレームが来ることがあるので数枚読む
            ok, frame = cap.read()
            if ok and frame is not None and frame.mean() > 2:
                break
        if is_color_frame(frame):
            h, w = frame.shape[:2]
            log.info("カメラ %d を使用します（%dx%d）", i, w, h)
            return cap, i
        log.info("カメラ %d はカラー映像ではないため使用しません", i)
        cap.release()
    return None, -1
