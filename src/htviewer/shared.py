"""スレッド間で共有する状態。"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class EyeState:
    timestamp: float              # カメラ画像を取得した時刻 time.perf_counter() [s]
    tracked: bool                 # このフレームで顔を検出できたか
    left_eye_mm: np.ndarray       # 左目の位置（ワールド座標, mm, フィルタ後）
    right_eye_mm: np.ndarray      # 右目の位置
    center_eye_mm: np.ndarray     # 両目の中点
    velocity_mm_s: np.ndarray     # 中点の速度（遅延補償の予測に使う）
    confidence: float             # 0〜1（追跡中 1、ロスト後は時間とともに 0 へ）

    def eye(self, mode: str) -> np.ndarray:
        if mode == "left":
            return self.left_eye_mm
        if mode == "right":
            return self.right_eye_mm
        return self.center_eye_mm


def default_eye_state(default_center: np.ndarray, ipd_mm: float) -> EyeState:
    c = np.asarray(default_center, dtype=np.float64)
    half = np.array([ipd_mm / 2, 0.0, 0.0])
    return EyeState(0.0, False, c - half, c + half, c.copy(), np.zeros(3), 0.0)


@dataclass
class ScreenGeometry:
    """カメラを載せているモニタの物理サイズ。描画スレッドが更新し、トラッキングスレッドが読む。"""

    width_mm: float
    height_mm: float


@dataclass
class Shared:
    eye: EyeState
    geometry: ScreenGeometry
    quit: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    camera_ok: bool = False
    eye_mode: str = "center"      # 視点に使う目: "center" | "left" | "right"
    error: str = ""               # トラッキング側の致命的なエラー（3Dウインドウのタイトルに出す）
    home: np.ndarray | None = None    # 「正面」とみなす目の位置（両目の中点、ワールド座標 mm）
    home_version: int = 0             # home が決まり直すたびに増える
    rehome: threading.Event = field(default_factory=threading.Event)   # 正面の取り直しの要求

    def set_home(self, center: np.ndarray) -> None:
        with self.lock:
            self.home = np.array(center, dtype=np.float64)
            self.home_version += 1

    def get_home(self) -> tuple[np.ndarray | None, int]:
        with self.lock:
            return self.home, self.home_version

    def set_eye(self, state: EyeState) -> None:
        with self.lock:
            self.eye = state

    def get_eye(self) -> EyeState:
        with self.lock:
            return self.eye
