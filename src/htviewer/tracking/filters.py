"""目の位置の平滑化とロスト時の補間。"""

from __future__ import annotations

import math

import numpy as np


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """One Euro Filter（Casiez et al., CHI 2012）。ベクトルの各要素に独立に適用する。"""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self, x: np.ndarray | None = None, t: float | None = None) -> None:
        self.x = None if x is None else np.array(x, dtype=np.float64)
        self.dx = None if x is None else np.zeros_like(self.x)
        self.t = t

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.x is None or self.t is None:
            self.reset(x, t)
            return self.x.copy()
        dt = t - self.t
        if dt <= 0:
            return self.x.copy()
        a_d = _alpha(self.d_cutoff, dt)
        dx = (x - self.x) / dt
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = np.array([_alpha(c, dt) for c in np.atleast_1d(cutoff)]).reshape(x.shape)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x.copy()


def _smoothstep(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


class EyeSmoother:
    """左右の目（6 要素）をまとめて平滑化し、ロスト・再検出時の動きをなめらかにする。

    - 検出できない間は直前の位置を保持
    - hold_s を過ぎたら return_s かけて既定の位置へ戻す
    - 既定位置へ戻り始めた後に再検出したら reacquire_s かけて追従に戻す
    """

    def __init__(self, default: np.ndarray, min_cutoff: float, beta: float, d_cutoff: float,
                 hold_s: float = 0.5, return_s: float = 1.0, reacquire_s: float = 0.2):
        self.default = np.asarray(default, dtype=np.float64)
        self.filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.hold_s, self.return_s, self.reacquire_s = hold_s, return_s, reacquire_s
        self.output = self.default.copy()
        self.velocity = np.zeros_like(self.default)
        self.last_seen: float | None = None
        self._lost_from: np.ndarray | None = None
        self._blend_from: np.ndarray | None = None
        self._blend_t0 = 0.0

    def update(self, t: float, measurement: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, float]:
        """(位置, 速度, 信頼度) を返す。"""
        if measurement is not None:
            m = np.asarray(measurement, dtype=np.float64)
            if self.last_seen is None or t - self.last_seen > self.hold_s:
                # 長くロストしていた：フィルタを現在値で初期化し、出力は補間でつなぐ
                self.filter.reset(m, t)
                self._blend_from = self.output.copy()
                self._blend_t0 = t
            filtered = self.filter(m, t)
            if self._blend_from is not None:
                s = _smoothstep((t - self._blend_t0) / self.reacquire_s) if self.reacquire_s > 0 else 1.0
                out = self._blend_from + (filtered - self._blend_from) * s
                if s >= 1.0:
                    self._blend_from = None
            else:
                out = filtered
            self.velocity = self.filter.dx.copy() if self.filter.dx is not None else np.zeros_like(out)
            self.output = out
            self.last_seen = t
            self._lost_from = None
            return self.output.copy(), self.velocity.copy(), 1.0

        self.velocity = np.zeros_like(self.output)
        if self.last_seen is None:
            self.output = self.default.copy()
            return self.output.copy(), self.velocity.copy(), 0.0
        lost = t - self.last_seen
        if lost <= self.hold_s:
            return self.output.copy(), self.velocity.copy(), 1.0 - lost / max(self.hold_s, 1e-6) * 0.5
        if self._lost_from is None:
            self._lost_from = self.output.copy()
        s = _smoothstep((lost - self.hold_s) / self.return_s) if self.return_s > 0 else 1.0
        self.output = self._lost_from + (self.default - self._lost_from) * s
        return self.output.copy(), self.velocity.copy(), 0.5 * (1 - s)
