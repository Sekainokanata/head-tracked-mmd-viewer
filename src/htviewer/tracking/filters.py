"""目の位置の平滑化とロスト時の補間。"""

from __future__ import annotations

import collections
import math

import numpy as np


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """One Euro Filter（Casiez et al., CHI 2012）。ベクトルの各要素に独立に適用する。

    min_cutoff と beta は要素ごとの配列でもよい（奥行きだけ強く平滑化する、など）。
    """

    def __init__(self, min_cutoff=1.0, beta=0.01, d_cutoff: float = 1.0):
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

    def __init__(self, default: np.ndarray, min_cutoff, beta, d_cutoff: float,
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


class ViewpointBlender:
    """30 fps 程度で届く視点を、描画のたびに（165 fps などで）なめらかに補う。

    - 届いた位置と速度から「今この瞬間の位置」を外挿する（latency_s だけ先読みして遅延を補う）。
      奥行きは速度の揺れが大きく、外挿すると揺れが増えるため、既定では横・縦だけ外挿する
    - 新しい値が届いたときに表示位置が飛ばないよう、それまでの表示位置との差を blend_s 秒の
      時定数で減衰させながら新しい軌道へ乗り換える
    """

    def __init__(self, blend_s: float = 0.05, latency_s: float = 0.03, max_extrapolate_s: float = 0.1,
                 extrapolate_z: bool = False):
        self.axes = np.array([1.0, 1.0, 1.0 if extrapolate_z else 0.0])
        self.blend_s = blend_s
        self.latency_s = latency_s
        self.max_extrapolate_s = max_extrapolate_s
        self.extrapolate = True
        self._p: np.ndarray | None = None
        self._v = None
        self._t = 0.0
        self._offset = None
        self._t_arrive = 0.0

    def _trajectory(self, now: float) -> np.ndarray:
        if not self.extrapolate:
            return self._p.copy()
        ahead = min(max(now - self._t + self.latency_s, 0.0), self.max_extrapolate_s)
        return self._p + self._v * self.axes * ahead

    def push(self, pos: np.ndarray, vel: np.ndarray, sample_t: float, now: float) -> None:
        shown = self.at(now) if self._p is not None else np.asarray(pos, dtype=np.float64)
        self._p = np.array(pos, dtype=np.float64)
        self._v = np.array(vel, dtype=np.float64)
        self._t = sample_t
        self._offset = shown - self._trajectory(now)
        self._t_arrive = now

    def at(self, now: float) -> np.ndarray:
        if self._p is None:
            raise ValueError("まだ値が届いていません")
        out = self._trajectory(now)
        if self.blend_s > 0:
            out = out + self._offset * math.exp(-max(now - self._t_arrive, 0.0) / self.blend_s)
        return out


class MotionStats:
    """直近 window_s 秒の視点の更新回数と揺れ幅（確認ウインドウの表示用）。

    揺れ幅は、ゆっくりした頭の動き（直線で近似）を取り除いた残りの標準偏差。
    """

    def __init__(self, window_s: float = 1.0):
        self.window_s = window_s
        self._samples: collections.deque[tuple[float, np.ndarray]] = collections.deque()

    def add(self, t: float, pos: np.ndarray) -> None:
        self._samples.append((t, np.asarray(pos, dtype=np.float64)))
        self._trim(t)

    def _trim(self, now: float) -> None:
        while self._samples and now - self._samples[0][0] > self.window_s:
            self._samples.popleft()

    def update_hz(self, now: float) -> float:
        self._trim(now)
        return len(self._samples) / self.window_s

    def jitter(self) -> tuple[float, float] | None:
        """(横・縦の揺れ, 奥行きの揺れ) [mm]。サンプルが少なければ None。"""
        if len(self._samples) < 8:
            return None
        t = np.array([s[0] for s in self._samples])
        x = np.array([s[1] for s in self._samples])
        a = np.stack([t - t.mean(), np.ones_like(t)], axis=1)
        coef, *_ = np.linalg.lstsq(a, x, rcond=None)
        sd = (x - a @ coef).std(axis=0)
        return float(max(sd[0], sd[1])), float(sd[2])


class HomePosition:
    """起動直後（または取り直しの要求後）に検出した目の位置を平均して「正面」の位置を決める。"""

    def __init__(self, samples: int = 15):
        self.samples = samples
        self._buf: list[np.ndarray] = []
        self.value: np.ndarray | None = None

    @property
    def ready(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._buf.clear()
        self.value = None

    def add(self, pos: np.ndarray) -> np.ndarray | None:
        """決まったらその位置を返す（決まった回だけ）。"""
        if self.ready:
            return None
        self._buf.append(np.asarray(pos, dtype=np.float64))
        if len(self._buf) < self.samples:
            return None
        self.value = np.mean(self._buf, axis=0)
        self._buf.clear()
        return self.value.copy()
