"""視点の揺れ・カクつき・更新回数を計測する（フィルタ調整用）。

使い方: python scripts/measure_tracking.py [秒数] [--model モデル] [--csv 記録先]
計測中は画面の前で、前半は静止、後半はゆっくり頭を左右に動かしてください。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from htviewer import app as appmod
from htviewer.config import load_config


def residual_std(t: np.ndarray, x: np.ndarray, window_s: float = 1.0) -> np.ndarray:
    """ゆっくりした動き（window_s ごとの直線）を除いた残りの標準偏差。"""
    out = []
    for t0 in np.arange(t[0], t[-1] - window_s, window_s / 2):
        m = (t >= t0) & (t < t0 + window_s)
        if m.sum() < 8:
            continue
        a = np.stack([t[m] - t[m].mean(), np.ones(m.sum())], axis=1)
        coef, *_ = np.linalg.lstsq(a, x[m], rcond=None)
        out.append((x[m] - a @ coef).std(axis=0))
    return np.median(np.array(out), axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("seconds", type=float, nargs="?", default=20.0)
    ap.add_argument("--model")
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()

    shown: list[tuple[float, np.ndarray]] = []
    orig = appmod.App.current_eye

    def current_eye(self, rect, on_monitor):
        eye = orig(self, rect, on_monitor)
        if self.shared.get_eye().tracked:
            shown.append((time.perf_counter(), eye.copy()))
        return eye

    appmod.App.current_eye = current_eye
    extra = {"record_path": args.csv} if args.csv else {}   # 旧版との比較時は記録なしで動かす
    app = appmod.App(load_config(), use_tracking=True, **extra)
    if args.model:
        app.load([args.model])
    app.run(exit_after=args.seconds)

    if len(shown) < 100:
        print("顔を追跡できたフレームが少なすぎます", file=sys.stderr)
        return 1
    t = np.array([s[0] for s in shown])
    x = np.array([s[1] for s in shown])
    dt = np.diff(t)
    print(f"描画: {1 / np.median(dt):.0f} fps（顔を追跡できた {len(t)} フレーム）")
    sd = residual_std(t, x)
    print(f"表示している視点の揺れ（1 秒ごとの直線からの残差の中央値）: x {sd[0]:.2f}  y {sd[1]:.2f}  z {sd[2]:.2f} mm")
    # カクつき: 1 フレームの移動量が前後のフレームと比べてどれだけ不連続か（2 階差分）
    jerk = np.linalg.norm(np.diff(x, 2, axis=0)[:, :2], axis=1)
    print(f"カクつき（横・縦の 2 階差分）: 中央値 {np.median(jerk):.3f}  p99 {np.percentile(jerk, 99):.3f} mm")
    if args.csv:
        print(f"測定値を記録しました: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
