"""MediaPipe Face Landmarker のモデルファイルをダウンロードする。

使い方: python scripts/setup_models.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


def main() -> int:
    if MODEL_PATH.exists():
        print(f"既にあります: {MODEL_PATH}")
        return 0
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MODEL_PATH.with_suffix(".part")
    print(f"ダウンロード中: {MODEL_URL}")
    with urllib.request.urlopen(MODEL_URL, timeout=60) as res, open(tmp, "wb") as f:
        while chunk := res.read(1 << 16):
            f.write(chunk)
    tmp.replace(MODEL_PATH)
    print(f"保存しました: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
