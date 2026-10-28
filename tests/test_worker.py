"""トラッキングスレッドのループを、偽のカメラと偽の顔検出で動かす（ウインドウは開かない）。"""

import numpy as np

from htviewer.config import load_config
from htviewer.shared import ScreenGeometry, Shared, default_eye_state
from htviewer.tracking import landmarker as lm_mod
from htviewer.tracking import worker as wmod
from htviewer.tracking.landmarker import FaceObservation


class FakeCap:
    def __init__(self, shared, frames):
        self.shared, self.left = shared, frames

    def read(self):
        self.left -= 1
        if self.left <= 0:
            self.shared.quit.set()
        return True, np.full((720, 1280, 3), 80, np.uint8)

    def release(self):
        pass


class FakeLandmarker:
    calls = 0

    def __init__(self, _path):
        pass

    def detect(self, frame, t):
        FakeLandmarker.calls += 1
        if FakeLandmarker.calls % 10 == 0:
            return None   # ときどき見失う
        rng = np.random.default_rng(FakeLandmarker.calls)
        eyes = np.array([[600.0, 330], [690, 330]]) + rng.normal(0, 0.5, (2, 2))
        pts = np.tile([640.0, 360.0], (478, 1))
        return FaceObservation(pts, eyes, np.array([17.0, 17.0]), eyes, 0.05, (1280, 720))

    def close(self):
        pass


def test_worker_loop_publishes_state_and_records(monkeypatch, tmp_path):
    cfg = load_config()
    shared = Shared(default_eye_state(np.array([0, 0, 600.0]), 63), ScreenGeometry(597.7, 336.2))
    shown = []
    monkeypatch.setattr(wmod, "open_camera", lambda _cfg: (FakeCap(shared, 40), 0))
    monkeypatch.setattr(lm_mod, "Landmarker", FakeLandmarker)
    monkeypatch.setattr(wmod.cv2, "imshow", lambda _n, img: shown.append(img.shape))
    monkeypatch.setattr(wmod.cv2, "waitKeyEx", lambda _d: -1)
    monkeypatch.setattr(wmod.cv2, "getWindowProperty", lambda *_: 1.0)
    monkeypatch.setattr(wmod.cv2, "destroyAllWindows", lambda: None)

    rec = tmp_path / "rec.csv"
    w = wmod.TrackingWorker(cfg, shared, rec)
    w.run()

    assert len(shown) == 40 and shown[0] == (720, 1280, 3)
    st = shared.get_eye()
    assert st.center_eye_mm[2] > 300            # 推定した距離が反映されている
    assert np.all(np.isfinite(st.velocity_mm_s))
    lines = rec.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 41 and lines[0].startswith("t,tracked")
    tracked = {float(line.split(",")[1]) for line in lines[1:]}
    assert tracked == {0.0, 1.0}                 # 見失ったフレームも記録されている
    home, version = shared.get_home()            # 起動直後の目の位置が「正面」として決まる
    assert version == 1 and home is not None and home[2] > 300
    assert np.allclose((w.smoother.default[:3] + w.smoother.default[3:]) / 2, home)   # 見失ったらここへ戻る
