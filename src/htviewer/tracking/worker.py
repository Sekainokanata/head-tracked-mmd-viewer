"""トラッキングスレッド: カメラ取得 → 検出 → 推定 → 平滑化 → 確認ウインドウ表示。

OpenCV のウインドウはこのスレッドだけで扱う。
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from htviewer.config import MODELS_DIR, Config
from htviewer.shared import EyeState, Shared
from htviewer.tracking.camera import open_camera
from htviewer.tracking.estimator import CameraModel, camera_position, estimate
from htviewer.tracking.filters import EyeSmoother, HomePosition, MotionStats, OneEuroFilter
from htviewer.tracking.preview import PreviewDrawer, PreviewInfo, no_camera_image

log = logging.getLogger(__name__)

WINDOW = "Eye Tracking"


class TrackingWorker(threading.Thread):
    def __init__(self, cfg: Config, shared: Shared, record_path: Path | None = None):
        super().__init__(name="tracking", daemon=True)
        self.record_path = record_path
        self.cfg = cfg
        self.shared = shared
        self.drawer = PreviewDrawer()
        self.depth_scale = float(cfg.get("tracking.depth_scale", 1.0))
        self._raw_depths: collections.deque[float] = collections.deque(maxlen=15)
        self._calib: str | None = None
        self._message = ""
        self._message_until = 0.0

        ipd = float(cfg.get("tracking.ipd_mm", 63.0))
        center = np.asarray(cfg.get("tracking.default_eye_mm"), dtype=np.float64)
        half = np.array([ipd / 2, 0, 0])
        f = cfg.get("tracking.filter")
        # 奥行きは揺れやすく、少し遅れても気づきにくいので、横・縦より強く平滑化する
        def per_axis(xy, z):
            return np.array([xy, xy, z, xy, xy, z], dtype=np.float64)

        self.smoother = EyeSmoother(
            np.concatenate([center - half, center + half]),
            per_axis(f["min_cutoff_xy"], f["min_cutoff_z"]), per_axis(f["beta_xy"], f["beta_z"]),
            f["d_cutoff"],
            cfg.get("tracking.lost_hold_s", 0.5), cfg.get("tracking.return_s", 1.0),
            cfg.get("tracking.reacquire_s", 0.2),
        )
        self.yaw_filter = OneEuroFilter(f.get("yaw_min_cutoff", 0.5), 0.0, f["d_cutoff"])
        self.stats = MotionStats(1.0)
        self.home = HomePosition(int(cfg.get("tracking.home_samples", 15)))
        self.home_enabled = bool(cfg.get("tracking.home_on_start", True))

    # ---- 共通 ----

    def _camera_model(self, w: int, h: int) -> CameraModel:
        c = self.cfg
        return CameraModel(
            w, h, float(c.get("camera.hfov_deg", 72.0)),
            camera_position(self.shared.geometry.height_mm, c.get("camera.offset_from_top_center_mm")),
            float(c.get("camera.pitch_deg", 0.0)), bool(c.get("camera.flip_x", False)),
        )

    def _flash(self, msg: str, seconds: float = 3.0) -> None:
        self._message = msg
        self._message_until = time.perf_counter() + seconds

    def _publish(self, t: float, tracked: bool, vec: np.ndarray, vel: np.ndarray, conf: float) -> EyeState:
        left, right = vec[:3], vec[3:]
        state = EyeState(t, tracked, left, right, (left + right) / 2, (vel[:3] + vel[3:]) / 2, conf)
        self.shared.set_eye(state)
        return state

    def _show(self, img: np.ndarray) -> bool:
        """表示してキー入力を処理する。終了すべきなら False。"""
        cv2.imshow(WINDOW, img)
        key = cv2.waitKeyEx(1)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return False
        if key == -1:
            return True
        return self._on_key(key)

    def _on_key(self, key: int) -> bool:
        ch = key & 0xFF
        if self._calib is not None:
            if ch == 27:
                self._calib = None
            elif ch in (13, 10):
                self._finish_calibration()
            elif ch == 8:
                self._calib = self._calib[:-1]
            elif chr(ch) in "0123456789." and len(self._calib) < 6:
                self._calib += chr(ch)
            return True
        if ch in (ord("q"), ord("Q"), 27):
            return False
        if ch in (ord("m"), ord("M")):
            self.drawer.mirror = not self.drawer.mirror
        elif ch in (ord("l"), ord("L")):
            self.drawer.show_all = not self.drawer.show_all
        elif ch in (ord("c"), ord("C")):
            if self._raw_depths:
                self._calib = ""
            else:
                self._flash("Calibration needs a tracked face.")
        return True

    def _finish_calibration(self) -> None:
        text, self._calib = self._calib, None
        try:
            measured_mm = float(text) * 10
        except (TypeError, ValueError):
            self._flash("Invalid number.")
            return
        if not (100 <= measured_mm <= 3000) or not self._raw_depths:
            self._flash("Distance must be 10-300 cm.")
            return
        raw = float(np.median(self._raw_depths))
        self.depth_scale = measured_mm / raw
        self.cfg.save_user({"tracking": {"depth_scale": round(self.depth_scale, 4)}})
        log.info("奥行きキャリブレーション: depth_scale = %.4f", self.depth_scale)
        self._flash(f"Saved depth_scale = {self.depth_scale:.3f}")

    # ---- メインループ ----

    def run(self) -> None:
        try:
            self._run()
        except Exception:
            log.exception("トラッキングスレッドでエラーが発生しました")
            self.shared.error = "トラッキングでエラーが発生しました（ログを確認してください）"
        finally:
            cv2.destroyAllWindows()

    def _run(self) -> None:
        from htviewer.tracking.landmarker import Landmarker

        try:
            landmarker = Landmarker(MODELS_DIR / "face_landmarker.task")
        except FileNotFoundError as e:
            log.error("%s", e)
            self.shared.error = "顔認識モデルがありません（scripts/setup_models.py を実行してください）"
            landmarker = None

        cap, _ = open_camera(self.cfg) if landmarker is not None else (None, -1)
        self.shared.camera_ok = cap is not None
        if cap is None:
            if landmarker is not None:
                log.error("カメラが見つかりません。マウス視点モードで続行します。")
                landmarker.close()
            self._run_without_camera()
            return

        ipd = float(self.cfg.get("tracking.ipd_mm", 63.0))
        iris = float(self.cfg.get("tracking.iris_mm", 11.7))
        fps = 0.0
        last = time.perf_counter()
        fails = 0
        rec = self._open_record()
        try:
            while not self.shared.quit.is_set():
                ok, frame = cap.read()
                t = time.perf_counter()
                if not ok or frame is None:
                    fails += 1
                    if fails > 60:
                        log.error("カメラから映像を取得できなくなりました")
                        self.shared.camera_ok = False
                        self._run_without_camera()
                        return
                    time.sleep(0.01)
                    continue
                fails = 0
                dt = t - last
                last = t
                fps = (1 / dt) if fps == 0 else fps * 0.9 + (1 / max(dt, 1e-6)) * 0.1

                h, w = frame.shape[:2]
                cam = self._camera_model(w, h)
                obs = landmarker.detect(frame, t)
                meas = None
                if obs is not None:
                    yaw = float(self.yaw_filter(np.array([obs.yaw_rad]), t)[0])
                    meas = estimate(obs, cam, ipd, iris, self.depth_scale, yaw)
                    self._raw_depths.append(meas.raw_distance_mm)
                    vec, vel, conf = self.smoother.update(t, np.concatenate([meas.left_mm, meas.right_mm]))
                else:
                    vec, vel, conf = self.smoother.update(t, None)
                state = self._publish(t, obs is not None, vec, vel, conf)
                if obs is not None:
                    self.stats.add(t, state.center_eye_mm)
                    self._update_home(vec)
                if rec is not None:
                    self._record(rec, t, obs, meas, state)

                info = PreviewInfo(
                    fps=fps, tracked=obs is not None, face_count=0 if obs is None else 1,
                    measurement=meas, eye_mm=state.eye(self.shared.eye_mode),
                    eye_mode=self.shared.eye_mode, calib_input=self._calib,
                    message=self._message if t < self._message_until else "",
                    update_hz=self.stats.update_hz(t), jitter=self.stats.jitter(),
                    home_mm=self.shared.get_home()[0] if self.home_enabled else None,
                )
                if not self._show(self.drawer.draw(frame, obs, info, cam)):
                    break
        finally:
            cap.release()
            landmarker.close()
            if rec is not None:
                rec.close()
            self.shared.quit.set()

    # ---- 正面の位置 ----

    def _update_home(self, vec: np.ndarray) -> None:
        """起動直後に検出した目の位置を「正面」とする。見失ったときもこの位置へ戻す。"""
        if not self.home_enabled:
            return
        if self.shared.rehome.is_set():
            self.shared.rehome.clear()
            self.home.reset()
        home = self.home.add(vec)
        if home is not None:
            center = (home[:3] + home[3:]) / 2
            self.smoother.default = home.copy()
            self.shared.set_home(center)
            log.info("正面の位置を設定しました: %s mm", np.round(center, 1))

    # ---- 記録（フィルタ調整用） ----

    def _open_record(self):
        if self.record_path is None:
            return None
        f = open(self.record_path, "w", encoding="utf-8", newline="")
        f.write("t,tracked,raw_lx,raw_ly,raw_lz,raw_rx,raw_ry,raw_rz,raw_dist,iris_dist,yaw,"
                "out_cx,out_cy,out_cz,out_vx,out_vy,out_vz\n")
        log.info("トラッキングの記録を開始します: %s", self.record_path)
        return f

    @staticmethod
    def _record(f, t, obs, meas, state: EyeState) -> None:
        if meas is not None:
            raw = [*meas.left_mm, *meas.right_mm, meas.raw_distance_mm, meas.iris_distance_mm, meas.yaw_rad]
        else:
            raw = [""] * 9
        vals = [t, int(obs is not None), *raw, *state.center_eye_mm, *state.velocity_mm_s]
        f.write(",".join(v if isinstance(v, str) else f"{v:.4f}" for v in vals) + "\n")

    def _run_without_camera(self) -> None:
        img = no_camera_image()
        if self.shared.error:
            cv2.putText(img, "Face model missing: run scripts/setup_models.py", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        while not self.shared.quit.is_set():
            if not self._show(img):
                break
            time.sleep(0.05)
        self.shared.quit.set()
