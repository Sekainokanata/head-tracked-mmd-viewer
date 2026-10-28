"""アプリ全体の起動・終了とメインループ。"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import glfw
import moderngl
import numpy as np

from htviewer.config import Config, load_config
from htviewer.mmd import loader
from htviewer.render.projection import ScreenRect, clamp_eye, front_offset, monitor_size_mm, window_rect_mm
from htviewer.render.renderer import Renderer, ViewParams
from htviewer.render.window import TITLE, Window
from htviewer.shared import ScreenGeometry, Shared, default_eye_state
from htviewer.tracking.filters import ViewpointBlender

log = logging.getLogger("htviewer")

EYE_MODES = ("center", "left", "right")
EYE_MODE_LABEL = {"center": "両目の中点", "left": "左目", "right": "右目"}


class App:
    def __init__(self, cfg: Config, use_tracking: bool = True, record_path: Path | None = None):
        self.cfg = cfg
        self.window = Window(cfg)
        self.ctx = moderngl.create_context()
        log.info("OpenGL: %s / %s", self.ctx.info.get("GL_RENDERER"), self.ctx.info.get("GL_VERSION"))
        self.renderer = Renderer(self.ctx, cfg)
        self.view = ViewParams(show_room=bool(cfg.get("render.room", True)),
                               show_grid=bool(cfg.get("render.grid", True)),
                               model_depth_mm=float(cfg.get("mmd.model_depth_mm", 80.0)))

        self.monitor_mm = self._monitor_size()
        ipd = float(cfg.get("tracking.ipd_mm", 63.0))
        self.default_eye = np.asarray(cfg.get("tracking.default_eye_mm"), dtype=np.float64)
        self.shared = Shared(default_eye_state(self.default_eye, ipd),
                             ScreenGeometry(*self.monitor_mm))
        self.tracking_enabled = use_tracking
        self.worker = None
        if use_tracking:
            from htviewer.tracking.worker import TrackingWorker  # MediaPipe の読み込みは時間がかかる
            self.worker = TrackingWorker(cfg, self.shared, record_path)
            self.worker.start()

        self.mouse_eye = self.default_eye.copy()
        sm = cfg.get("tracking.smoothing") or {}
        self.blender = ViewpointBlender(float(sm.get("blend_s", 0.05)), float(sm.get("latency_s", 0.03)),
                                        float(sm.get("max_extrapolate_s", 0.1)), bool(sm.get("extrapolate_z", False)))
        self.blender.extrapolate = bool(cfg.get("tracking.predict", True))
        self._last_sample: tuple | None = None
        self.home_enabled = bool(cfg.get("tracking.home_on_start", True))
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="loader")
        self.pending: Future | None = None
        self.model_name = ""
        self.message = ""
        self.message_until = 0.0
        self.ruler_px: float | None = None
        self._drag: dict[int, tuple[float, float]] = {}
        self._start = time.perf_counter()
        self._in_frame = False
        self._install_callbacks()
        if cfg.get("display.fullscreen", False):
            self.window.toggle_fullscreen()

    # ---- ジオメトリ ----

    def _monitor_size(self) -> tuple[float, float]:
        m = self.window.monitor
        w, h, source = monitor_size_mm(self.cfg, m.name, m.res_px, m.reported_mm)
        log.info("モニタ: %s %dx%d px, %.1f x %.1f mm（%s）", m.name, *m.res_px, w, h, source)
        return w, h

    def _mm_per_px(self) -> float:
        return self.monitor_mm[0] / self.window.monitor.res_px[0]

    def screen_rect(self) -> tuple[ScreenRect, bool]:
        """(物理スクリーン, ウインドウがカメラのあるモニタ上にあるか)。"""
        m = self.window.monitor
        if self.window.is_fullscreen():
            pos, size = m.pos_px, m.res_px
        else:
            pos, size = self.window.client_rect_px()
        rect = window_rect_mm(pos, size, m.pos_px, m.res_px, self.monitor_mm)
        on_monitor = m.contains(pos[0] + size[0] / 2, pos[1] + size[1] / 2)
        return rect, on_monitor

    def current_eye(self, rect: ScreenRect, on_monitor: bool) -> np.ndarray:
        if not on_monitor:
            # カメラのあるモニタの外では、ウインドウの正面から見た通常の表示にする
            cx, cy = rect.center
            return np.array([cx, cy, self.default_eye[2]])
        if self.tracking_enabled and self.shared.camera_ok:
            # カメラは 30 fps 程度なので、描画のたびに外挿し、値が届いた瞬間も飛ばないようにする
            st = self.shared.get_eye()
            now = time.perf_counter()
            home, version = self.shared.get_home()
            offset = np.zeros(3)
            if self.home_enabled:
                if home is None:
                    # 正面の位置が決まるまでは、ウインドウの真正面から見た表示にしておく
                    cx, cy = rect.center
                    return np.array([cx, cy, self.default_eye[2]])
                # 起動時の目の位置を「ウインドウの真正面」とみなし、そこからの頭の動きだけを反映する
                offset = front_offset(rect, home)
            key = (st.timestamp, self.shared.eye_mode, version)
            if key != self._last_sample:
                self._last_sample = key
                self.blender.push(st.eye(self.shared.eye_mode) + offset, st.velocity_mm_s, st.timestamp, now)
            eye = self.blender.at(now)
        else:
            eye = self.mouse_eye.copy()
        return clamp_eye(eye, float(self.cfg.get("tracking.min_eye_z_mm", 150.0)))

    # ---- 入力 ----

    def _install_callbacks(self) -> None:
        h = self.window.handle
        glfw.set_drop_callback(h, lambda _w, paths: self.load([p.decode() if isinstance(p, bytes) else p for p in paths]))
        glfw.set_key_callback(h, self._on_key)
        glfw.set_mouse_button_callback(h, self._on_mouse_button)
        glfw.set_cursor_pos_callback(h, self._on_cursor)
        glfw.set_scroll_callback(h, self._on_scroll)

    def flash(self, text: str, seconds: float = 5.0) -> None:
        log.info("%s", text)
        self.message = text
        self.message_until = time.perf_counter() + seconds

    def _on_key(self, _w, key, _sc, action, mods) -> None:
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if self.ruler_px is not None:
            self._ruler_key(key, mods)
            return
        if action == glfw.REPEAT and key not in (glfw.KEY_UP, glfw.KEY_DOWN):
            return
        if key == glfw.KEY_ESCAPE:
            self.window.close()
        elif key == glfw.KEY_F11:
            self.window.toggle_fullscreen()
        elif key == glfw.KEY_R:
            self.view.model_yaw, self.view.model_scale = 0.0, 1.0
            self.view.model_depth_mm = float(self.cfg.get("mmd.model_depth_mm", 80.0))
            self.mouse_eye = self.default_eye.copy()
            self.flash("表示をリセットしました", 2)
        elif key == glfw.KEY_G:
            self.view.show_grid = not self.view.show_grid
            self.flash(f"ワイヤーフレーム {'ON' if self.view.show_grid else 'OFF'}", 2)
        elif key == glfw.KEY_B:
            self.view.show_room = not self.view.show_room
            self.flash(f"部屋の壁 {'ON' if self.view.show_room else 'OFF'}", 2)
        elif key == glfw.KEY_H:
            if self.home_enabled and self._tracking_active():
                self.shared.rehome.set()
                self.flash("今の目の位置を正面にします。そのまま画面を見ていてください", 3)
            else:
                self.flash("正面合わせはトラッキング中のみ使えます", 3)
        elif key == glfw.KEY_T:
            self.tracking_enabled = not self.tracking_enabled
            self.flash("トラッキング ON" if self.tracking_enabled else "トラッキング OFF（右ドラッグで視点移動）", 3)
        elif key == glfw.KEY_P:
            self.blender.extrapolate = not self.blender.extrapolate
            self.flash(f"遅延補償 {'ON' if self.blender.extrapolate else 'OFF'}", 2)
        elif key == glfw.KEY_E:
            mode = EYE_MODES[(EYE_MODES.index(self.shared.eye_mode) + 1) % len(EYE_MODES)]
            self.shared.eye_mode = mode
            self.flash(f"視点: {EYE_MODE_LABEL[mode]}", 2)
        elif key == glfw.KEY_K:
            self.ruler_px = 100.0 / self._mm_per_px()
        elif key in (glfw.KEY_UP, glfw.KEY_DOWN):
            step = 10.0 if key == glfw.KEY_UP else -10.0
            self.view.model_depth_mm = float(np.clip(self.view.model_depth_mm + step, -150, 600))
            self.flash(f"モデルの奥行き: {self.view.model_depth_mm:.0f} mm", 2)

    def _ruler_key(self, key, mods) -> None:
        step = 10.0 if mods & glfw.MOD_SHIFT else 1.0
        if key == glfw.KEY_LEFT:
            self.ruler_px = max(20.0, self.ruler_px - step)
        elif key == glfw.KEY_RIGHT:
            self.ruler_px += step
        elif key == glfw.KEY_ESCAPE:
            self.ruler_px = None
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            mm_per_px = 100.0 / self.ruler_px
            m = self.window.monitor
            w_mm, h_mm = mm_per_px * m.res_px[0], mm_per_px * m.res_px[1]
            self.cfg.save_user({"display": {"monitors": {m.name: {"width_mm": round(w_mm, 1), "height_mm": round(h_mm, 1)}}}})
            self.monitor_mm = (w_mm, h_mm)
            self.shared.geometry.width_mm, self.shared.geometry.height_mm = w_mm, h_mm
            self.ruler_px = None
            self.flash(f"画面サイズを保存しました: {w_mm:.1f} x {h_mm:.1f} mm（{math.hypot(w_mm, h_mm) / 25.4:.1f} インチ）")

    def _on_mouse_button(self, w, button, action, _mods) -> None:
        if action == glfw.PRESS:
            self._drag[button] = glfw.get_cursor_pos(w)
        else:
            self._drag.pop(button, None)

    def _on_cursor(self, _w, x, y) -> None:
        for button, (px, py) in list(self._drag.items()):
            dx, dy = x - px, y - py
            if button == glfw.MOUSE_BUTTON_LEFT:
                self.view.model_yaw += dx * 0.01
            elif button == glfw.MOUSE_BUTTON_RIGHT and not self._tracking_active():
                self.mouse_eye[0] += dx * self._mm_per_px() * 1.5
                self.mouse_eye[1] -= dy * self._mm_per_px() * 1.5
            self._drag[button] = (x, y)

    def _on_scroll(self, _w, _dx, dy) -> None:
        if glfw.MOUSE_BUTTON_RIGHT in self._drag and not self._tracking_active():
            self.mouse_eye[2] = float(np.clip(self.mouse_eye[2] - dy * 30, 150, 2000))
        else:
            self.view.model_scale = float(np.clip(self.view.model_scale * (1.1 ** dy), 0.1, 10))

    def _tracking_active(self) -> bool:
        return self.tracking_enabled and self.shared.camera_ok

    # ---- モデル読み込み ----

    def load(self, paths: list[str]) -> None:
        if self.pending is not None and not self.pending.done():
            self.flash("読み込み中です。完了してから次のファイルをドロップしてください。")
            return
        self.flash("読み込み中…", 60)
        self.pending = self.executor.submit(loader.load, paths, str(self.cfg.get("mmd.toon_dir", "")))

    def _poll_loading(self) -> None:
        if self.pending is None or not self.pending.done():
            return
        fut, self.pending = self.pending, None
        try:
            loaded = fut.result()
            self.renderer.set_model(loaded)
        except loader.LoadError as e:
            self.flash(str(e))
            return
        except Exception as e:
            log.exception("モデルの読み込みに失敗しました")
            self.flash(f"読み込みに失敗しました: {e}")
            return
        self.model_name = loaded.model.name or loaded.model.path.stem
        self.view.model_yaw, self.view.model_scale = 0.0, 1.0
        note = f"（テクスチャ欠落 {len(loaded.missing)} 件）" if loaded.missing else ""
        self.flash(f"読み込みました: {self.model_name}{note}")

    # ---- タイトル ----

    def _status(self, on_monitor: bool) -> str:
        if self.message and time.perf_counter() < self.message_until:
            return self.message
        if self.ruler_px is not None:
            return f"定規キャリブレーション: 線が 100 mm になるよう ←/→（Shift で大きく）、Enter で保存、Esc で中止（現在 {self.ruler_px:.0f} px）"
        if self.shared.error:
            return self.shared.error
        if not on_monitor:
            return "カメラのあるモニタにウインドウを戻してください"
        if not self.tracking_enabled or not self.shared.camera_ok:
            why = "カメラなし" if self.tracking_enabled else "トラッキング OFF"
            return f"マウス視点（{why}）: 右ドラッグで視点移動"
        st = self.shared.get_eye()
        if not st.tracked:
            return "顔を探しています"
        if self.home_enabled and self.shared.get_home()[0] is None:
            return "正面の位置を合わせています（画面を見ていてください）"
        return "追跡中"

    # ---- メインループ ----

    def draw_frame(self) -> tuple[int, int] | None:
        """1 フレーム描画する（swap はしない）。最小化中なら None。"""
        fb = self.window.framebuffer_size()
        if fb[0] == 0 or fb[1] == 0:
            return None
        rect, on_monitor = self.screen_rect()
        eye = self.current_eye(rect, on_monitor)
        self.renderer.render(rect, eye, fb, time.perf_counter() - self._start, self.view, self.ruler_px)
        name = self.model_name or "モデル（.pmx / .pmd）をドロップしてください"
        self.window.set_title(f"{TITLE} - {name} | {self._status(on_monitor)}")
        return fb

    def _on_refresh(self, _w) -> None:
        # ウインドウの枠をドラッグしている間はメインループが止まる（Windows の仕様）ので、
        # 再描画の要求が来たらその場で描き直し、引き伸ばされた古い画像が出ないようにする
        if self._in_frame:
            return
        self._in_frame = True
        try:
            if self.draw_frame() is not None:
                self.window.swap()
        finally:
            self._in_frame = False

    def run(self, snapshot: Path | None = None, exit_after: float | None = None) -> int:
        self._start = time.perf_counter()
        glfw.set_window_refresh_callback(self.window.handle, self._on_refresh)
        try:
            while not self.window.should_close() and not self.shared.quit.is_set():
                self.window.poll()
                self._poll_loading()
                self._in_frame = True
                fb = self.draw_frame()
                self._in_frame = False
                if fb is None:  # 最小化中
                    time.sleep(0.05)
                    continue
                t = time.perf_counter() - self._start
                if exit_after is not None and t >= exit_after and (self.pending is None or self.pending.done()):
                    self._poll_loading()
                    if snapshot is not None:
                        self._save_snapshot(snapshot, fb)
                    break
                self.window.swap()
        finally:
            self.shutdown()
        return 0

    def _save_snapshot(self, path: Path, fb: tuple[int, int]) -> None:
        from PIL import Image

        data = self.ctx.screen.read(viewport=(0, 0, *fb), components=3)
        Image.frombytes("RGB", fb, data).transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(path)
        log.info("スクリーンショットを保存しました: %s", path)

    def shutdown(self) -> None:
        self.shared.quit.set()
        if self.worker is not None:
            self.worker.join(timeout=3)
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.renderer.set_model(None)
        self.window.terminate()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="htviewer", description=__doc__)
    parser.add_argument("model", nargs="?", help="起動時に読み込むモデル（.pmx / .pmd / フォルダ / .zip）")
    parser.add_argument("--no-tracking", action="store_true", help="カメラを使わずマウス視点で起動する")
    parser.add_argument("--snapshot", type=Path, help="（確認用）終了時に 3D ウインドウの画像を保存する")
    parser.add_argument("--exit-after", type=float, help="（確認用）指定秒数後に終了する")
    parser.add_argument("--record", type=Path, help="（調整用）トラッキングの測定値を CSV に記録する")
    parser.add_argument("--eye", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="（確認用）マウス視点の初期位置 [mm]")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        stream=sys.stderr)
    cfg = load_config()
    app = App(cfg, use_tracking=not args.no_tracking, record_path=args.record)
    if args.eye:
        app.mouse_eye = np.array(args.eye, dtype=np.float64)
    if args.model:
        app.load([args.model])
    return app.run(args.snapshot, args.exit_after)
