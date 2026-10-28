"""GLFW ウインドウ、モニタ情報、入力の受け渡し。"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import glfw

log = logging.getLogger(__name__)

TITLE = "Head-Tracked MMD Viewer"


@dataclass(frozen=True)
class MonitorInfo:
    handle: object
    name: str
    pos_px: tuple[int, int]
    res_px: tuple[int, int]
    reported_mm: tuple[int, int]
    refresh: int

    def contains(self, x: float, y: float) -> bool:
        return (self.pos_px[0] <= x < self.pos_px[0] + self.res_px[0]
                and self.pos_px[1] <= y < self.pos_px[1] + self.res_px[1])


def _name(raw) -> str:
    return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)


def monitor_info(m) -> MonitorInfo:
    mode = glfw.get_video_mode(m)
    return MonitorInfo(m, _name(glfw.get_monitor_name(m)), tuple(glfw.get_monitor_pos(m)),
                       (mode.size.width, mode.size.height), tuple(glfw.get_monitor_physical_size(m)),
                       mode.refresh_rate)


def find_monitor(spec) -> MonitorInfo:
    """設定値 display.monitor（"primary"、番号、名前の一部）からモニタを選ぶ。"""
    monitors = [monitor_info(m) for m in glfw.get_monitors()]
    primary = monitor_info(glfw.get_primary_monitor())
    if isinstance(spec, int) and 0 <= spec < len(monitors):
        return monitors[spec]
    if isinstance(spec, str) and spec != "primary":
        for mi in monitors:
            if spec.lower() in mi.name.lower():
                return mi
        log.warning("モニタ %r が見つかりません。プライマリモニタを使います。", spec)
    return primary


class Window:
    def __init__(self, cfg):
        if not glfw.init():
            raise RuntimeError("GLFW を初期化できませんでした")
        self.cfg = cfg
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.SAMPLES, int(cfg.get("render.msaa", 4)))
        glfw.window_hint(glfw.VISIBLE, False)

        self.monitor = find_monitor(cfg.get("display.monitor", "primary"))
        w, h = cfg.get("display.window_size", [1280, 900])
        w, h = min(w, self.monitor.res_px[0] - 40), min(h, self.monitor.res_px[1] - 80)
        self.handle = glfw.create_window(w, h, TITLE, None, None)
        if not self.handle:
            glfw.terminate()
            raise RuntimeError("OpenGL 3.3 のウインドウを作成できませんでした（GPU ドライバを確認してください）")
        mx, my = self.monitor.pos_px
        glfw.set_window_pos(self.handle, mx + (self.monitor.res_px[0] - w) // 2,
                            my + (self.monitor.res_px[1] - h) // 2)
        glfw.make_context_current(self.handle)
        glfw.swap_interval(1 if cfg.get("render.vsync", True) else 0)
        glfw.show_window(self.handle)
        self._windowed_rect: tuple[int, int, int, int] | None = None
        self._title = ""

    # ---- 状態 ----

    def client_rect_px(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """描画領域の (左上の位置, 大きさ)。Windows ではスクリーン座標 = 実ピクセル。"""
        return tuple(glfw.get_window_pos(self.handle)), tuple(glfw.get_window_size(self.handle))

    def framebuffer_size(self) -> tuple[int, int]:
        return tuple(glfw.get_framebuffer_size(self.handle))

    def should_close(self) -> bool:
        return glfw.window_should_close(self.handle)

    def close(self) -> None:
        glfw.set_window_should_close(self.handle, True)

    def set_title(self, text: str) -> None:
        if text != self._title:
            self._title = text
            glfw.set_window_title(self.handle, text)

    def refresh_monitor(self) -> None:
        self.monitor = find_monitor(self.cfg.get("display.monitor", "primary"))

    def is_fullscreen(self) -> bool:
        # ウインドウ表示のときは None ではなく空のポインタが返るので、真偽値で判定する
        return bool(glfw.get_window_monitor(self.handle))

    def toggle_fullscreen(self) -> None:
        if self.is_fullscreen():
            x, y, w, h = self._windowed_rect or (100, 100, 1280, 800)
            glfw.set_window_monitor(self.handle, None, x, y, w, h, 0)
        else:
            (x, y), (w, h) = self.client_rect_px()
            self._windowed_rect = (x, y, w, h)
            m = self.monitor
            glfw.set_window_monitor(self.handle, m.handle, 0, 0, m.res_px[0], m.res_px[1], m.refresh)

    # ---- ループ ----

    def poll(self) -> None:
        glfw.poll_events()

    def swap(self) -> None:
        glfw.swap_buffers(self.handle)

    def terminate(self) -> None:
        glfw.destroy_window(self.handle)
        glfw.terminate()
