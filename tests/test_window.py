import glfw
import pytest

from htviewer.config import Config
from htviewer.render.window import Window


@pytest.fixture
def window():
    cfg = Config({"display": {"monitor": "primary", "window_size": [640, 480]},
                  "render": {"msaa": 0, "vsync": False}}, {}, None)
    try:
        w = Window(cfg)
    except RuntimeError as e:
        pytest.skip(f"ウインドウを作れない環境です: {e}")
    yield w
    w.terminate()


def test_windowed_is_not_fullscreen(window):
    # glfw.get_window_monitor() はウインドウ表示でも None ではなく空のポインタを返す（過去のバグ）
    assert not window.is_fullscreen()


def test_client_rect_matches_framebuffer(window):
    glfw.set_window_size(window.handle, 800, 500)
    glfw.poll_events()
    _, size = window.client_rect_px()
    assert size == (800, 500)
    assert window.framebuffer_size() == size
