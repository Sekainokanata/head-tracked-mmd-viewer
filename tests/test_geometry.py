import math

import numpy as np
import pytest

from htviewer.config import Config, dump_toml
from htviewer.render.projection import ScreenRect, front_offset, monitor_size_mm, off_axis, window_rect_mm
from htviewer.tracking.estimator import CameraModel, camera_position, estimate
from htviewer.tracking.filters import EyeSmoother, HomePosition, MotionStats, OneEuroFilter, ViewpointBlender
from htviewer.tracking.landmarker import FaceObservation

import tomllib


def _ndc(proj, view, p):
    c = proj @ view @ np.array([*p, 1.0])
    return c[:3] / c[3]


# ---- 投影 ----

def test_centered_eye_gives_symmetric_frustum():
    rect = ScreenRect(-300, 300, -170, 170)
    proj, _ = off_axis(rect, np.array([0, 0, 600.0]), 10, 5000)
    assert proj[0, 2] == pytest.approx(0)
    assert proj[1, 2] == pytest.approx(0)


@pytest.mark.parametrize("eye", [(0, 0, 600), (250, -80, 450), (-400, 200, 900)])
def test_screen_corners_map_to_ndc_corners(eye):
    rect = ScreenRect(-300, 250, -170, 120)
    proj, view = off_axis(rect, np.array(eye, float), 10, 5000)
    for (x, y), expect in [((rect.x_l, rect.y_b), (-1, -1)), ((rect.x_r, rect.y_t), (1, 1)),
                           ((rect.x_l, rect.y_t), (-1, 1)), ((rect.x_r, rect.y_b), (1, -1))]:
        n = _ndc(proj, view, (x, y, 0))
        assert n[:2] == pytest.approx(expect, abs=1e-9)


def test_point_on_screen_plane_does_not_move_with_eye():
    """z = 0 にある点は、目をどこに動かしても画面上の同じ位置に見える（窓に貼りついている）。"""
    rect = ScreenRect(-300, 300, -170, 170)
    p = (120, -40, 0)
    a = _ndc(*off_axis(rect, np.array([0, 0, 600.0]), 10, 5000), p)
    b = _ndc(*off_axis(rect, np.array([200, 100, 500.0]), 10, 5000), p)
    assert a[:2] == pytest.approx(b[:2])


def test_point_behind_screen_moves_with_eye():
    """画面の奥にある点は、目を右へ動かすと画面上で右へ動く（運動視差）。"""
    rect = ScreenRect(-300, 300, -170, 170)
    p = (0, 0, -200)
    a = _ndc(*off_axis(rect, np.array([0, 0, 600.0]), 10, 5000), p)
    b = _ndc(*off_axis(rect, np.array([100, 0, 600.0]), 10, 5000), p)
    assert b[0] > a[0]


def test_window_rect_mm():
    mon_mm = (597.7, 336.2)
    r = window_rect_mm((0, 0), (2560, 1440), (0, 0), (2560, 1440), mon_mm)
    assert (r.x_l, r.x_r, r.y_b, r.y_t) == pytest.approx((-298.85, 298.85, -168.1, 168.1))
    r = window_rect_mm((2560 + 1920, 720), (640, 720), (2560, 0), (2560, 1440), mon_mm)
    assert r.x_l == pytest.approx(298.85 / 2) and r.y_t == pytest.approx(0)


def test_monitor_size_priority():
    cfg = Config({"display": {"diagonal_inch": 27.0}}, {}, None)
    w, h, src = monitor_size_mm(cfg, "M", (2560, 1440), (600, 340))
    assert src == "diagonal" and w == pytest.approx(597.7, abs=0.1) and h == pytest.approx(336.2, abs=0.1)
    cfg = Config({"display": {"diagonal_inch": 27.0, "monitors": {"M": {"width_mm": 500.0, "height_mm": 280.0}}}}, {}, None)
    assert monitor_size_mm(cfg, "M", (2560, 1440), None) == (500.0, 280.0, "ruler")
    cfg = Config({"display": {}}, {}, None)
    assert monitor_size_mm(cfg, "M", (1920, 1080), (531, 299))[2] == "reported"


# ---- 視点推定 ----

def _cam(pitch=0.0):
    return CameraModel(1280, 720, 72.0, camera_position(336.2, [0, 25, 10]), pitch)


@pytest.mark.parametrize("pitch", [0.0, 12.0])
def test_pixel_world_roundtrip(pitch):
    cam = _cam(pitch)
    p = np.array([40.0, 60.0, 620.0])
    u, v, d = cam.world_to_pixel(p)
    assert cam.pixel_to_world(u, v, d) == pytest.approx(p)


def test_estimate_recovers_eye_positions():
    cam = _cam(8.0)
    left, right = np.array([-31.5 + 50, 20.0, 600.0]), np.array([31.5 + 50, 20.0, 600.0])
    # 2 つの目を画像に投影してから、推定で元に戻す（目は同じ奥行きにあるとみなす）
    pl, pr = cam.world_to_pixel(left), cam.world_to_pixel(right)
    assert pl[2] == pytest.approx(pr[2])
    iris = np.array([pl[:2], pr[:2]])
    iris = iris[np.argsort(iris[:, 0])]
    obs = FaceObservation(np.zeros((478, 2)), iris, np.array([17.0, 17.0]), iris, 0.0, (1280, 720))
    m = estimate(obs, cam, 63.0, 11.7, 1.0)
    assert m.left_mm == pytest.approx(left, abs=0.5)
    assert m.right_mm == pytest.approx(right, abs=0.5)
    # 画像上で x が小さい目（ユーザーの右目）がワールドでは右にある
    assert cam.world_to_pixel(right)[0] < cam.world_to_pixel(left)[0]


def test_estimate_yaw_correction_and_depth_scale():
    cam = _cam()
    eyes = np.array([[600.0, 360], [680, 360]])
    obs = FaceObservation(np.zeros((478, 2)), eyes, np.array([16.0, 16.0]), eyes, 0.0, (1280, 720))
    base = estimate(obs, cam, 63.0, 11.7, 1.0)
    narrow = np.array([[620.0, 360], [660, 360]])
    turned = FaceObservation(obs.landmarks_px, narrow, obs.iris_diam_px, narrow, math.radians(60), (1280, 720))
    assert estimate(turned, cam, 63.0, 11.7, 1.0).distance_mm == pytest.approx(base.distance_mm)
    # 平滑化した首振り角を渡すと、そちらが使われる
    assert estimate(turned, cam, 63.0, 11.7, 1.0, yaw_rad=0.0).distance_mm == pytest.approx(base.distance_mm * 2)
    scaled = estimate(obs, cam, 63.0, 11.7, 1.1)
    assert scaled.distance_mm == pytest.approx(base.distance_mm * 1.1)
    assert scaled.raw_distance_mm == pytest.approx(base.raw_distance_mm)


# ---- フィルタ ----

def test_one_euro_reduces_noise():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(1.0, 0.01, 1.0)
    out = [f(np.array([600.0 + rng.normal(0, 3)]), i / 30) for i in range(300)]
    assert np.std(np.array(out[100:])) < 1.5  # 元のノイズは 3 mm


def test_one_euro_follows_steps():
    f = OneEuroFilter(1.0, 0.01, 1.0)
    for i in range(30):
        f(np.array([0.0]), i / 30)
    for i in range(30, 60):
        y = f(np.array([100.0]), i / 30)
    assert y[0] > 90


def test_smoother_lost_hold_then_return_then_reacquire():
    default = np.zeros(6)
    s = EyeSmoother(default, 1.0, 0.01, 1.0, hold_s=0.5, return_s=1.0, reacquire_s=0.2)
    target = np.full(6, 100.0)
    for i in range(60):
        out, _, conf = s.update(i / 30, target)
    assert out == pytest.approx(target, abs=2) and conf == 1.0
    out, _, _ = s.update(60 / 30 + 0.3, None)          # 保持中
    assert out == pytest.approx(target, abs=2)
    out, _, _ = s.update(60 / 30 + 2.0, None)          # 既定位置へ戻りきった
    assert out == pytest.approx(default)
    out, _, _ = s.update(60 / 30 + 2.05, target)       # 再検出直後は急に飛ばない
    assert np.all(out < 50)
    out, _, _ = s.update(60 / 30 + 2.5, target)
    assert out == pytest.approx(target, abs=2)


def test_one_euro_per_axis_parameters():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(np.array([2.0, 0.3]), np.array([0.0, 0.0]), 1.0)
    out = np.array([f(np.array([0.0, 0.0]) + rng.normal(0, 3, 2), i / 30) for i in range(300)])
    sd = out[100:].std(axis=0)
    assert sd[1] < sd[0] / 2   # min_cutoff を小さくした要素ほど強く平滑化される


def test_blender_has_no_jump_when_sample_arrives():
    b = ViewpointBlender(blend_s=0.05, latency_s=0.0, max_extrapolate_s=0.1)
    b.push(np.array([0.0, 0, 600]), np.zeros(3), 0.0, 0.0)
    before = b.at(0.033)
    b.push(np.array([10.0, 0, 600]), np.zeros(3), 0.033, 0.033)   # 10 mm 先の値が届く
    assert b.at(0.033) == pytest.approx(before)                    # 届いた瞬間は動かない
    assert b.at(0.033 + 0.3)[0] == pytest.approx(10.0, abs=0.05)   # しばらくすると追いつく


def test_blender_extrapolates_between_samples():
    b = ViewpointBlender(blend_s=0.0, latency_s=0.02, max_extrapolate_s=0.1)
    b.push(np.array([0.0, 0, 600]), np.array([100.0, 0, 0]), 1.0, 1.0)
    assert b.at(1.01)[0] == pytest.approx(100 * 0.03)              # 経過 10 ms ＋ 先読み 20 ms
    assert b.at(2.0)[0] == pytest.approx(100 * 0.1)                # 外挿は上限で止まる
    b.extrapolate = False
    assert b.at(1.01)[0] == pytest.approx(0.0)


def test_blender_does_not_extrapolate_depth_by_default():
    b = ViewpointBlender(blend_s=0.0, latency_s=0.02, max_extrapolate_s=0.1)
    b.push(np.array([0.0, 0, 600]), np.array([100.0, 100.0, 100.0]), 1.0, 1.0)
    assert b.at(1.01) == pytest.approx([3.0, 3.0, 600.0])
    b = ViewpointBlender(blend_s=0.0, latency_s=0.02, max_extrapolate_s=0.1, extrapolate_z=True)
    b.push(np.array([0.0, 0, 600]), np.array([100.0, 100.0, 100.0]), 1.0, 1.0)
    assert b.at(1.01)[2] == pytest.approx(603.0)


def test_motion_stats():
    s = MotionStats(1.0)
    rng = np.random.default_rng(0)
    for i in range(60):
        t = i / 30
        s.add(t, np.array([50 * t + rng.normal(0, 1), 0, 600 + rng.normal(0, 4)]))   # ゆっくり動きながら揺れる
    jxy, jz = s.jitter()
    assert 0.5 < jxy < 1.5 and 2.5 < jz < 6
    assert s.update_hz(59 / 30) == pytest.approx(30, abs=1.5)


def test_home_position_averages_first_samples():
    h = HomePosition(3)
    assert h.add(np.array([0.0, 0, 600])) is None
    assert h.add(np.array([2.0, 0, 600])) is None
    assert h.add(np.array([4.0, 0, 600])) == pytest.approx([2.0, 0, 600])
    assert h.ready and h.add(np.array([100.0, 0, 600])) is None   # 決まった後は変わらない
    h.reset()
    assert not h.ready


def test_front_offset_puts_home_in_front_of_window():
    rect = ScreenRect(-100, 300, -50, 150)          # 中心 (100, 50)
    home = np.array([-40.0, 260.0, 650.0])          # 起動時の目（左上の高い位置）
    off = front_offset(rect, home)
    assert home + off == pytest.approx([100.0, 50.0, 650.0])   # 正面に来る。奥行きはそのまま
    moved = home + np.array([30.0, -10.0, 20.0])    # そこから頭を動かした分はそのまま反映される
    assert moved + off == pytest.approx([130.0, 40.0, 670.0])


# ---- 設定 ----

def test_dump_toml_roundtrip():
    data = {"tracking": {"depth_scale": 1.05}, "display": {"monitors": {"Generic PnP Monitor": {"width_mm": 597.7, "height_mm": 336.2}}},
            "a": {"s": 'q"\\', "b": True, "l": [1, 2.5]}}
    assert tomllib.loads(dump_toml(data)) == data
