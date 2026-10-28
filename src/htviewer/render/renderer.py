"""3D シーン全体の描画。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import moderngl
import numpy as np

from htviewer import mathutil as mu
from htviewer.mmd.loader import LoadedModel
from htviewer.render import room
from htviewer.render.mmd_renderer import GpuModel
from htviewer.render.projection import ScreenRect, off_axis

SHADER_DIR = Path(__file__).parent / "shaders"
LIGHT_COLOR = (0.6, 0.6, 0.6)   # MMD の既定の照明色（154/255）
MMD_UNIT_MM = 80.0


@dataclass
class ViewParams:
    show_room: bool = True          # 部屋の壁・床
    show_grid: bool = True          # 壁・床のワイヤーフレーム（グリッド線）
    model_yaw: float = 0.0          # ラジアン
    model_scale: float = 1.0        # 自動スケールに対する倍率
    model_depth_mm: float = 80.0    # 画面からモデルの奥行き中心までの距離（奥が正）


def _program(ctx: moderngl.Context, name: str) -> moderngl.Program:
    return ctx.program(
        vertex_shader=(SHADER_DIR / f"{name}.vert.glsl").read_text(encoding="utf-8"),
        fragment_shader=(SHADER_DIR / f"{name}.frag.glsl").read_text(encoding="utf-8"),
    )


def _set(prog: moderngl.Program, name: str, value) -> None:
    """シェーダ内で使われず最適化で消えた uniform は無視する。"""
    if name in prog:
        prog[name].value = value


def _set_mat(prog: moderngl.Program, name: str, m: np.ndarray) -> None:
    if name in prog:
        prog[name].write(mu.gl_bytes(m))


class Renderer:
    def __init__(self, ctx: moderngl.Context, cfg):
        self.ctx = ctx
        self.cfg = cfg
        self.basic = _program(ctx, "basic")
        self.shadow = _program(ctx, "shadow")
        self.mmd = _program(ctx, "mmd")
        self.edge = _program(ctx, "edge")
        for i, name in enumerate(("u_tex", "u_sphere", "u_toon")):
            self.mmd[name].value = i
        _set(self.basic, "u_tint", (1.0, 1.0, 1.0))

        self.cube_vbo = ctx.buffer(room.build_cube().tobytes())
        self.cube_vao = ctx.vertex_array(self.basic, [(self.cube_vbo, "3f 3f 3f", "in_pos", "in_normal", "in_color")])
        self._room_rect: ScreenRect | None = None
        self._room_key = None
        self.room_tri_vbo = self.room_line_vbo = None
        self.room_tri_vao = self.room_line_vao = None
        self.shadow_vbo = ctx.buffer(reserve=6 * 5 * 4 * 16, dynamic=True)
        self.shadow_vao = ctx.vertex_array(self.shadow, [(self.shadow_vbo, "3f 2f", "in_pos", "in_uv")])
        self.overlay_vbo = ctx.buffer(reserve=6 * 9 * 4 * 256, dynamic=True)
        self.overlay_vao = ctx.vertex_array(self.basic, [(self.overlay_vbo, "3f 3f 3f", "in_pos", "in_normal", "in_color")])
        self.model: GpuModel | None = None

        ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.front_face = "ccw"
        ctx.cull_face = "back"

    # ---- モデル ----

    def set_model(self, loaded: LoadedModel | None) -> GpuModel | None:
        new = GpuModel(self.ctx, self.mmd, self.edge, loaded) if loaded is not None else None
        if self.model is not None:
            self.model.release()
        self.model = new
        return new

    def model_matrix(self, rect: ScreenRect, vp: ViewParams) -> np.ndarray:
        m = self.model
        assert m is not None
        if self.cfg.get("mmd.real_scale", False):
            s = MMD_UNIT_MM * vp.model_scale
        else:
            s = rect.height * float(self.cfg.get("mmd.model_height_ratio", 0.85)) * vp.model_scale / max(m.height, 1e-6)
        c = (m.bbox_min + m.bbox_max) / 2
        cx, _ = rect.center
        return (mu.translate(cx, rect.y_b - m.bbox_min[1] * s, -vp.model_depth_mm)
                @ mu.rotate_y(vp.model_yaw) @ mu.scale(s) @ mu.translate(-c[0], 0.0, -c[2]))

    # ---- 部屋 ----

    def _update_room(self, rect: ScreenRect) -> None:
        depth = float(self.cfg.get("render.room_depth_mm", 300.0))
        grid = float(self.cfg.get("render.grid_mm", 50.0))
        key = (round(rect.x_l, 2), round(rect.x_r, 2), round(rect.y_b, 2), round(rect.y_t, 2), depth, grid)
        if key == self._room_key:
            return
        self._room_key = key
        tris, lines = room.build_room(rect, depth, grid)
        for obj in (self.room_tri_vao, self.room_line_vao, self.room_tri_vbo, self.room_line_vbo):
            if obj is not None:
                obj.release()
        self.room_tri_vbo = self.ctx.buffer(tris.tobytes())
        self.room_line_vbo = self.ctx.buffer(lines.tobytes())
        fmt = ("3f 3f 3f", "in_pos", "in_normal", "in_color")
        self.room_tri_vao = self.ctx.vertex_array(self.basic, [(self.room_tri_vbo, *fmt)])
        self.room_line_vao = self.ctx.vertex_array(self.basic, [(self.room_line_vbo, *fmt)])

    # ---- 描画 ----

    def render(self, rect: ScreenRect, eye: np.ndarray, fb_size: tuple[int, int], t: float,
               vp: ViewParams, ruler_px: float | None = None) -> None:
        ctx = self.ctx
        cfg = self.cfg
        bg = tuple(cfg.get("render.background", [0.12, 0.12, 0.14]))
        ctx.viewport = (0, 0, *fb_size)
        ctx.clear(*bg, 1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        proj, view = off_axis(rect, eye, float(cfg.get("render.near_mm", 10.0)), float(cfg.get("render.far_mm", 5000.0)))
        light = tuple(mu.normalize(cfg.get("render.light_dir", [-0.5, 0.7, 0.6])))
        room_depth = float(cfg.get("render.room_depth_mm", 300.0))
        fog = float(cfg.get("render.fog", 0.3))
        common = {
            "u_bg": bg, "u_fog": fog, "u_fog_depth": room_depth * 1.5, "u_light_dir": light,
        }
        for prog in (self.basic, self.mmd, self.edge, self.shadow):
            _set_mat(prog, "u_proj", proj)
            _set_mat(prog, "u_view", view)
            for k, v in common.items():
                _set(prog, k, v)

        if vp.show_room or vp.show_grid:
            self._update_room(rect)
            ctx.disable(moderngl.CULL_FACE)
            _set_mat(self.basic, "u_model", mu.identity())
            _set(self.basic, "u_alpha", 1.0)
            if vp.show_room:
                _set(self.basic, "u_lit", 1.0)
                self.room_tri_vao.render(moderngl.TRIANGLES)
            if vp.show_grid:
                _set(self.basic, "u_lit", 0.0)
                self.room_line_vao.render(moderngl.LINES)
            ctx.enable(moderngl.CULL_FACE)

        shadows: list[tuple[float, float, float, float]] = []   # (x, z, 半径, 濃さ)
        if self.model is not None:
            M = self.model_matrix(rect, vp)
            m = self.model
            s = float(np.linalg.norm(M[:3, 0]))
            ext = (m.bbox_max - m.bbox_min) * s
            shadows.append((rect.center[0], -vp.model_depth_mm, 0.45 * max(ext[0], ext[2]), 0.45))
            self._draw_shadows(rect, shadows)
            _set_mat(self.mmd, "u_model", M)
            _set(self.mmd, "u_light_color", LIGHT_COLOR)
            _set(self.mmd, "u_eye", tuple(float(v) for v in eye))
            m.draw(self.mmd)
            _set_mat(self.edge, "u_model", M)
            _set(self.edge, "u_viewport", (float(fb_size[0]), float(fb_size[1])))
            m.draw_edges(self.edge, float(cfg.get("render.edge_px", 1.5)))
        else:
            cubes = room.demo_cubes(rect, t)
            for pos, size, _ in cubes:
                height = pos[1] - size / 2 - rect.y_b
                shadows.append((pos[0], pos[2], size * 0.75, 0.35 / (1 + height / rect.height * 3)))
            self._draw_shadows(rect, shadows)
            _set(self.basic, "u_lit", 1.0)
            _set(self.basic, "u_alpha", 1.0)
            for i, (pos, size, color) in enumerate(cubes):
                M = mu.translate(*pos) @ mu.rotate_y(t * 0.4 + i) @ mu.rotate_x(0.35) @ mu.scale(size)
                _set_mat(self.basic, "u_model", M)
                self._draw_cube(color)

        if ruler_px is not None:
            self._draw_ruler(fb_size, ruler_px)

    def _draw_cube(self, color) -> None:
        _set(self.basic, "u_tint", tuple(color))
        self.cube_vao.render(moderngl.TRIANGLES)
        _set(self.basic, "u_tint", (1.0, 1.0, 1.0))

    def _draw_shadows(self, rect: ScreenRect, shadows) -> None:
        if not shadows:
            return
        y = rect.y_b + 0.8
        verts = []
        for x, z, r, k in shadows[:16]:
            a, b, c, d = (x - r, y, z - r, -1, -1), (x + r, y, z - r, 1, -1), (x + r, y, z + r, 1, 1), (x - r, y, z + r, -1, 1)
            verts += [a, b, c, a, c, d]
        self.shadow_vbo.write(np.array(verts, np.float32).tobytes())
        self.ctx.depth_mask = False
        self.ctx.disable(moderngl.CULL_FACE)
        # 影ごとに濃さが違うので 1 枚ずつ描く
        for i, (_, _, _, k) in enumerate(shadows[:16]):
            self.shadow["u_strength"].value = float(k)
            self.shadow_vao.render(moderngl.TRIANGLES, vertices=6, first=6 * i)
        self.ctx.enable(moderngl.CULL_FACE)
        self.ctx.depth_mask = True

    def _draw_ruler(self, fb_size: tuple[int, int], length_px: float) -> None:
        """定規キャリブレーション用: 画面中央に「100 mm のつもり」の線と 10 mm ごとの目盛り。"""
        w, h = fb_size
        cx, cy = w / 2, h / 2
        x0, x1 = cx - length_px / 2, cx + length_px / 2
        color = (1.0, 0.85, 0.2)
        quads = [(x0, cy - 1, x1, cy + 1)]
        for k in range(11):
            x = x0 + length_px * k / 10
            tick = 18 if k in (0, 5, 10) else 9
            quads.append((x - 1, cy, x + 1, cy + tick))
        verts = []
        for a, b, c, d in quads:
            p = [(a, b), (c, b), (c, d), (a, b), (c, d), (a, d)]
            verts += [(px, py, 0, 0, 0, 1, *color) for px, py in p]
        self.overlay_vbo.write(np.array(verts, np.float32).tobytes())
        ctx = self.ctx
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        _set_mat(self.basic, "u_proj", mu.ortho(0, w, 0, h))
        _set_mat(self.basic, "u_view", mu.identity())
        _set_mat(self.basic, "u_model", mu.identity())
        _set(self.basic, "u_lit", 0.0)
        _set(self.basic, "u_alpha", 1.0)
        _set(self.basic, "u_fog", 0.0)
        self.overlay_vao.render(moderngl.TRIANGLES, vertices=len(verts))
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
