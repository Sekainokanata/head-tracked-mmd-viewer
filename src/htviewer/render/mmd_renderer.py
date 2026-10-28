"""MMD モデルの GPU 資源と描画。"""

from __future__ import annotations

import moderngl
import numpy as np
from PIL import Image

from htviewer.mmd.loader import LoadedModel
from htviewer.mmd.model import MmdModel

_SPHERE_MODE = {"none": 0, "mul": 1, "add": 2}


def _texture(ctx: moderngl.Context, img: Image.Image, repeat: bool = True) -> moderngl.Texture:
    # 画像の上端を v = 0 として転送する（MMD の UV は左上原点なので反転不要）
    tex = ctx.texture(img.size, 4, img.tobytes())
    tex.repeat_x = tex.repeat_y = repeat
    if repeat:
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.anisotropy = 8.0
    else:
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    return tex


class GpuModel:
    def __init__(self, ctx: moderngl.Context, prog: moderngl.Program, edge_prog: moderngl.Program,
                 loaded: LoadedModel):
        self.model: MmdModel = loaded.model
        m = self.model
        self.ctx = ctx
        main = np.concatenate([m.vertices, m.edge_scale[:, None]], axis=1).astype(np.float32)
        self.vbo = ctx.buffer(main.tobytes())
        # スキニング用（M7 で使用）。ボーン番号とウェイトは初期版から GPU に置いておく
        self.skin_vbo = ctx.buffer(np.concatenate(
            [m.bone_indices.astype(np.float32), m.bone_weights], axis=1).astype(np.float32).tobytes())
        self.ibo = ctx.buffer(m.indices.astype(np.uint32).tobytes())
        self.vao = ctx.vertex_array(
            prog, [(self.vbo, "3f 3f 2f 4x", "in_pos", "in_normal", "in_uv")], self.ibo, 4)
        self.edge_vao = ctx.vertex_array(
            edge_prog, [(self.vbo, "3f 3f 8x 1f", "in_pos", "in_normal", "in_edge")], self.ibo, 4)

        self.textures = {i: _texture(ctx, img) for i, img in loaded.images.items()}
        toon_cache: dict[int, moderngl.Texture] = {}
        self.toons: dict[int, moderngl.Texture] = {}
        for mi, img in loaded.toons.items():
            key = id(img)
            if key not in toon_cache:
                toon_cache[key] = _texture(ctx, img, repeat=False)
            self.toons[mi] = toon_cache[key]
        self._owned = list(self.textures.values()) + list(toon_cache.values())
        self.white = _texture(ctx, Image.new("RGBA", (1, 1), (255, 255, 255, 255)), repeat=False)

        bmin, bmax = m.bbox_min, m.bbox_max
        self.bbox_min, self.bbox_max = bmin.astype(np.float64), bmax.astype(np.float64)
        self.has_edges = any(mat.draw_edge and mat.edge_size > 0 for mat in m.materials)

    @property
    def height(self) -> float:
        return float(self.bbox_max[1] - self.bbox_min[1])

    def release(self) -> None:
        for obj in [self.vao, self.edge_vao, self.vbo, self.skin_vbo, self.ibo, self.white, *self._owned]:
            obj.release()

    def draw(self, prog: moderngl.Program) -> None:
        ctx = self.ctx
        for mi, mat in enumerate(self.model.materials):
            if mat.index_count == 0 or mat.diffuse[3] < 0.001:
                continue  # アルファ 0 の材質は MMD でも非表示
            if mat.double_sided:
                ctx.disable(moderngl.CULL_FACE)
            else:
                ctx.enable(moderngl.CULL_FACE)
                ctx.cull_face = "back"
            prog["u_diffuse"].value = tuple(mat.diffuse)
            prog["u_ambient"].value = tuple(mat.ambient)
            prog["u_specular"].value = tuple(mat.specular)
            prog["u_spec_power"].value = float(mat.specular_power)

            tex = self.textures.get(mat.texture) if mat.texture is not None else None
            (tex or self.white).use(0)
            prog["u_use_tex"].value = 1 if tex is not None else 0
            sph = self.textures.get(mat.sphere) if mat.sphere is not None else None
            (sph or self.white).use(1)
            prog["u_sphere_mode"].value = _SPHERE_MODE[mat.sphere_mode] if sph is not None else 0
            self.toons.get(mi, self.white).use(2)
            self.vao.render(moderngl.TRIANGLES, vertices=mat.index_count, first=mat.index_offset)
        ctx.enable(moderngl.CULL_FACE)
        ctx.cull_face = "back"

    def draw_edges(self, prog: moderngl.Program, edge_px: float) -> None:
        if not self.has_edges:
            return
        ctx = self.ctx
        ctx.enable(moderngl.CULL_FACE)
        ctx.cull_face = "front"  # 押し出した裏面だけを描く
        for mat in self.model.materials:
            if not mat.draw_edge or mat.edge_size <= 0 or mat.index_count == 0 or mat.diffuse[3] < 0.001:
                continue
            prog["u_edge_color"].value = tuple(mat.edge_color)
            prog["u_edge_px"].value = edge_px * mat.edge_size
            self.edge_vao.render(moderngl.TRIANGLES, vertices=mat.index_count, first=mat.index_offset)
        ctx.cull_face = "back"
