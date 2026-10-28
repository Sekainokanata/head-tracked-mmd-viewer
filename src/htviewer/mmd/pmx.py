"""PMX 2.0 / 2.1 パーサ。"""

from __future__ import annotations

import logging
import struct
from pathlib import Path

import numpy as np

from htviewer.mmd.model import (
    MmdBone, MmdIK, MmdIKLink, MmdJoint, MmdMaterial, MmdModel, MmdMorph, MmdRigidBody,
    ToonRef, flip_z, reverse_winding,
)
from htviewer.mmd.reader import ParseError, Reader

log = logging.getLogger(__name__)

_SPHERE_MODES = {0: "none", 1: "mul", 2: "add", 3: "none"}  # 3 = サブテクスチャ（未対応）
_MORPH_KINDS = {0: "group", 1: "vertex", 2: "bone", 3: "uv", 4: "uv1", 5: "uv2", 6: "uv3", 7: "uv4",
                8: "material", 9: "flip", 10: "impulse"}
_IDX = {1: "b", 2: "h", 4: "i"}
_VIDX = {1: "B", 2: "H", 4: "i"}


class _Pmx(Reader):
    def __init__(self, data: bytes):
        super().__init__(data)
        if self.bytes(4) != b"PMX ":
            raise ParseError("PMX ファイルではありません")
        self.version = self.f32()
        n = self.u8()
        g = list(self.bytes(n))
        if len(g) < 8:
            raise ParseError("PMX ヘッダが不正です")
        self.encoding = "utf-16-le" if g[0] == 0 else "utf-8"
        self.add_uv = g[1]
        self.s_vertex, self.s_texture, self.s_material, self.s_bone, self.s_morph, self.s_rigid = g[2:8]

    def text(self) -> str:
        n = self.i32()
        if n < 0 or n > self.remaining():
            raise ParseError(f"文字列の長さが不正です（位置 {self.pos}）")
        return self.bytes(n).decode(self.encoding, errors="replace")

    def bone_index(self) -> int:
        return self.index(self.s_bone)

    def texture_index(self) -> int:
        return self.index(self.s_texture)


def parse_pmx(path: Path) -> MmdModel:
    r = _Pmx(Path(path).read_bytes())
    name = r.text()
    r.text()  # 英語名
    comment = r.text()
    r.text()  # 英語コメント

    verts, edge, bidx, bw, sdef = _vertices(r)
    n_idx = r.i32()
    faces = r.array(np.dtype(f"<{_VIDX[r.s_vertex]}"), n_idx).astype(np.int64)
    if faces.size and (faces.min() < 0 or faces.max() >= len(verts)):
        raise ParseError("面の頂点インデックスが範囲外です")
    indices = reverse_winding(faces.astype(np.uint32))

    textures = [r.text() for _ in range(r.i32())]
    materials = _materials(r)
    model = MmdModel(name, Path(path), verts, edge, bidx, bw, sdef, indices, materials, textures,
                     comment=comment)
    total = sum(m.index_count for m in materials)
    if total > len(indices):
        raise ParseError("材質の面数の合計が面の数を超えています")

    # ボーン以降は表示には不要。壊れていても表示はできるよう、失敗は警告にとどめる
    try:
        model.bones = _bones(r)
        model.morphs = _morphs(r)
        _display_frames(r)
        model.rigid_bodies = _rigid_bodies(r)
        model.joints = _joints(r)
    except ParseError as e:
        msg = f"ボーン以降の読み込みに失敗しました（表示には影響しません）: {e}"
        log.warning(msg)
        model.warnings.append(msg)
    return model


def _vertices(r: _Pmx):
    count = r.i32()
    if count < 0:
        raise ParseError("頂点数が不正です")
    base = struct.Struct(f"<{8 + 4 * r.add_uv}f")
    bi = _IDX[r.s_bone]
    s_bdef1 = struct.Struct(f"<{bi}")
    s_bdef2 = struct.Struct(f"<2{bi}f")
    s_bdef4 = struct.Struct(f"<4{bi}4f")
    s_sdef = struct.Struct(f"<2{bi}f9f")
    s_f = struct.Struct("<f")
    s_b = struct.Struct("<B")

    verts = np.empty((count, 8), np.float32)
    edge = np.empty(count, np.float32)
    bidx = np.full((count, 4), -1, np.int32)
    bw = np.zeros((count, 4), np.float32)
    sdef = None
    data, pos = r.data, r.pos
    try:
        for i in range(count):
            v = base.unpack_from(data, pos)
            pos += base.size
            verts[i] = v[:8]
            kind = s_b.unpack_from(data, pos)[0]
            pos += 1
            if kind == 0:
                bidx[i, 0] = s_bdef1.unpack_from(data, pos)[0]
                bw[i, 0] = 1.0
                pos += s_bdef1.size
            elif kind == 1:
                a, b, w = s_bdef2.unpack_from(data, pos)
                pos += s_bdef2.size
                bidx[i, :2] = (a, b)
                bw[i, :2] = (w, 1.0 - w)
            elif kind in (2, 4):  # BDEF4 / QDEF（QDEF は当面 BDEF4 として扱う）
                vals = s_bdef4.unpack_from(data, pos)
                pos += s_bdef4.size
                bidx[i] = vals[:4]
                bw[i] = vals[4:]
            elif kind == 3:
                vals = s_sdef.unpack_from(data, pos)
                pos += s_sdef.size
                bidx[i, :2] = vals[:2]
                bw[i, :2] = (vals[2], 1.0 - vals[2])
                if sdef is None:
                    sdef = np.zeros((count, 9), np.float32)
                sdef[i] = vals[3:]
            else:
                raise ParseError(f"未知のウェイト形式 {kind}（頂点 {i}）")
            edge[i] = s_f.unpack_from(data, pos)[0]
            pos += 4
    except struct.error as e:
        raise ParseError(f"頂点データが途中で終わっています: {e}") from None
    r.pos = pos

    verts[:, 2] *= -1  # 位置の z
    verts[:, 5] *= -1  # 法線の z
    if sdef is not None:
        sdef[:, 2::3] *= -1
    return verts, edge, bidx, bw, sdef


def _materials(r: _Pmx) -> list[MmdMaterial]:
    out = []
    offset = 0
    for _ in range(r.i32()):
        name = r.text()
        r.text()
        diffuse = r.vec(4)
        specular = r.vec(3)
        power = r.f32()
        ambient = r.vec(3)
        flags = r.u8()
        edge_color = r.vec(4)
        edge_size = r.f32()
        tex = r.texture_index()
        sph = r.texture_index()
        sph_mode = r.u8()
        toon_shared = r.u8()
        if toon_shared:
            toon = ToonRef(shared=r.u8())
        else:
            t = r.texture_index()
            toon = ToonRef(texture=t if t >= 0 else None)
        r.text()  # メモ
        count = r.i32()
        out.append(MmdMaterial(
            name, diffuse, specular, power, ambient,
            double_sided=bool(flags & 0x01), draw_edge=bool(flags & 0x10),
            edge_color=edge_color, edge_size=edge_size,
            texture=tex if tex >= 0 else None,
            sphere=sph if sph >= 0 and sph_mode in (1, 2) else None,
            sphere_mode=_SPHERE_MODES.get(sph_mode, "none") if sph >= 0 else "none",
            toon=toon, index_offset=offset, index_count=count,
            ground_shadow=bool(flags & 0x02),
        ))
        offset += count
    return out


def _bones(r: _Pmx) -> list[MmdBone]:
    out = []
    for _ in range(r.i32()):
        b = MmdBone(r.text(), r.text(), flip_z(r.vec(3)), r.bone_index(), r.i32(), r.u16())
        f = b.flags
        if f & 0x0001:
            b.tail_bone = r.bone_index()
        else:
            b.tail_offset = flip_z(r.vec(3))
        if f & 0x0300:
            b.append_parent = r.bone_index()
            b.append_weight = r.f32()
            b.append_rotate = bool(f & 0x0100)
            b.append_translate = bool(f & 0x0200)
        if f & 0x0400:
            b.fixed_axis = flip_z(r.vec(3))
        if f & 0x0800:
            b.local_x = flip_z(r.vec(3))
            b.local_z = flip_z(r.vec(3))
        if f & 0x2000:
            b.external_key = r.i32()
        if f & 0x0020:
            target, loop, limit = r.bone_index(), r.i32(), r.f32()
            links = []
            for _ in range(r.i32()):
                link = MmdIKLink(r.bone_index())
                if r.u8():
                    link.limit_min = r.vec(3)
                    link.limit_max = r.vec(3)
                links.append(link)
            b.ik = MmdIK(target, loop, limit, links)
        out.append(b)
    return out


def _morphs(r: _Pmx) -> list[MmdMorph]:
    out = []
    for _ in range(r.i32()):
        name, name_en, panel, kind = r.text(), r.text(), r.u8(), r.u8()
        if kind not in _MORPH_KINDS:
            raise ParseError(f"未知のモーフ種類 {kind}")
        m = MmdMorph(name, name_en, panel, _MORPH_KINDS[kind])
        for _ in range(r.i32()):
            if kind in (0, 9):
                m.offsets.append((r.index(r.s_morph), r.f32()))
            elif kind == 1:
                m.offsets.append((r.index(r.s_vertex, vertex=True), flip_z(r.vec(3))))
            elif kind == 2:
                m.offsets.append((r.bone_index(), flip_z(r.vec(3)), r.vec(4)))
            elif 3 <= kind <= 7:
                m.offsets.append((r.index(r.s_vertex, vertex=True), r.vec(4)))
            elif kind == 8:
                m.offsets.append((r.index(r.s_material), r.u8(), r.vec(4), r.vec(3), r.f32(), r.vec(3),
                                  r.vec(4), r.f32(), r.vec(4), r.vec(4), r.vec(4)))
            elif kind == 10:
                m.offsets.append((r.index(r.s_rigid), r.u8(), r.vec(3), r.vec(3)))
        out.append(m)
    return out


def _display_frames(r: _Pmx) -> None:
    for _ in range(r.i32()):
        r.text(); r.text(); r.u8()
        for _ in range(r.i32()):
            kind = r.u8()
            r.index(r.s_bone if kind == 0 else r.s_morph)


def _rigid_bodies(r: _Pmx) -> list[MmdRigidBody]:
    if r.eof():
        return []
    out = []
    for _ in range(r.i32()):
        name = r.text(); r.text()
        out.append(MmdRigidBody(
            name, r.bone_index(), r.u8(), r.u16(), r.u8(), r.vec(3), flip_z(r.vec(3)), r.vec(3),
            r.f32(), r.f32(), r.f32(), r.f32(), r.f32(), r.u8(),
        ))
    return out


def _joints(r: _Pmx) -> list[MmdJoint]:
    if r.eof():
        return []
    out = []
    for _ in range(r.i32()):
        name = r.text(); r.text()
        kind = r.u8()
        a, b = r.index(r.s_rigid), r.index(r.s_rigid)
        out.append(MmdJoint(name, kind, a, b, flip_z(r.vec(3)), r.vec(3), r.vec(3), r.vec(3),
                            r.vec(3), r.vec(3), r.vec(3), r.vec(3)))
    return out
