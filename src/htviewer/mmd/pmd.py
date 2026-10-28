"""PMD 1.0 パーサ。"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

from htviewer.mmd.model import (
    MmdBone, MmdIK, MmdIKLink, MmdJoint, MmdMaterial, MmdModel, MmdMorph, MmdRigidBody,
    ToonRef, flip_z, reverse_winding,
)
from htviewer.mmd.reader import ParseError, Reader

log = logging.getLogger(__name__)

_VERTEX = np.dtype([("pos", "<3f4"), ("normal", "<3f4"), ("uv", "<2f4"), ("bone", "<2u2"),
                    ("weight", "u1"), ("edge_off", "u1")])
_MATERIAL = np.dtype([("diffuse", "<3f4"), ("alpha", "<f4"), ("power", "<f4"), ("specular", "<3f4"),
                      ("ambient", "<3f4"), ("toon", "u1"), ("edge", "u1"), ("count", "<u4"),
                      ("texture", "S20")])
_SHARED_TOON = re.compile(r"^toon(\d\d)\.bmp$", re.IGNORECASE)
NO_BONE = 0xFFFF


def parse_pmd(path: Path) -> MmdModel:
    r = Reader(Path(path).read_bytes())
    if r.bytes(3) != b"Pmd":
        raise ParseError("PMD ファイルではありません")
    r.f32()
    name = r.fixed_sjis(20)
    comment = r.fixed_sjis(256)

    v = r.array(_VERTEX, r.u32())
    verts = np.concatenate([v["pos"], v["normal"], v["uv"]], axis=1).astype(np.float32)
    verts[:, 2] *= -1
    verts[:, 5] *= -1
    edge = np.where(v["edge_off"] == 0, 1.0, 0.0).astype(np.float32)
    bidx = np.full((len(v), 4), -1, np.int32)
    bidx[:, :2] = v["bone"].astype(np.int32)
    bw = np.zeros((len(v), 4), np.float32)
    bw[:, 0] = v["weight"] / 100.0
    bw[:, 1] = 1.0 - bw[:, 0]

    faces = r.array("<u2", r.u32()).astype(np.uint32)
    if faces.size and faces.max() >= len(verts):
        raise ParseError("面の頂点インデックスが範囲外です")
    indices = reverse_winding(faces)

    textures: list[str] = []
    tex_ids: dict[str, int] = {}

    def tex_index(p: str) -> int | None:
        if not p:
            return None
        if p not in tex_ids:
            tex_ids[p] = len(textures)
            textures.append(p)
        return tex_ids[p]

    raw_materials = r.array(_MATERIAL, r.u32())
    materials: list[MmdMaterial] = []
    toon_of_material: list[int] = []
    offset = 0
    for i, m in enumerate(raw_materials):
        fname = m["texture"].split(b"\x00", 1)[0].decode("cp932", errors="replace")
        tex, sph, mode = None, None, "none"
        for part in fname.split("*"):  # "tex.bmp*sphere.sph" の形式
            part = part.strip()
            low = part.lower()
            if low.endswith(".sph") or low.endswith(".spa"):
                sph, mode = tex_index(part), "add" if low.endswith(".spa") else "mul"
            elif part:
                tex = tex_index(part)
        alpha = float(m["alpha"])
        materials.append(MmdMaterial(
            name=f"材質{i + 1}", diffuse=(*map(float, m["diffuse"]), alpha),
            specular=tuple(map(float, m["specular"])), specular_power=float(m["power"]),
            ambient=tuple(map(float, m["ambient"])),
            double_sided=alpha < 1.0,   # PMD は半透明の材質を両面描画する（MMD の挙動）
            draw_edge=bool(m["edge"]), edge_color=(0.0, 0.0, 0.0, 1.0), edge_size=1.0,
            texture=tex, sphere=sph, sphere_mode=mode, toon=ToonRef(),
            index_offset=offset, index_count=int(m["count"]),
        ))
        toon_of_material.append(int(m["toon"]))
        offset += int(m["count"])
    if offset > len(indices):
        raise ParseError("材質の面数の合計が面の数を超えています")

    model = MmdModel(name, Path(path), verts, edge, bidx, bw, None, indices, materials, textures,
                     comment=comment)

    toon_names = [f"toon{i + 1:02d}.bmp" for i in range(10)]
    try:
        model.bones = _bones(r)
        _ik(r, model.bones)
        model.morphs, skin_count = _skins(r)
        _display(r, len(model.bones), skin_count)
        if not r.eof():
            toon_names = [r.fixed_sjis(100) for _ in range(10)]
        if not r.eof():
            model.rigid_bodies = _rigid_bodies(r, model.bones)
        if not r.eof():
            model.joints = _joints(r)
    except ParseError as e:
        msg = f"ボーン以降の読み込みに失敗しました（表示には影響しません）: {e}"
        log.warning(msg)
        model.warnings.append(msg)

    for mat, t in zip(materials, toon_of_material):
        mat.toon = _toon_ref(t, toon_names, tex_index)
    return model


def _toon_ref(t: int, names: list[str], tex_index) -> ToonRef:
    if t >= len(names):
        return ToonRef()  # 255 = トゥーンなし
    name = names[t]
    m = _SHARED_TOON.match(name)
    if m and 1 <= int(m.group(1)) <= 10:
        # 同名のファイルがモデルのフォルダにあればそちらを優先し、無ければ共有トゥーンを使う
        return ToonRef(shared=int(m.group(1)) - 1, texture=tex_index(name))
    return ToonRef(texture=tex_index(name))


def _bones(r: Reader) -> list[MmdBone]:
    out = []
    for _ in range(r.u16()):
        name = r.fixed_sjis(20)
        parent, tail, kind, ik_parent = r.u16(), r.u16(), r.u8(), r.u16()
        pos = flip_z(r.vec(3))
        b = MmdBone(name, "", pos, -1 if parent == NO_BONE else parent, flags=0)
        b.tail_bone = None if tail in (0, NO_BONE) else tail
        if kind == 5 and ik_parent != NO_BONE:  # 回転影響下
            b.append_parent, b.append_weight, b.append_rotate = ik_parent, 1.0, True
        elif kind == 9 and ik_parent != NO_BONE:  # 回転連動（係数は tail に入っている）
            b.append_parent, b.append_weight, b.append_rotate = tail, ik_parent / 100.0, True
            b.tail_bone = None
        # PMX のフラグに合わせる: 0x02 回転可, 0x04 移動可, 0x08 表示, 0x10 操作可
        b.flags = 0x0002 | (0x0004 if kind in (1, 2) else 0) | (0x0018 if kind != 7 else 0)
        out.append(b)
    return out


def _ik(r: Reader, bones: list[MmdBone]) -> None:
    for _ in range(r.u16()):
        ik_bone, target = r.u16(), r.u16()
        n = r.u8()
        loop, limit = r.u16(), r.f32()
        links = [MmdIKLink(r.u16()) for _ in range(n)]
        for link in links:  # PMD では「ひざ」の名前を持つボーンだけ角度制限がある
            if link.bone < len(bones) and "ひざ" in bones[link.bone].name:
                link.limit_min, link.limit_max = (-3.14159, 0.0, 0.0), (-0.008727, 0.0, 0.0)
        if ik_bone < len(bones):
            bones[ik_bone].ik = MmdIK(target, loop, limit * 4.0, links)  # PMD の制限角は 1/4 単位
            bones[ik_bone].flags |= 0x0020


def _skins(r: Reader) -> tuple[list[MmdMorph], int]:
    out = []
    base: list[int] = []
    total = r.u16()
    for _ in range(total):
        name = r.fixed_sjis(20)
        n, panel = r.u32(), r.u8()
        data = r.array([("idx", "<u4"), ("off", "<3f4")], n)
        if panel == 0:  # base: 他の表情の頂点番号はこの並びへの添字
            base = data["idx"].astype(int).tolist()
            continue
        m = MmdMorph(name, "", panel, "vertex")
        for idx, off in zip(data["idx"], data["off"]):
            if idx < len(base):
                m.offsets.append((base[idx], flip_z(off)))
        out.append(m)
    return out, total


def _display(r: Reader, bone_count: int, skin_count: int) -> None:
    """表示枠と英語名のブロックを読み飛ばす。skin_count は base を含む表情の数。"""
    r.bytes(2 * r.u8())                   # 表情枠
    names = r.u8()
    r.bytes(50 * names)                   # ボーン枠名
    r.bytes(3 * r.u32())                  # ボーン枠
    if r.eof():
        return
    if r.u8():                            # 英語名
        r.bytes(20 + 256)
        r.bytes(20 * bone_count)
        r.bytes(20 * max(skin_count - 1, 0))
        r.bytes(50 * names)


def _rigid_bodies(r: Reader, bones: list[MmdBone]) -> list[MmdRigidBody]:
    out = []
    for _ in range(r.u32()):
        name = r.fixed_sjis(20)
        bone, group, mask, shape = r.u16(), r.u8(), r.u16(), r.u8()
        size, pos, rot = r.vec(3), np.array(r.vec(3), np.float32), r.vec(3)
        mass, ld, ad, rest, fric, mode = r.f32(), r.f32(), r.f32(), r.f32(), r.f32(), r.u8()
        bone_i = -1 if bone == NO_BONE else bone
        if 0 <= bone_i < len(bones):  # PMD の剛体位置はボーンからの相対
            pos = pos * np.array([1, 1, -1], np.float32) + bones[bone_i].position
        else:
            pos = flip_z(pos)
        out.append(MmdRigidBody(name, bone_i, group, mask, shape, size, pos, rot,
                                mass, ld, ad, rest, fric, mode))
    return out


def _joints(r: Reader) -> list[MmdJoint]:
    out = []
    for _ in range(r.u32()):
        name = r.fixed_sjis(20)
        a, b = r.u32(), r.u32()
        out.append(MmdJoint(name, 0, a, b, flip_z(r.vec(3)), r.vec(3), r.vec(3), r.vec(3),
                            r.vec(3), r.vec(3), r.vec(3), r.vec(3)))
    return out
