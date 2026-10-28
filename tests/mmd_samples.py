"""テスト用の最小 PMX / PMD を生成する（著作物のモデルをリポジトリに含めないため）。"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

_IDX = {1: "b", 2: "h", 4: "i"}
_VIDX = {1: "B", 2: "H", 4: "i"}


def box_mesh(center, size):
    """(頂点 [pos, normal, uv], 三角形インデックス)。MMD の左手系で表が外側。"""
    cx, cy, cz = center
    sx, sy, sz = (s / 2 for s in size)
    faces = [
        ((1, 0, 0), (0, 0, 1), (0, 1, 0)), ((-1, 0, 0), (0, 0, -1), (0, 1, 0)),
        ((0, 1, 0), (1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
        ((0, 0, 1), (-1, 0, 0), (0, 1, 0)), ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
    ]
    verts, idx = [], []
    for n, u, v in faces:
        n, u, v = (np.array(a, float) for a in (n, u, v))
        c = np.array([cx, cy, cz]) + n * np.array([sx, sy, sz])
        su, sv = np.abs(u) @ np.array([sx, sy, sz]), np.abs(v) @ np.array([sx, sy, sz])
        base = len(verts)
        for du, dv, uv in ((-1, -1, (0, 1)), (1, -1, (1, 1)), (1, 1, (1, 0)), (-1, 1, (0, 0))):
            p = c + u * su * du + v * sv * dv
            verts.append((*p, *n, *uv))
        # 左手系では時計回りが表
        idx += [base, base + 2, base + 1, base, base + 3, base + 2]
    return verts, idx


def figure_parts():
    """簡単な人形（胴・頭・足）。(材質名, 色, 頂点, インデックス) のリスト。"""
    parts = [
        ("body", (0.9, 0.4, 0.4), (0, 9, 0), (5, 7, 3)),
        ("head", (0.95, 0.85, 0.7), (0, 15, 0), (4, 4, 4)),
        ("leg_l", (0.3, 0.4, 0.8), (-1.3, 3, 0), (1.8, 6, 2)),
        ("leg_r", (0.3, 0.4, 0.8), (1.3, 3, 0), (1.8, 6, 2)),
        ("nose", (0.95, 0.6, 0.5), (0, 15, -2.5), (0.8, 0.8, 1.0)),  # MMD では -Z が正面
    ]
    out = []
    for name, color, c, s in parts:
        v, i = box_mesh(c, s)
        out.append((name, color, v, i))
    return out


# ---------------- PMX ----------------

def _pmx_text(s: str, enc: str) -> bytes:
    b = s.encode(enc)
    return struct.pack("<i", len(b)) + b


def write_pmx(path: Path, *, utf8: bool = False, vsize: int = 2, tsize: int = 1, bsize: int = 2,
              textures: list[str] | None = None, tex_material: int | None = None,
              with_bones: bool = True, weight_types: tuple[int, ...] = (0, 1, 2, 3)) -> None:
    enc = "utf-8" if utf8 else "utf-16-le"
    parts = figure_parts()
    out = bytearray(b"PMX " + struct.pack("<f", 2.0) + bytes([8, 1 if utf8 else 0, 0, vsize, tsize, 1, bsize, 1, 1]))
    for s in ("テスト人形", "test figure", "テスト用モデル", "for tests"):
        out += _pmx_text(s, enc)

    verts = [v for _, _, vs, _ in parts for v in vs]
    out += struct.pack("<i", len(verts))
    for k, v in enumerate(verts):
        out += struct.pack("<8f", *v)
        w = weight_types[k % len(weight_types)]
        out += bytes([w])
        b = _IDX[bsize]
        if w == 0:
            out += struct.pack(f"<{b}", 0)
        elif w == 1:
            out += struct.pack(f"<2{b}f", 0, 1, 0.7)
        elif w == 2:
            out += struct.pack(f"<4{b}4f", 0, 1, -1, -1, 0.5, 0.5, 0, 0)
        elif w == 3:
            out += struct.pack(f"<2{b}f9f", 0, 1, 0.5, 0, 1, 2, 0, 1, 2, 0, 1, 2)
        out += struct.pack("<f", 1.0)

    indices, base = [], 0
    counts = []
    for _, _, vs, idx in parts:
        indices += [i + base for i in idx]
        counts.append(len(idx))
        base += len(vs)
    out += struct.pack("<i", len(indices)) + struct.pack(f"<{len(indices)}{_VIDX[vsize]}", *indices)

    textures = textures or []
    out += struct.pack("<i", len(textures))
    for t in textures:
        out += _pmx_text(t, enc)

    out += struct.pack("<i", len(parts))
    for mi, ((name, color, _, _), count) in enumerate(zip(parts, counts)):
        out += _pmx_text(name, enc) + _pmx_text(name, enc)
        out += struct.pack("<4f3ff3f", *color, 1.0, 0.2, 0.2, 0.2, 10.0, *(c * 0.5 for c in color))
        out += bytes([0x10 | 0x02])
        out += struct.pack("<4ff", 0, 0, 0, 1, 1.0)
        tex = 0 if (tex_material == mi and textures) else -1
        out += struct.pack(f"<{_IDX[tsize]}{_IDX[tsize]}", tex, -1)
        out += bytes([0, 1, mi % 10])  # スフィアなし、共有トゥーン
        out += _pmx_text("", enc) + struct.pack("<i", count)

    if with_bones:
        b = _IDX[bsize]
        out += struct.pack("<i", 2)
        out += _pmx_text("センター", enc) + _pmx_text("center", enc)
        out += struct.pack(f"<3f{b}iH", 0, 8, 0, -1, 0, 0x0002 | 0x0004 | 0x0008 | 0x0010 | 0x0001)
        out += struct.pack(f"<{b}", 1)
        out += _pmx_text("頭", enc) + _pmx_text("head", enc)
        out += struct.pack(f"<3f{b}iH", 0, 15, 0, 0, 0, 0x0002 | 0x0008 | 0x0010 | 0x0020)
        out += struct.pack("<3f", 0, 2, 0)
        out += struct.pack(f"<{b}ifi", 0, 10, 0.5, 1)  # IK: ターゲット, ループ, 制限角, リンク数
        out += struct.pack(f"<{b}B6f", 0, 1, -1, 0, 0, 0, 0, 0)
        # モーフ 1 個（頂点）、表示枠 0、剛体 1、ジョイント 0
        out += struct.pack("<i", 1)
        out += _pmx_text("あ", enc) + _pmx_text("a", enc) + bytes([3, 1]) + struct.pack("<i", 1)
        out += struct.pack(f"<{_VIDX[vsize]}3f", 0, 0.1, 0.2, 0.3)
        out += struct.pack("<i", 0)
        out += struct.pack("<i", 1)
        out += _pmx_text("頭剛体", enc) + _pmx_text("", enc)
        out += struct.pack(f"<{b}BHB3f3f3f5fB", 1, 0, 0xFFFF, 0, 1, 1, 1, 0, 15, 1, 0, 0, 0, 1, 0.5, 0.5, 0, 0.5, 0)
        out += struct.pack("<i", 0)
    Path(path).write_bytes(bytes(out))


# ---------------- PMD ----------------

def _sjis(s: str, n: int) -> bytes:
    b = s.encode("cp932")[:n]
    return b + b"\x00" * (n - len(b))


def write_pmd(path: Path, textures: dict[int, str] | None = None) -> None:
    parts = figure_parts()
    textures = textures or {}
    out = bytearray(b"Pmd" + struct.pack("<f", 1.0) + _sjis("テスト人形", 20) + _sjis("テスト用", 256))
    verts = [v for _, _, vs, _ in parts for v in vs]
    out += struct.pack("<I", len(verts))
    for v in verts:
        out += struct.pack("<8f2HBB", *v, 0, 1, 100, 0)
    indices, base, counts = [], 0, []
    for _, _, vs, idx in parts:
        indices += [i + base for i in idx]
        counts.append(len(idx))
        base += len(vs)
    out += struct.pack("<I", len(indices)) + struct.pack(f"<{len(indices)}H", *indices)
    out += struct.pack("<I", len(parts))
    for mi, ((_, color, _, _), count) in enumerate(zip(parts, counts)):
        out += struct.pack("<3fff3f3fBBI", *color, 1.0, 10.0, 0.2, 0.2, 0.2, *(c * 0.5 for c in color),
                           mi % 10, 1, count)
        out += _sjis(textures.get(mi, ""), 20)
    # ボーン 2、IK 0、表情 2（base + 1）、表示枠、英語名なし、トゥーン 10、剛体 0、ジョイント 0
    out += struct.pack("<H", 2)
    out += _sjis("センター", 20) + struct.pack("<HHBH3f", 0xFFFF, 1, 1, 0, 0, 8, 0)
    out += _sjis("頭", 20) + struct.pack("<HHBH3f", 0, 0, 0, 0, 0, 15, 0)
    out += struct.pack("<H", 0)
    out += struct.pack("<H", 2)
    out += _sjis("base", 20) + struct.pack("<IB", 1, 0) + struct.pack("<I3f", 0, 0, 0, 0)
    out += _sjis("あ", 20) + struct.pack("<IB", 1, 3) + struct.pack("<I3f", 0, 0.1, 0.2, 0.3)
    out += bytes([1]) + struct.pack("<H", 1)
    out += bytes([1]) + _sjis("センター", 50)
    out += struct.pack("<I", 1) + struct.pack("<HB", 1, 1)
    out += bytes([0])
    for i in range(10):
        out += _sjis(f"toon{i + 1:02d}.bmp", 100)
    out += struct.pack("<I", 0) + struct.pack("<I", 0)
    Path(path).write_bytes(bytes(out))
