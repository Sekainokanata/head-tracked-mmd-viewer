"""テクスチャのパス解決・読み込みと、共有トゥーンの代替生成。"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

# 共有トゥーン toon01〜toon10 の代わりに使うグラデーションの影側の色。
# MMD 付属のトゥーン画像は再配布できないため、雰囲気の近い色を自前で生成する。
_SHARED_TOON_SHADOW = [
    (0.80, 0.80, 0.80), (0.86, 0.80, 0.80), (0.80, 0.80, 0.86), (0.84, 0.82, 0.76),
    (0.84, 0.78, 0.82), (0.74, 0.74, 0.74), (0.88, 0.86, 0.86), (0.90, 0.84, 0.82),
    (0.82, 0.86, 0.90), (0.88, 0.88, 0.88),
]


def resolve(model_dir: Path, rel: str) -> Path | None:
    """MMD のテクスチャパス（`\\` 区切り、大文字小文字の違いあり）を実際のファイルに解決する。"""
    rel = rel.replace("\\", "/").strip()
    if not rel:
        return None
    p = Path(rel)
    cand = p if p.is_absolute() else model_dir / p
    if cand.is_file():
        return cand
    if p.is_absolute():
        return None
    return _resolve_casefold(model_dir, tuple(x for x in p.parts if x not in ("", ".")))


@lru_cache(maxsize=4096)
def _listdir(d: Path) -> dict[str, str]:
    try:
        return {c.name.casefold(): c.name for c in d.iterdir()}
    except OSError:
        return {}


def _resolve_casefold(base: Path, parts: tuple[str, ...]) -> Path | None:
    cur = base
    for part in parts:
        if part == "..":
            cur = cur.parent
            continue
        name = _listdir(cur).get(part.casefold())
        if name is None:
            return None
        cur = cur / name
    return cur if cur.is_file() else None


def load_image(path: Path) -> Image.Image | None:
    """RGBA の画像を返す。読めなければ None。.sph / .spa は中身が BMP なので Pillow がそのまま読める。"""
    try:
        with Image.open(path) as im:
            im.load()
            return im.convert("RGBA")
    except Exception as e:  # 壊れた画像・未対応形式
        log.warning("テクスチャを読み込めません: %s (%s)", path, e)
        return None


def generated_toon(shared_index: int | None) -> Image.Image:
    """上端が明るく下端が影色の縦グラデーション（32x32）。None なら真っ白（陰影なし）。"""
    if shared_index is None:
        return Image.new("RGBA", (32, 32), (255, 255, 255, 255))
    shadow = np.array(_SHARED_TOON_SHADOW[shared_index % 10])
    t = np.linspace(0, 1, 32)[:, None]
    # 上半分は白、下半分で影色へ（MMD のトゥーンに近い、境界が少しはっきりした形）
    s = np.clip((t - 0.45) / 0.15, 0, 1)
    rows = (1 - s) * 1.0 + s * shadow[None, :]
    img = np.repeat((rows * 255).astype(np.uint8)[:, None, :], 32, axis=1)
    alpha = np.full((32, 32, 1), 255, np.uint8)
    return Image.fromarray(np.concatenate([img, alpha], axis=2), "RGBA")


def shared_toon(shared_index: int, toon_dir: str) -> Image.Image:
    if toon_dir:
        p = Path(toon_dir) / f"toon{shared_index + 1:02d}.bmp"
        if p.is_file():
            img = load_image(p)
            if img is not None:
                return img
    return generated_toon(shared_index)
