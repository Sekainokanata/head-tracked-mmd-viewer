"""ドロップされたファイルの判定、zip の展開、モデルとテクスチャの読み込み。

GPU への転送はメインスレッドで行うため、ここでは CPU 側のデータ（LoadedModel）までを作る。
"""

from __future__ import annotations

import atexit
import logging
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from htviewer.mmd import textures as tx
from htviewer.mmd.model import MmdModel
from htviewer.mmd.pmd import parse_pmd
from htviewer.mmd.pmx import parse_pmx

log = logging.getLogger(__name__)

MODEL_EXTS = {".pmx", ".pmd"}
_temp_dirs: list[Path] = []


class LoadError(Exception):
    pass


@dataclass
class LoadedModel:
    model: MmdModel
    images: dict[int, Image.Image]                 # テクスチャ番号 → 画像（読めたものだけ）
    toons: dict[int, Image.Image]                  # 材質番号 → トゥーン画像
    missing: list[str] = field(default_factory=list)


def _cleanup() -> None:
    for d in _temp_dirs:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup)


def zip_member_name(info: zipfile.ZipInfo) -> str:
    """UTF-8 フラグの無い zip のファイル名は CP437 として解釈されているので、CP932 で読み直す。"""
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("cp932")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


def extract_zip(path: Path) -> Path:
    dest = Path(tempfile.mkdtemp(prefix="htviewer_"))
    _temp_dirs.append(dest)
    root = dest.resolve()
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            name = zip_member_name(info).replace("\\", "/")
            target = (dest / name).resolve()
            if not target.is_relative_to(root):  # zip slip 対策
                log.warning("zip 内の不正なパスを無視しました: %s", name)
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    return dest


def find_models(folder: Path) -> list[Path]:
    found = [p for p in folder.rglob("*") if p.suffix.lower() in MODEL_EXTS and p.is_file()]
    return sorted(found, key=lambda p: (len(p.relative_to(folder).parts), str(p)))


def pick_model(dropped: list[str]) -> Path:
    """ドロップされたパスの中から読み込むモデルファイルを 1 つ選ぶ。"""
    for raw in dropped:
        p = Path(raw)
        ext = p.suffix.lower()
        if p.is_file() and ext in MODEL_EXTS:
            return p
        if p.is_file() and ext == ".vmd":
            raise LoadError("VMD モーションは今後のバージョン（M7）で対応予定です")
        if p.is_file() and ext == ".zip":
            try:
                folder = extract_zip(p)
            except zipfile.BadZipFile:
                raise LoadError(f"zip を展開できません: {p.name}") from None
        elif p.is_dir():
            folder = p
        else:
            continue
        models = find_models(folder)
        if not models:
            raise LoadError(f"モデル（.pmx / .pmd）が見つかりません: {p.name}")
        if len(models) > 1:
            log.info("複数のモデルが見つかりました。%s を読み込みます。他: %s",
                     models[0].name, ", ".join(m.name for m in models[1:]))
        return models[0]
    raise LoadError("未対応の形式です（.pmx / .pmd / フォルダ / .zip をドロップしてください）")


def parse_model(path: Path) -> MmdModel:
    ext = path.suffix.lower()
    if ext == ".pmx":
        return parse_pmx(path)
    if ext == ".pmd":
        return parse_pmd(path)
    raise LoadError(f"未対応の形式です: {path.name}")


def load(dropped: list[str], toon_dir: str = "") -> LoadedModel:
    path = pick_model(dropped)
    log.info("読み込み中: %s", path)
    model = parse_model(path)
    base = path.parent

    images: dict[int, Image.Image] = {}
    missing: list[str] = []
    for i, rel in enumerate(model.textures):
        p = tx.resolve(base, rel)
        img = tx.load_image(p) if p is not None else None
        if img is None:
            # 共有トゥーン名（toon01.bmp 等）がフォルダに無いのは普通なので欠落扱いしない
            if not tx_is_shared_toon_name(rel):
                missing.append(rel)
            continue
        images[i] = img

    toons: dict[int, Image.Image] = {}
    shared_cache: dict[int, Image.Image] = {}
    for mi, mat in enumerate(model.materials):
        t = mat.toon
        if t.texture is not None and t.texture in images:
            toons[mi] = images[t.texture]
        elif t.shared is not None:
            if t.shared not in shared_cache:
                shared_cache[t.shared] = tx.shared_toon(t.shared, toon_dir)
            toons[mi] = shared_cache[t.shared]
        else:
            toons[mi] = tx.generated_toon(None)

    for m in missing:
        log.warning("テクスチャが見つかりません: %s", m)
    log.info("読み込み完了: %s（頂点 %d, 面 %d, 材質 %d, ボーン %d, モーフ %d）",
             model.name, len(model.vertices), len(model.indices) // 3, len(model.materials),
             len(model.bones), len(model.morphs))
    return LoadedModel(model, images, toons, missing)


def tx_is_shared_toon_name(rel: str) -> bool:
    name = rel.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name.startswith("toon") and name.endswith(".bmp") and name[4:6].isdigit()
