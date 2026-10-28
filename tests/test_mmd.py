import zipfile

import numpy as np
import pytest
from PIL import Image

from htviewer.mmd import loader
from htviewer.mmd.pmd import parse_pmd
from htviewer.mmd.pmx import parse_pmx
from htviewer.mmd.reader import ParseError
from mmd_samples import figure_parts, write_pmd, write_pmx

N_VERTS = sum(len(v) for _, _, v, _ in figure_parts())
N_INDICES = sum(len(i) for _, _, _, i in figure_parts())


@pytest.mark.parametrize("utf8", [False, True])
@pytest.mark.parametrize("vsize,tsize,bsize", [(1, 1, 1), (2, 2, 2), (4, 4, 4)])
def test_pmx_index_sizes_and_encodings(tmp_path, utf8, vsize, tsize, bsize):
    p = tmp_path / "m.pmx"
    write_pmx(p, utf8=utf8, vsize=vsize, tsize=tsize, bsize=bsize)
    m = parse_pmx(p)
    assert m.name == "テスト人形"
    assert m.vertices.shape == (N_VERTS, 8)
    assert len(m.indices) == N_INDICES
    assert [mat.name for mat in m.materials] == ["body", "head", "leg_l", "leg_r", "nose"]
    assert sum(mat.index_count for mat in m.materials) == N_INDICES
    assert m.materials[1].toon.shared == 1
    assert m.materials[0].draw_edge
    assert [b.name for b in m.bones] == ["センター", "頭"]
    assert m.bones[0].tail_bone == 1
    assert m.bones[1].ik is not None and m.bones[1].ik.links[0].limit_min is not None
    assert m.morphs[0].name == "あ" and m.morphs[0].kind == "vertex"
    assert len(m.rigid_bodies) == 1 and m.rigid_bodies[0].name == "頭剛体"
    assert not m.warnings


def test_pmx_weights_and_sdef(tmp_path):
    p = tmp_path / "m.pmx"
    write_pmx(p, weight_types=(0, 1, 2, 3))
    m = parse_pmx(p)
    assert m.bone_indices[0].tolist() == [0, -1, -1, -1]
    assert np.allclose(m.bone_weights[1, :2], [0.7, 0.3])
    assert np.allclose(m.bone_weights[2], [0.5, 0.5, 0, 0])
    assert m.sdef is not None and np.allclose(m.sdef[3], [0, 1, -2, 0, 1, -2, 0, 1, -2])


def test_pmx_converts_to_right_handed(tmp_path):
    p = tmp_path / "m.pmx"
    write_pmx(p)
    m = parse_pmx(p)
    # 鼻は MMD 座標で -Z（正面）にある → 右手系では +Z（画面の手前）
    nose = m.materials[4]
    tri = m.indices[nose.index_offset:nose.index_offset + nose.index_count]
    assert m.vertices[tri, 2].mean() > 1.5
    # 変換後も三角形の表は外側を向く（反時計回り＋法線と面の向きが一致）
    v = m.vertices
    for a, b, c in m.indices.reshape(-1, 3):
        n = np.cross(v[b, :3] - v[a, :3], v[c, :3] - v[a, :3])
        assert np.dot(n, v[a, 3:6]) > 0


def test_pmx_truncated_after_materials_is_still_displayable(tmp_path):
    p = tmp_path / "m.pmx"
    write_pmx(p)
    data = p.read_bytes()
    p.write_bytes(data[:-60])
    m = parse_pmx(p)
    assert len(m.materials) == 5
    assert m.warnings


def test_pmx_rejects_garbage(tmp_path):
    p = tmp_path / "bad.pmx"
    p.write_bytes(b"NOTAPMX")
    with pytest.raises(ParseError):
        parse_pmx(p)


def test_pmd(tmp_path):
    p = tmp_path / "m.pmd"
    write_pmd(p, textures={0: "tex.png*metal.sph"})
    m = parse_pmd(p)
    assert m.name == "テスト人形"
    assert m.vertices.shape == (N_VERTS, 8)
    assert len(m.indices) == N_INDICES
    mat = m.materials[0]
    assert m.textures[mat.texture] == "tex.png"
    assert m.textures[mat.sphere] == "metal.sph" and mat.sphere_mode == "mul"
    assert m.materials[2].toon.shared == 2
    assert [b.name for b in m.bones] == ["センター", "頭"]
    assert m.bones[1].parent == 0
    assert len(m.morphs) == 1 and m.morphs[0].offsets[0][0] == 0
    assert not m.warnings


def test_loader_resolves_textures_case_insensitively(tmp_path):
    (tmp_path / "Tex").mkdir()
    Image.new("RGB", (4, 4), (255, 0, 0)).save(tmp_path / "Tex" / "Body.PNG")
    p = tmp_path / "m.pmx"
    write_pmx(p, textures=["tex\\body.png", "missing.png"], tex_material=0)
    loaded = loader.load([str(p)])
    assert 0 in loaded.images and loaded.images[0].size == (4, 4)
    assert loaded.missing == ["missing.png"]
    assert set(loaded.toons) == set(range(5))


class _SjisZipInfo(zipfile.ZipInfo):
    """日本語版 Windows の古い圧縮ツールと同じく、ファイル名を CP932 で書き UTF-8 フラグを立てない。"""

    def _encodeFilenameFlags(self):
        return self.filename.encode("cp932"), self.flag_bits


def test_loader_zip_with_sjis_names(tmp_path):
    model = tmp_path / "src.pmx"
    write_pmx(model)
    zpath = tmp_path / "model.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr(_SjisZipInfo("ミク/モデル.pmx"), model.read_bytes())
    picked = loader.pick_model([str(zpath)])
    assert picked.name == "モデル.pmx"
    assert picked.parent.name == "ミク"


def test_loader_folder_prefers_shallowest(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    write_pmx(tmp_path / "a" / "b" / "deep.pmx")
    write_pmx(tmp_path / "a" / "top.pmx")
    assert loader.pick_model([str(tmp_path)]).name == "top.pmx"


def test_loader_rejects_vmd_and_unknown(tmp_path):
    v = tmp_path / "m.vmd"
    v.write_bytes(b"x")
    with pytest.raises(loader.LoadError, match="M7"):
        loader.pick_model([str(v)])
    t = tmp_path / "a.txt"
    t.write_text("x")
    with pytest.raises(loader.LoadError):
        loader.pick_model([str(t)])
