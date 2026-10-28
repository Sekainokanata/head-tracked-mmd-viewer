"""PMX / PMD 共通の内部データモデル。

座標の扱い:
- 位置・法線・移動量などのベクトル（頂点、SDEF、頂点モーフ、ボーン位置、剛体・ジョイント位置）は
  読み込み時に MMD の左手系から右手系へ変換済み（z を反転）。三角形の頂点順も反転済み。
- 回転量（ボーンモーフの回転、剛体・ジョイントの回転、IK の角度制限）は MMD の値のまま保持する。
  VMD 対応（M7）で回転を扱うときにまとめて変換する。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

SphereMode = Literal["none", "mul", "add"]


@dataclass
class ToonRef:
    shared: int | None = None      # 共有トゥーン toon01〜toon10 の番号（0〜9）
    texture: int | None = None     # 個別トゥーンのテクスチャ番号


@dataclass
class MmdMaterial:
    name: str
    diffuse: tuple[float, float, float, float]
    specular: tuple[float, float, float]
    specular_power: float
    ambient: tuple[float, float, float]
    double_sided: bool
    draw_edge: bool
    edge_color: tuple[float, float, float, float]
    edge_size: float
    texture: int | None
    sphere: int | None
    sphere_mode: SphereMode
    toon: ToonRef
    index_offset: int
    index_count: int
    ground_shadow: bool = True


@dataclass
class MmdIKLink:
    bone: int
    limit_min: tuple[float, float, float] | None = None   # ラジアン（MMD の値のまま）
    limit_max: tuple[float, float, float] | None = None


@dataclass
class MmdIK:
    target: int
    loop: int
    limit_angle: float
    links: list[MmdIKLink]


@dataclass
class MmdBone:
    name: str
    name_en: str
    position: np.ndarray            # 右手系に変換済み
    parent: int
    layer: int = 0
    flags: int = 0
    tail_bone: int | None = None
    tail_offset: np.ndarray | None = None
    append_parent: int | None = None
    append_weight: float = 0.0
    append_rotate: bool = False
    append_translate: bool = False
    fixed_axis: np.ndarray | None = None
    local_x: np.ndarray | None = None
    local_z: np.ndarray | None = None
    external_key: int | None = None
    ik: MmdIK | None = None

    @property
    def after_physics(self) -> bool:
        return bool(self.flags & 0x1000)


@dataclass
class MmdMorph:
    name: str
    name_en: str
    panel: int
    kind: str                       # "group" | "vertex" | "bone" | "uv" | "uv1".."uv4" | "material" | "flip" | "impulse"
    offsets: list = field(default_factory=list)   # 種類ごとのタプル（PMX 仕様の並び順）


@dataclass
class MmdRigidBody:
    name: str
    bone: int
    group: int
    no_collision_mask: int
    shape: int                      # 0 = 球, 1 = 箱, 2 = カプセル
    size: tuple[float, float, float]
    position: np.ndarray            # 右手系に変換済み
    rotation: tuple[float, float, float]
    mass: float
    linear_damping: float
    angular_damping: float
    restitution: float
    friction: float
    mode: int                       # 0 = ボーン追従, 1 = 物理演算, 2 = 物理＋ボーン位置合わせ


@dataclass
class MmdJoint:
    name: str
    kind: int
    rigid_a: int
    rigid_b: int
    position: np.ndarray            # 右手系に変換済み
    rotation: tuple[float, float, float]
    position_min: tuple[float, float, float]
    position_max: tuple[float, float, float]
    rotation_min: tuple[float, float, float]
    rotation_max: tuple[float, float, float]
    spring_position: tuple[float, float, float]
    spring_rotation: tuple[float, float, float]


@dataclass
class MmdModel:
    name: str
    path: Path
    vertices: np.ndarray            # (N, 8) float32: 位置xyz, 法線xyz, UV
    edge_scale: np.ndarray          # (N,) float32
    bone_indices: np.ndarray        # (N, 4) int32（使わない枠は -1）
    bone_weights: np.ndarray        # (N, 4) float32
    sdef: np.ndarray | None         # (N, 9) float32: C, R0, R1（SDEF でない頂点は 0）
    indices: np.ndarray             # (M*3,) uint32
    materials: list[MmdMaterial]
    textures: list[str]             # モデルファイルからの相対パス（MMD の表記のまま）
    bones: list[MmdBone] = field(default_factory=list)
    morphs: list[MmdMorph] = field(default_factory=list)
    rigid_bodies: list[MmdRigidBody] = field(default_factory=list)
    joints: list[MmdJoint] = field(default_factory=list)
    comment: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def bbox_min(self) -> np.ndarray:
        return self.vertices[:, :3].min(axis=0)

    @property
    def bbox_max(self) -> np.ndarray:
        return self.vertices[:, :3].max(axis=0)


def flip_z(v) -> np.ndarray:
    a = np.array(v, dtype=np.float32)
    a[..., 2] *= -1
    return a


def reverse_winding(indices: np.ndarray) -> np.ndarray:
    tri = indices.reshape(-1, 3)
    return tri[:, [0, 2, 1]].reshape(-1).astype(np.uint32)
