"""設定ファイルの読み込みと保存。

config/default.toml を読み、config/user.toml があれば上書きする。
保存は user.toml にだけ行う（default.toml は変更しない）。
"""

from __future__ import annotations

import copy
import threading
import tomllib
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DEFAULT_PATH = CONFIG_DIR / "default.toml"
USER_PATH = CONFIG_DIR / "user.toml"
MODELS_DIR = PROJECT_ROOT / "models"

_lock = threading.Lock()


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    """`cfg.get("camera.width")` または `cfg["camera"]["width"]` で値を読む。"""

    def __init__(self, data: dict, user: dict, user_path: Path | None = USER_PATH):
        self.data = data
        self._user = user
        self._user_path = user_path

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def save_user(self, updates: dict) -> None:
        """updates を設定と user.toml の両方に反映する。"""
        with _lock:
            self._user = deep_merge(self._user, updates)
            self.data = deep_merge(self.data, updates)
            if self._user_path is not None:
                self._user_path.parent.mkdir(parents=True, exist_ok=True)
                self._user_path.write_text(dump_toml(self._user), encoding="utf-8")


def load_config(default_path: Path = DEFAULT_PATH, user_path: Path = USER_PATH) -> Config:
    with open(default_path, "rb") as f:
        data = tomllib.load(f)
    user: dict = {}
    if user_path.exists():
        with open(user_path, "rb") as f:
            user = tomllib.load(f)
    return Config(deep_merge(data, user), user, user_path)


# ---- 最小限の TOML 書き出し（標準ライブラリには書き出し機能が無いため） ----

def _key(k: str) -> str:
    if k and all(c.isalnum() or c in "-_" for c in k) and k.isascii():
        return k
    return _value(k)


def _value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        esc = v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{esc}"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    raise TypeError(f"TOML に書き出せない型です: {type(v)}")


def dump_toml(data: dict) -> str:
    lines: list[str] = []

    def table(d: dict, path: list[str]) -> None:
        scalars = {k: v for k, v in d.items() if not isinstance(v, dict)}
        tables = {k: v for k, v in d.items() if isinstance(v, dict)}
        if path and scalars:
            lines.append(f"[{'.'.join(_key(p) for p in path)}]")
        for k, v in scalars.items():
            lines.append(f"{_key(k)} = {_value(v)}")
        if scalars:
            lines.append("")
        for k, v in tables.items():
            table(v, path + [k])

    table(data, [])
    return "\n".join(lines).rstrip() + "\n"
