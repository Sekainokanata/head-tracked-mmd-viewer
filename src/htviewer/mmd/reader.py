"""リトルエンディアンのバイナリ読み取り補助。"""

from __future__ import annotations

import struct

import numpy as np


class ParseError(Exception):
    pass


_SIGNED = {1: "b", 2: "h", 4: "i"}
_UNSIGNED = {1: "B", 2: "H", 4: "i"}  # PMX の頂点インデックスは 4 バイトのときだけ符号付き


class Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def remaining(self) -> int:
        return len(self.data) - self.pos

    def eof(self) -> bool:
        return self.pos >= len(self.data)

    def unpack(self, fmt: str):
        fmt = "<" + fmt
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise ParseError(f"ファイルが途中で終わっています（位置 {self.pos}）")
        vals = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return vals

    def u8(self) -> int:
        return self.unpack("B")[0]

    def i8(self) -> int:
        return self.unpack("b")[0]

    def u16(self) -> int:
        return self.unpack("H")[0]

    def i32(self) -> int:
        return self.unpack("i")[0]

    def u32(self) -> int:
        return self.unpack("I")[0]

    def f32(self) -> float:
        return self.unpack("f")[0]

    def vec(self, n: int) -> tuple[float, ...]:
        return self.unpack(f"{n}f")

    def bytes(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise ParseError(f"ファイルが途中で終わっています（位置 {self.pos}）")
        b = self.data[self.pos:self.pos + n]
        self.pos += n
        return b

    def array(self, dtype, count: int) -> np.ndarray:
        dt = np.dtype(dtype)
        n = dt.itemsize * count
        out = np.frombuffer(self.bytes(n), dtype=dt, count=count)
        return out

    def index(self, size: int, vertex: bool = False) -> int:
        fmt = (_UNSIGNED if vertex else _SIGNED)[size]
        return self.unpack(fmt)[0]

    def fixed_sjis(self, n: int) -> str:
        """PMD の固定長 Shift_JIS 文字列（NUL 以降は無視）。"""
        raw = self.bytes(n).split(b"\x00", 1)[0]
        return raw.decode("cp932", errors="replace")
