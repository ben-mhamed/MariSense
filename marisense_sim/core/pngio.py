"""Minimal PNG writer (grey or RGB, 8 or 16 bit) with no dependencies beyond NumPy."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def _chunk(tag: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)


def write_png(path, img: np.ndarray, level: int = 4) -> None:
    # level 4: noisy images are 4 % larger than with level 6, but written 6 times faster
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim == 2:
        color_type = 0
    elif a.ndim == 3 and a.shape[2] == 3:
        color_type = 2
    else:
        raise ValueError(f"unsupported image shape {a.shape}")
    if a.dtype == np.uint16:
        depth, data = 16, a.astype(">u2")
    elif a.dtype == np.uint8:
        depth, data = 8, a
    else:
        raise ValueError(f"unsupported dtype {a.dtype}")
    h, w = a.shape[:2]
    rows = np.ascontiguousarray(data).view(np.uint8).reshape(h, -1)
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rows], axis=1).tobytes()
    ihdr = struct.pack(">IIBBBBB", w, h, depth, color_type, 0, 0, 0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, level))
                 + _chunk(b"IEND", b""))
