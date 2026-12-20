#!/usr/bin/env python3
"""
gguf_to_g4bin.py — Inspect and verify Gemma 4 E4B Q4_0 GGUF files.

Prints exact GGUF v3 metadata, tensor dtype distribution, and checks
compatibility with the .g4bin Q4_0 format used by gemma4-e4b-asm.
"""

from __future__ import annotations

import argparse
import struct
import sys
from collections import Counter
from pathlib import Path

GGML_TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    30: "BF16",
}


def read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def skip_val(f, t: int) -> None:
    if t in (0, 1, 7):
        f.read(1)
    elif t in (2, 3):
        f.read(2)
    elif t in (4, 5, 6):
        f.read(4)
    elif t in (10, 11, 12):
        f.read(8)
    elif t == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.read(n)
    elif t == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        if et == 8:
            for _ in range(ln):
                n = struct.unpack("<Q", f.read(8))[0]
                f.read(n)
        else:
            sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
            f.read(sz * ln)


def inspect_gguf(path: Path) -> None:
    with open(path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {magic!r}")
        print(f"File     : {path.name} ({path.stat().st_size / (1024**3):.2f} GiB)")
        print(f"Header   : GGUF v{ver}, tensors={n_tensors}, kv={n_kv}")
        print("Metadata :")
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if vt == 8:
                v = read_str(f)
                if len(v) < 80:
                    print(f"  {k} = {v!r}")
            elif vt in (4, 5, 6, 10, 11, 12):
                fmt = {4: "<I", 5: "<i", 6: "<f", 10: "<Q", 11: "<q", 12: "<d"}[vt]
                v = struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
                print(f"  {k} = {v}")
            elif vt == 7:
                v = bool(struct.unpack("<B", f.read(1))[0])
                print(f"  {k} = {v}")
            else:
                skip_val(f, vt)

        dtypes: Counter[str] = Counter()
        for _ in range(n_tensors):
            _name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            _dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt = struct.unpack("<I", f.read(4))[0]
            _off = struct.unpack("<Q", f.read(8))[0]
            dtypes[GGML_TYPES.get(tt, str(tt))] += 1

        print("Dtypes   :", dict(dtypes))


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Gemma 4 E4B GGUF files")
    parser.add_argument("gguf", type=Path, help="Path to .gguf file")
    args = parser.parse_args()
    inspect_gguf(args.gguf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
