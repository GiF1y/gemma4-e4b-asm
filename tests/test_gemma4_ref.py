#!/usr/bin/env python3
"""
test_gemma4_ref.py — Validate .g4bin Q4_0 layout, Q4_0 math, and run a pure
NumPy reference forward pass of Gemma 4 E4B (PLE + hybrid sliding/global K=V
+ cross-layer KV sharing + Dual/p-RoPE + QK-norm + GeGLU + softcap).
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from export_gemma4_q4 import (
    G4BIN_HEADER_BYTES,
    G4BIN_MAGIC,
    G4BIN_VERSION,
    G4L_BYTES,
    G4L_FLAG_GLOBAL,
    G4L_FLAG_HAS_PLE,
    G4L_FLAG_KV_SHARED,
    G4L_FLAG_K_EQ_V,
    G4PLE_BYTES,
    G4_FLAG_RMS_PLUS_ONE,
    Q4_0_BLOCK_BYTES,
    Q4_0_BLOCK_ELEMS,
    dequantize_q4_0,
    quantize_q4_0,
)


def parse_header(buf: bytes) -> dict:
    assert len(buf) >= G4BIN_HEADER_BYTES
    magic, version, flags, quant_type = struct.unpack_from("<IIII", buf, 0)
    assert magic == G4BIN_MAGIC, f"Bad magic: {hex(magic)}"
    assert version == G4BIN_VERSION, f"Bad version: {version}"
    (
        dim,
        intermediate,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        global_head_dim,
        n_kv_heads_global,
    ) = struct.unpack_from("<IIIIIIII", buf, 16)
    vocab_size, max_seq_len, sliding_window, n_kv_shared = struct.unpack_from("<IIII", buf, 48)
    (
        ple_dim,
        rms_eps,
        rope_local_theta,
        rope_global_theta,
        rope_global_partial,
        final_softcap,
        attn_softcap,
        embed_scale,
    ) = struct.unpack_from("<Ifffffff", buf, 64)
    bos_id, eos_id_1, eos_id_2, think_id = struct.unpack_from("<IIII", buf, 96)
    (
        off_tokenizer,
        off_embed,
        off_layer_table,
        off_final_norm,
        off_lm_head,
        off_ple_model_in,
        off_ple_model_proj,
        off_ple_model_norm,
        file_size,
        bytes_tokenizer,
    ) = struct.unpack_from("<QQQQQQQQQQ", buf, 112)
    return locals()


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float, plus_one: bool) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, dtype=np.float32) + np.float32(eps))
    scale = (1.0 + w) if plus_one else w
    return (x / rms) * scale


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    k = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(k * (x + 0.044715 * x * x * x)))


def softcap(x: np.ndarray, cap: float) -> np.ndarray:
    if cap <= 0.0:
        return x
    return cap * np.tanh(x / cap)


def apply_rope(vec: np.ndarray, head_dim: int, rotary_dim: int, pos: int, theta: float) -> np.ndarray:
    out = vec.copy()
    half = rotary_dim // 2
    if half == 0:
        return out
    freqs = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / rotary_dim))
    angles = pos * freqs
    c = np.cos(angles)
    s = np.sin(angles)
    n_heads = vec.shape[0] // head_dim
    for h in range(n_heads):
        base = h * head_dim
        x1 = out[base : base + half].copy()
        x2 = out[base + half : base + rotary_dim].copy()
        out[base : base + half] = x1 * c - x2 * s
        out[base + half : base + rotary_dim] = x1 * s + x2 * c
    return out


def softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    e = np.exp(x - m)
    return e / np.sum(e)


def read_q4(data: bytes, off: int, rows: int, cols: int) -> np.ndarray:
    nbytes = rows * (cols // Q4_0_BLOCK_ELEMS) * Q4_0_BLOCK_BYTES
    return dequantize_q4_0(data[off : off + nbytes], rows, cols)


def read_f32(data: bytes, off: int, count: int) -> np.ndarray:
    return np.frombuffer(data, dtype=np.float32, count=count, offset=off).copy()


def test_q4_roundtrip() -> None:
    rng = np.random.default_rng(123)
    x = (rng.standard_normal((16, 128)) * 0.5).astype(np.float32)
    q = quantize_q4_0(x)
    y = dequantize_q4_0(q, 16, 128)
    max_err = float(np.max(np.abs(x - y)))
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    assert len(q) == 16 * (128 // 32) * 18
    assert max_err < 0.25, f"Q4_0 max_err too high: {max_err}"
    print(f"[PASS] Q4_0 round-trip: bytes={len(q)}, max_err={max_err:.5f}, rmse={rmse:.5f}")


def run_forward(path: Path, tokens: List[int]) -> np.ndarray:
    data = path.read_bytes()
    h = parse_header(data)
    assert h["file_size"] == len(data), f"file_size mismatch: hdr={h['file_size']} actual={len(data)}"
    assert h["off_embed"] % 64 == 0
    assert h["off_layer_table"] % 64 == 0

    dim = h["dim"]
    inter = h["intermediate"]
    n_layers = h["n_layers"]
    n_heads = h["n_heads"]
    vocab = h["vocab_size"]
    ple_dim = h["ple_dim"]
    eps = h["rms_eps"]
    plus_one = bool(h["flags"] & G4_FLAG_RMS_PLUS_ONE)

    embed = read_q4(data, h["off_embed"], vocab, dim)
    final_norm = read_f32(data, h["off_final_norm"], dim)

    kv_cache_k: Dict[int, List[np.ndarray]] = {}
    kv_cache_v: Dict[int, List[np.ndarray]] = {}

    logits = np.zeros(vocab, dtype=np.float32)
    for pos, tok in enumerate(tokens):
        x = embed[tok] * np.float32(h["embed_scale"])
        for i in range(n_layers):
            ld_off = h["off_layer_table"] + i * G4L_BYTES
            (
                lflags,
                kv_src,
                hd,
                nkvh,
                off_in_norm,
                off_post_attn,
                off_pre_ffn,
                off_post_ffn,
                off_q_norm,
                off_k_norm,
                off_wq,
                off_wk,
                off_wv,
                off_wo,
                off_wgate,
                off_wup,
                off_wdown,
                off_ple_block,
            ) = struct.unpack_from("<IIIIQQQQQQQQQQQQQQ", data, ld_off)

            is_global = bool(lflags & G4L_FLAG_GLOBAL)
            is_shared = bool(lflags & G4L_FLAG_KV_SHARED)
            k_eq_v = bool(lflags & G4L_FLAG_K_EQ_V)
            rotary_dim = int(hd * h["rope_global_partial"]) if is_global else hd
            theta = h["rope_global_theta"] if is_global else h["rope_local_theta"]

            # Pre-attention norm + QKV
            xb = rmsnorm(x, read_f32(data, off_in_norm, dim), eps, plus_one)
            q = read_q4(data, off_wq, n_heads * hd, dim) @ xb
            if off_q_norm:
                qn = read_f32(data, off_q_norm, hd)
                for hh in range(n_heads):
                    q[hh * hd : (hh + 1) * hd] = rmsnorm(q[hh * hd : (hh + 1) * hd], qn, eps, plus_one)
            q = apply_rope(q, hd, rotary_dim, pos, theta)

            if not is_shared:
                k = read_q4(data, off_wk, nkvh * hd, dim) @ xb
                if off_k_norm:
                    kn = read_f32(data, off_k_norm, hd)
                    for hh in range(nkvh):
                        k[hh * hd : (hh + 1) * hd] = rmsnorm(k[hh * hd : (hh + 1) * hd], kn, eps, plus_one)
                k = apply_rope(k, hd, rotary_dim, pos, theta)
                v = k.copy() if k_eq_v else (read_q4(data, off_wv, nkvh * hd, dim) @ xb)
                kv_cache_k.setdefault(i, []).append(k)
                kv_cache_v.setdefault(i, []).append(v)

            k_hist = kv_cache_k[kv_src]
            v_hist = kv_cache_v[kv_src]
            win = len(k_hist) if is_global else h["sliding_window"]
            start = max(0, len(k_hist) - win)

            attn_out = np.zeros(n_heads * hd, dtype=np.float32)
            group = n_heads // nkvh
            inv_sqrt_d = 1.0 / math.sqrt(hd)
            for hh in range(n_heads):
                kvh = hh // group
                qh = q[hh * hd : (hh + 1) * hd]
                scores = np.array(
                    [float(np.dot(qh, k_hist[t][kvh * hd : (kvh + 1) * hd])) * inv_sqrt_d for t in range(start, len(k_hist))],
                    dtype=np.float32,
                )
                probs = softmax(scores)
                acc = np.zeros(hd, dtype=np.float32)
                for j, t in enumerate(range(start, len(k_hist))):
                    acc += probs[j] * v_hist[t][kvh * hd : (kvh + 1) * hd]
                attn_out[hh * hd : (hh + 1) * hd] = acc

            proj = read_q4(data, off_wo, dim, n_heads * hd) @ attn_out
            x = x + rmsnorm(proj, read_f32(data, off_post_attn, dim), eps, plus_one)

            # GeGLU FFN
            xb = rmsnorm(x, read_f32(data, off_pre_ffn, dim), eps, plus_one)
            gate = read_q4(data, off_wgate, inter, dim) @ xb
            up = read_q4(data, off_wup, inter, dim) @ xb
            ffn = read_q4(data, off_wdown, dim, inter) @ (gelu_tanh(gate) * up)
            x = x + rmsnorm(ffn, read_f32(data, off_post_ffn, dim), eps, plus_one)

            # PLE block
            if (lflags & G4L_FLAG_HAS_PLE) and off_ple_block:
                off_ptab, off_pgate, off_pproj, off_pnorm, pscale, _ = struct.unpack_from("<QQQQfI", data, off_ple_block)
                pg = read_q4(data, off_pgate, ple_dim, dim) @ x
                ptok = read_q4(data, off_ptab, vocab, ple_dim)[tok]
                pout = read_q4(data, off_pproj, dim, ple_dim) @ (gelu_tanh(pg) * ptok)
                x = x + rmsnorm(pout, read_f32(data, off_pnorm, dim), eps, plus_one) * np.float32(pscale)

        x = rmsnorm(x, final_norm, eps, plus_one)
        logits = softcap(embed @ x, h["final_softcap"])

    assert np.all(np.isfinite(logits)), "Non-finite logits!"
    return logits


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python tests/test_gemma4_ref.py <model.g4bin>")
        return 1

    model_path = Path(sys.argv[1])
    test_q4_roundtrip()

    logits = run_forward(model_path, tokens=[2, 65, 66, 67])
    top1 = int(np.argmax(logits))
    print(
        f"[PASS] .g4bin Gemma 4 E4B-topology forward pass OK: "
        f"vocab={logits.shape[0]}, min={logits.min():.4f}, max={logits.max():.4f}, top1={top1}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
