#!/usr/bin/env python3
"""
export_gemma4_q4.py — Export Gemma 4 E4B (Hugging Face safetensors) to .g4bin Q4_0.

Matches the Q4_0 FP16-scale block format used by alesha-pro/llm.asm:
  - Block size: 32 weights -> 18 bytes:
      [0..1]  : IEEE-754 float16 scale d
      [2..17] : 16 packed bytes (low nibble = even idx, high nibble = odd idx)
                dequant: w = (nibble - 8) * float32(d)
  - All tensors are 64-byte aligned in the output .g4bin file.
  - Vision / audio towers are stripped so the binary stays text-only and fits
    comfortably on a <=16 GB USB flash drive (~4.5-5.5 GB for Gemma 4 E4B Q4_0).

Usage:
  # Convert a downloaded Hugging Face Gemma 4 E4B directory:
  python tools/export_gemma4_q4.py --hf-dir ./models/gemma-4-E4B-it --out ./models/gemma4-e4b-q4.g4bin --max-seq 2048

  # Generate a tiny synthetic Gemma 4 E4B-topology model for testing:
  python tools/export_gemma4_q4.py --synthetic --out ./build/test_gemma4_q4.g4bin
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ----------------------------------------------------------------------------
# Binary format constants (MUST match include/gemma4.inc)
# ----------------------------------------------------------------------------
G4BIN_MAGIC = 0x4D423447  # "G4BM"
G4BIN_VERSION = 1
G4BIN_HEADER_BYTES = 256
G4L_BYTES = 128
G4PLE_BYTES = 40
Q4_0_BLOCK_ELEMS = 32
Q4_0_BLOCK_BYTES = 18

G4_FLAG_TIED_EMB = 1 << 0
G4_FLAG_QK_NORM = 1 << 1
G4_FLAG_POST_NORM = 1 << 2
G4_FLAG_K_EQ_V_GLOBAL = 1 << 3
G4_FLAG_PLE = 1 << 4
G4_FLAG_Q4_0 = 1 << 5
G4_FLAG_Q4_PLE = 1 << 6
G4_FLAG_LOGIT_SOFTCAP = 1 << 7
G4_FLAG_RMS_PLUS_ONE = 1 << 8

G4L_FLAG_GLOBAL = 1 << 0
G4L_FLAG_KV_SHARED = 1 << 1
G4L_FLAG_K_EQ_V = 1 << 2
G4L_FLAG_HAS_PLE = 1 << 3


# ----------------------------------------------------------------------------
# Q4_0 Quantization / Dequantization (exact llm.asm layout)
# ----------------------------------------------------------------------------
def quantize_q4_0(arr: np.ndarray) -> bytes:
    """Quantize a 2D float32 array [rows, cols] (cols % 32 == 0) into Q4_0 bytes."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"Q4_0 expects 2D array, got shape {a.shape}")
    rows, cols = a.shape
    if cols % Q4_0_BLOCK_ELEMS != 0:
        raise ValueError(f"cols ({cols}) must be a multiple of {Q4_0_BLOCK_ELEMS}")

    n_blocks = rows * (cols // Q4_0_BLOCK_ELEMS)
    blocks = a.reshape(n_blocks, Q4_0_BLOCK_ELEMS)

    amax = np.max(np.abs(blocks), axis=1)
    # Signed 4-bit stored biased by +8 -> range [-8, +7] mapped to [0, 15]
    d_f32 = amax / 7.0
    d_f16 = d_f32.astype(np.float16)
    d_eff = d_f16.astype(np.float32)

    inv_d = np.where(d_eff > 0.0, 1.0 / np.where(d_eff > 0.0, d_eff, 1.0), 0.0)[:, None]
    q = np.rint(blocks * inv_d).astype(np.int32)
    q = np.clip(q + 8, 0, 15).astype(np.uint8)

    # Pack low nibble = even index, high nibble = odd index (matches llm.asm)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)

    out = np.empty((n_blocks, Q4_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:18] = packed
    return out.tobytes()


def dequantize_q4_0(data: bytes, rows: int, cols: int) -> np.ndarray:
    """Dequantize Q4_0 bytes back to float32 [rows, cols]."""
    assert cols % Q4_0_BLOCK_ELEMS == 0
    n_blocks = rows * (cols // Q4_0_BLOCK_ELEMS)
    raw = np.frombuffer(data, dtype=np.uint8).reshape(n_blocks, Q4_0_BLOCK_BYTES)
    d = raw[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n_blocks, 1)
    packed = raw[:, 2:18]
    lo = (packed & 0x0F).astype(np.int32) - 8
    hi = ((packed >> 4) & 0x0F).astype(np.int32) - 8
    vals = np.empty((n_blocks, Q4_0_BLOCK_ELEMS), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    return (vals * d).reshape(rows, cols)


def align_up(offset: int, align: int = 64) -> int:
    return (offset + align - 1) & ~(align - 1)


def pad_to(f, align: int = 64) -> int:
    pos = f.tell()
    target = align_up(pos, align)
    if target > pos:
        f.write(b"\x00" * (target - pos))
    return target


def write_tensor_f32(f, arr: np.ndarray) -> int:
    off = pad_to(f, 64)
    f.write(np.asarray(arr, dtype=np.float32).tobytes())
    return off


def write_tensor_q4(f, arr: np.ndarray) -> int:
    off = pad_to(f, 64)
    f.write(quantize_q4_0(arr))
    return off


def pack_tokenizer_table(pieces: List[Tuple[bytes, float]]) -> bytes:
    """Simple length-prefixed UTF-8 vocab table (zero external libs needed at runtime)."""
    buf = bytearray(struct.pack("<I", len(pieces)))
    for raw, score in pieces:
        if len(raw) > 65535:
            raw = raw[:65535]
        buf += struct.pack("<H", len(raw))
        buf += raw
        buf += struct.pack("<f", float(score))
    return bytes(buf)


def pack_header(cfg: dict) -> bytes:
    """Pack the 256-byte G4BIN header cleanly field-by-field matching gemma4.inc."""
    hdr = bytearray(G4BIN_HEADER_BYTES)
    struct.pack_into("<IIII", hdr, 0, G4BIN_MAGIC, G4BIN_VERSION, cfg["flags"], cfg["quant_type"])
    struct.pack_into(
        "<IIIIIIII",
        hdr,
        16,
        cfg["dim"],
        cfg["intermediate"],
        cfg["n_layers"],
        cfg["n_heads"],
        cfg["n_kv_heads"],
        cfg["head_dim"],
        cfg["global_head_dim"],
        cfg["n_kv_heads_global"],
    )
    struct.pack_into(
        "<IIII",
        hdr,
        48,
        cfg["vocab_size"],
        cfg["max_seq_len"],
        cfg["sliding_window"],
        cfg["n_kv_shared"],
    )
    struct.pack_into(
        "<Ifffffff",
        hdr,
        64,
        cfg["ple_dim"],
        float(cfg["rms_eps"]),
        float(cfg["rope_local_theta"]),
        float(cfg["rope_global_theta"]),
        float(cfg["rope_global_partial"]),
        float(cfg["final_softcap"]),
        float(cfg["attn_softcap"]),
        float(cfg["embed_scale"]),
    )
    struct.pack_into(
        "<IIII",
        hdr,
        96,
        cfg["bos_id"],
        cfg["eos_id_1"],
        cfg["eos_id_2"],
        cfg["think_id"],
    )
    struct.pack_into(
        "<QQQQQQQQQQ",
        hdr,
        112,
        cfg["off_tokenizer"],
        cfg["off_embed"],
        cfg["off_layer_table"],
        cfg["off_final_norm"],
        cfg["off_lm_head"],
        cfg["off_ple_model_in"],
        cfg["off_ple_model_proj"],
        cfg["off_ple_model_norm"],
        cfg["file_size"],
        cfg["bytes_tokenizer"],
    )
    return bytes(hdr)


def compute_kv_sources(layer_types: List[str], n_kv_shared: int) -> List[int]:
    """Map each layer index to the layer index owning its KV cache."""
    n_layers = len(layer_types)
    first_shared = n_layers - n_kv_shared if n_kv_shared > 0 else n_layers
    last_of_type: Dict[str, int] = {}
    sources: List[int] = []
    for i, ltype in enumerate(layer_types):
        if i < first_shared:
            sources.append(i)
            last_of_type[ltype] = i
        else:
            sources.append(last_of_type.get(ltype, i))
    return sources


# ----------------------------------------------------------------------------
# Synthetic Gemma 4 E4B-topology generator (for instant offline testing)
# ----------------------------------------------------------------------------
def export_synthetic(out_path: Path, seed: int = 42, max_seq: int = 128) -> dict:
    rng = np.random.default_rng(seed)

    dim = 64
    intermediate = 128
    n_layers = 6
    n_heads = 4
    n_kv_heads = 2
    head_dim = 32
    global_head_dim = 32
    n_kv_heads_global = 1
    vocab_size = 256
    sliding_window = 16
    n_kv_shared = 2  # last 2 layers share KV with nearest earlier same-type layer
    ple_dim = 32

    # 5 sliding + 1 global pattern (matching Gemma 4 hybrid style)
    layer_types = ["sliding_attention", "sliding_attention", "global_attention",
                   "sliding_attention", "sliding_attention", "global_attention"]
    kv_sources = compute_kv_sources(layer_types, n_kv_shared)

    def rand_mat(r: int, c: int, scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal((r, c)) * scale).astype(np.float32)

    def rand_norm(n: int) -> np.ndarray:
        return (rng.standard_normal(n) * 0.05).astype(np.float32)

    # Tiny byte-level vocab table (0..255)
    pieces = [(bytes([i]), -float(i) * 0.01) for i in range(vocab_size)]
    tok_bytes = pack_tokenizer_table(pieces)

    flags = (
        G4_FLAG_TIED_EMB
        | G4_FLAG_QK_NORM
        | G4_FLAG_POST_NORM
        | G4_FLAG_K_EQ_V_GLOBAL
        | G4_FLAG_PLE
        | G4_FLAG_Q4_0
        | G4_FLAG_Q4_PLE
        | G4_FLAG_LOGIT_SOFTCAP
        | G4_FLAG_RMS_PLUS_ONE
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"\x00" * G4BIN_HEADER_BYTES)

        off_tok = pad_to(f, 64)
        f.write(tok_bytes)

        off_embed = write_tensor_q4(f, rand_mat(vocab_size, dim, 0.25))
        off_final_norm = write_tensor_f32(f, rand_norm(dim))

        # Reserve layer descriptor table + PLE descriptor table
        off_layer_table = pad_to(f, 64)
        f.write(b"\x00" * (n_layers * G4L_BYTES))
        off_ple_table = pad_to(f, 64)
        f.write(b"\x00" * (n_layers * G4PLE_BYTES))

        layer_descs = bytearray(n_layers * G4L_BYTES)
        ple_descs = bytearray(n_layers * G4PLE_BYTES)

        for i in range(n_layers):
            is_global = layer_types[i] == "global_attention"
            is_shared = kv_sources[i] != i
            k_eq_v = is_global
            hd = global_head_dim if is_global else head_dim
            nkvh = n_kv_heads_global if is_global else n_kv_heads

            lflags = G4L_FLAG_HAS_PLE
            if is_global:
                lflags |= G4L_FLAG_GLOBAL
            if is_shared:
                lflags |= G4L_FLAG_KV_SHARED
            if k_eq_v:
                lflags |= G4L_FLAG_K_EQ_V

            off_in_norm = write_tensor_f32(f, rand_norm(dim))
            off_post_attn = write_tensor_f32(f, rand_norm(dim))
            off_pre_ffn = write_tensor_f32(f, rand_norm(dim))
            off_post_ffn = write_tensor_f32(f, rand_norm(dim))
            off_q_norm = write_tensor_f32(f, rand_norm(hd))
            off_k_norm = write_tensor_f32(f, rand_norm(hd))

            off_wq = write_tensor_q4(f, rand_mat(n_heads * hd, dim))
            off_wk = 0 if is_shared else write_tensor_q4(f, rand_mat(nkvh * hd, dim))
            off_wv = 0 if (is_shared or k_eq_v) else write_tensor_q4(f, rand_mat(nkvh * hd, dim))
            off_wo = write_tensor_q4(f, rand_mat(dim, n_heads * hd))

            off_wgate = write_tensor_q4(f, rand_mat(intermediate, dim))
            off_wup = write_tensor_q4(f, rand_mat(intermediate, dim))
            off_wdown = write_tensor_q4(f, rand_mat(dim, intermediate))

            # Per-Layer Embedding (PLE) block
            off_ptab = write_tensor_q4(f, rand_mat(vocab_size, ple_dim, 0.2))
            off_pgate = write_tensor_q4(f, rand_mat(ple_dim, dim))
            off_pproj = write_tensor_q4(f, rand_mat(dim, ple_dim))
            off_pnorm = write_tensor_f32(f, rand_norm(dim))

            ple_off = off_ple_table + i * G4PLE_BYTES
            struct.pack_into(
                "<QQQQfI",
                ple_descs,
                i * G4PLE_BYTES,
                off_ptab,
                off_pgate,
                off_pproj,
                off_pnorm,
                1.0 / math.sqrt(2.0),
                0,
            )

            struct.pack_into(
                "<IIIIQQQQQQQQQQQQQQ",
                layer_descs,
                i * G4L_BYTES,
                lflags,
                kv_sources[i],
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
                ple_off,
            )

        file_size = pad_to(f, 64)

        # Backfill tables & header
        f.seek(off_layer_table)
        f.write(layer_descs)
        f.seek(off_ple_table)
        f.write(ple_descs)

        cfg = {
            "flags": flags,
            "quant_type": 1,  # Q4_0
            "dim": dim,
            "intermediate": intermediate,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "global_head_dim": global_head_dim,
            "n_kv_heads_global": n_kv_heads_global,
            "vocab_size": vocab_size,
            "max_seq_len": max_seq,
            "sliding_window": sliding_window,
            "n_kv_shared": n_kv_shared,
            "ple_dim": ple_dim,
            "rms_eps": 1e-6,
            "rope_local_theta": 10000.0,
            "rope_global_theta": 1000000.0,
            "rope_global_partial": 0.25,
            "final_softcap": 30.0,
            "attn_softcap": 0.0,
            "embed_scale": math.sqrt(dim),
            "bos_id": 2,
            "eos_id_1": 1,
            "eos_id_2": 106,
            "think_id": 105,
            "off_tokenizer": off_tok,
            "off_embed": off_embed,
            "off_layer_table": off_layer_table,
            "off_final_norm": off_final_norm,
            "off_lm_head": 0,
            "off_ple_model_in": 0,
            "off_ple_model_proj": 0,
            "off_ple_model_norm": 0,
            "file_size": file_size,
            "bytes_tokenizer": len(tok_bytes),
        }
        f.seek(0)
        f.write(pack_header(cfg))

    return cfg


# ----------------------------------------------------------------------------
# Hugging Face safetensors exporter for real Gemma 4 E4B checkpoints
# ----------------------------------------------------------------------------
def _open_safetensors_map(hf_dir: Path):
    """Map tensor names -> (safetensors file handle helper)."""
    try:
        from safetensors import safe_open  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Install safetensors to convert real HF checkpoints: pip install safetensors"
        ) from exc

    st_files = sorted(hf_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {hf_dir}")

    index: Dict[str, Tuple[Path, str]] = {}
    for sf in st_files:
        with safe_open(str(sf), framework="numpy") as handle:
            for k in handle.keys():
                # Strip vision/audio towers to keep the image text-only & <=16 GB USB friendly
                if any(p in k for p in ("vision_tower", "audio_tower", "multi_modal_projector", "embed_vision", "embed_audio")):
                    continue
                index[k] = (sf, k)
    return safe_open, index


def _find_tensor(index: Dict[str, Tuple[Path, str]], candidates: List[str]) -> Optional[Tuple[Path, str]]:
    for name in candidates:
        if name in index:
            return index[name]
    return None


def export_hf_gemma4(hf_dir: Path, out_path: Path, max_seq: int = 2048) -> dict:
    cfg_path = hf_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {hf_dir}")

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tcfg = raw_cfg.get("text_config", raw_cfg)

    dim = int(tcfg["hidden_size"])
    intermediate = int(tcfg["intermediate_size"])
    n_layers = int(tcfg["num_hidden_layers"])
    n_heads = int(tcfg["num_attention_heads"])
    n_kv_heads = int(tcfg["num_key_value_heads"])
    head_dim = int(tcfg.get("head_dim", dim // n_heads))
    global_head_dim = int(tcfg.get("global_head_dim") or head_dim)
    n_kv_heads_global = int(tcfg.get("num_global_key_value_heads") or n_kv_heads)
    vocab_size = int(tcfg["vocab_size"])
    sliding_window = int(tcfg.get("sliding_window", 512))
    n_kv_shared = int(tcfg.get("num_kv_shared_layers", 0))
    ple_dim = int(tcfg.get("hidden_size_per_layer_input", 0))
    rms_eps = float(tcfg.get("rms_norm_eps", 1e-6))
    final_softcap = float(tcfg.get("final_logit_softcapping") or 0.0)
    attn_softcap = float(tcfg.get("attn_logit_softcapping") or 0.0)

    rope_params = tcfg.get("rope_parameters", {})
    local_rope = rope_params.get("sliding_attention", {}) if isinstance(rope_params, dict) else {}
    global_rope = rope_params.get("full_attention", rope_params.get("global_attention", {})) if isinstance(rope_params, dict) else {}
    rope_local_theta = float(local_rope.get("rope_theta", tcfg.get("rope_local_base_freq", 10000.0)))
    rope_global_theta = float(global_rope.get("rope_theta", tcfg.get("rope_theta", 1000000.0)))
    rope_global_partial = float(global_rope.get("partial_rotary_factor", 0.25))

    layer_types = tcfg.get("layer_types")
    if not layer_types:
        layer_types = ["global_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(n_layers)]
    kv_sources = compute_kv_sources(layer_types, n_kv_shared)

    safe_open, index = _open_safetensors_map(hf_dir)

    def load_np(candidates: List[str], required: bool = True) -> Optional[np.ndarray]:
        hit = _find_tensor(index, candidates)
        if hit is None:
            if required:
                raise KeyError(f"Missing required tensor; tried: {candidates}")
            return None
        sf, key = hit
        with safe_open(str(sf), framework="numpy") as h:
            return np.asarray(h.get_tensor(key), dtype=np.float32)

    # Load tokenizer vocabulary (if tokenizer.json exists)
    tok_json = hf_dir / "tokenizer.json"
    pieces: List[Tuple[bytes, float]] = []
    if tok_json.exists():
        tdata = json.loads(tok_json.read_text(encoding="utf-8"))
        vocab_map = tdata.get("model", {}).get("vocab", {})
        if isinstance(vocab_map, dict):
            ordered = sorted(vocab_map.items(), key=lambda kv: kv[1])
            pieces = [(tok.encode("utf-8"), 0.0) for tok, _ in ordered]
        elif isinstance(vocab_map, list):
            for entry in vocab_map:
                pieces.append((str(entry[0]).encode("utf-8"), float(entry[1])))
    if not pieces:
        pieces = [(bytes([i % 256]), 0.0) for i in range(vocab_size)]
    tok_bytes = pack_tokenizer_table(pieces)

    flags = G4_FLAG_TIED_EMB | G4_FLAG_QK_NORM | G4_FLAG_POST_NORM | G4_FLAG_Q4_0
    if tcfg.get("attention_k_eq_v", True):
        flags |= G4_FLAG_K_EQ_V_GLOBAL
    if ple_dim > 0:
        flags |= G4_FLAG_PLE | G4_FLAG_Q4_PLE
    if final_softcap > 0.0:
        flags |= G4_FLAG_LOGIT_SOFTCAP

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"\x00" * G4BIN_HEADER_BYTES)

        off_tok = pad_to(f, 64)
        f.write(tok_bytes)

        emb = load_np(["model.language_model.embed_tokens.weight", "model.embed_tokens.weight"])
        off_embed = write_tensor_q4(f, emb)
        del emb

        fnorm = load_np(["model.language_model.norm.weight", "model.norm.weight"])
        off_final_norm = write_tensor_f32(f, fnorm)

        off_ple_model_in = 0
        off_ple_model_proj = 0
        off_ple_model_norm = 0
        if ple_dim > 0:
            ple_in = load_np(
                ["model.language_model.embed_tokens_per_layer.weight", "model.embed_tokens_per_layer.weight"],
                required=False,
            )
            if ple_in is not None:
                off_ple_model_in = write_tensor_q4(f, ple_in)
                del ple_in
            ple_proj = load_np(
                ["model.language_model.per_layer_model_projection.weight", "model.per_layer_model_projection.weight"],
                required=False,
            )
            if ple_proj is not None:
                off_ple_model_proj = write_tensor_q4(f, ple_proj)
                del ple_proj
            ple_norm = load_np(
                ["model.language_model.per_layer_projection_norm.weight", "model.per_layer_projection_norm.weight"],
                required=False,
            )
            if ple_norm is not None:
                off_ple_model_norm = write_tensor_f32(f, ple_norm)

        off_layer_table = pad_to(f, 64)
        f.write(b"\x00" * (n_layers * G4L_BYTES))
        off_ple_table = pad_to(f, 64)
        f.write(b"\x00" * (n_layers * G4PLE_BYTES)) if ple_dim > 0 else None

        layer_descs = bytearray(n_layers * G4L_BYTES)
        ple_descs = bytearray(n_layers * G4PLE_BYTES) if ple_dim > 0 else bytearray()

        for i in range(n_layers):
            p1 = f"model.language_model.layers.{i}"
            p2 = f"model.layers.{i}"
            is_global = layer_types[i] in ("full_attention", "global_attention")
            is_shared = kv_sources[i] != i
            k_eq_v = is_global and bool(tcfg.get("attention_k_eq_v", True))
            hd = global_head_dim if is_global else head_dim
            nkvh = n_kv_heads_global if is_global else n_kv_heads

            lflags = 0
            if is_global:
                lflags |= G4L_FLAG_GLOBAL
            if is_shared:
                lflags |= G4L_FLAG_KV_SHARED
            if k_eq_v:
                lflags |= G4L_FLAG_K_EQ_V
            if ple_dim > 0:
                lflags |= G4L_FLAG_HAS_PLE

            off_in_norm = write_tensor_f32(f, load_np([f"{p1}.input_layernorm.weight", f"{p2}.input_layernorm.weight"]))
            off_post_attn = write_tensor_f32(f, load_np([f"{p1}.post_attention_layernorm.weight", f"{p2}.post_attention_layernorm.weight"]))
            off_pre_ffn = write_tensor_f32(f, load_np([f"{p1}.pre_feedforward_layernorm.weight", f"{p2}.pre_feedforward_layernorm.weight"]))
            off_post_ffn = write_tensor_f32(f, load_np([f"{p1}.post_feedforward_layernorm.weight", f"{p2}.post_feedforward_layernorm.weight"]))

            qn = load_np([f"{p1}.self_attn.q_norm.weight", f"{p2}.self_attn.q_norm.weight"], required=False)
            kn = load_np([f"{p1}.self_attn.k_norm.weight", f"{p2}.self_attn.k_norm.weight"], required=False)
            off_q_norm = write_tensor_f32(f, qn) if qn is not None else 0
            off_k_norm = write_tensor_f32(f, kn) if kn is not None else 0

            off_wq = write_tensor_q4(f, load_np([f"{p1}.self_attn.q_proj.weight", f"{p2}.self_attn.q_proj.weight"]))
            off_wk = 0 if is_shared else write_tensor_q4(f, load_np([f"{p1}.self_attn.k_proj.weight", f"{p2}.self_attn.k_proj.weight"]))
            off_wv = 0 if (is_shared or k_eq_v) else write_tensor_q4(f, load_np([f"{p1}.self_attn.v_proj.weight", f"{p2}.self_attn.v_proj.weight"]))
            off_wo = write_tensor_q4(f, load_np([f"{p1}.self_attn.o_proj.weight", f"{p2}.self_attn.o_proj.weight"]))

            off_wgate = write_tensor_q4(f, load_np([f"{p1}.mlp.gate_proj.weight", f"{p2}.mlp.gate_proj.weight"]))
            off_wup = write_tensor_q4(f, load_np([f"{p1}.mlp.up_proj.weight", f"{p2}.mlp.up_proj.weight"]))
            off_wdown = write_tensor_q4(f, load_np([f"{p1}.mlp.down_proj.weight", f"{p2}.mlp.down_proj.weight"]))

            ple_off = 0
            if ple_dim > 0:
                pg = load_np([f"{p1}.per_layer_input_gate.weight", f"{p2}.per_layer_input_gate.weight"], required=False)
                pp = load_np([f"{p1}.per_layer_projection.weight", f"{p2}.per_layer_projection.weight"], required=False)
                pn = load_np([f"{p1}.post_per_layer_input_norm.weight", f"{p2}.post_per_layer_input_norm.weight"], required=False)
                if pg is not None and pp is not None and pn is not None:
                    ple_off = off_ple_table + i * G4PLE_BYTES
                    struct.pack_into(
                        "<QQQQfI",
                        ple_descs,
                        i * G4PLE_BYTES,
                        0,  # uses shared global PLE input table (off_ple_model_in)
                        write_tensor_q4(f, pg),
                        write_tensor_q4(f, pp),
                        write_tensor_f32(f, pn),
                        1.0 / math.sqrt(2.0),
                        0,
                    )

            struct.pack_into(
                "<IIIIQQQQQQQQQQQQQQ",
                layer_descs,
                i * G4L_BYTES,
                lflags,
                kv_sources[i],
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
                ple_off,
            )
            print(f"  exported layer {i + 1}/{n_layers} ({'global' if is_global else 'sliding'}{', kv-shared' if is_shared else ''})")

        file_size = pad_to(f, 64)
        f.seek(off_layer_table)
        f.write(layer_descs)
        if ple_dim > 0:
            f.seek(off_ple_table)
            f.write(ple_descs)

        cfg = {
            "flags": flags,
            "quant_type": 1,
            "dim": dim,
            "intermediate": intermediate,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "global_head_dim": global_head_dim,
            "n_kv_heads_global": n_kv_heads_global,
            "vocab_size": vocab_size,
            "max_seq_len": max_seq,
            "sliding_window": sliding_window,
            "n_kv_shared": n_kv_shared,
            "ple_dim": ple_dim,
            "rms_eps": rms_eps,
            "rope_local_theta": rope_local_theta,
            "rope_global_theta": rope_global_theta,
            "rope_global_partial": rope_global_partial,
            "final_softcap": final_softcap,
            "attn_softcap": attn_softcap,
            "embed_scale": math.sqrt(dim),
            "bos_id": int(tcfg.get("bos_token_id", 2)),
            "eos_id_1": int(tcfg.get("eos_token_id", 1)) if isinstance(tcfg.get("eos_token_id", 1), int) else int(tcfg["eos_token_id"][0]),
            "eos_id_2": 106,
            "think_id": 105,
            "off_tokenizer": off_tok,
            "off_embed": off_embed,
            "off_layer_table": off_layer_table,
            "off_final_norm": off_final_norm,
            "off_lm_head": 0,
            "off_ple_model_in": off_ple_model_in,
            "off_ple_model_proj": off_ple_model_proj,
            "off_ple_model_norm": off_ple_model_norm,
            "file_size": file_size,
            "bytes_tokenizer": len(tok_bytes),
        }
        f.seek(0)
        f.write(pack_header(cfg))

    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Gemma 4 E4B to .g4bin Q4_0 format")
    parser.add_argument("--hf-dir", type=Path, help="Path to downloaded Hugging Face Gemma 4 E4B folder")
    parser.add_argument("--out", type=Path, required=True, help="Output .g4bin file path")
    parser.add_argument("--max-seq", type=int, default=2048, help="Max context length (default: 2048 for low RAM)")
    parser.add_argument("--synthetic", action="store_true", help="Generate a tiny synthetic test .g4bin model")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for --synthetic")
    args = parser.parse_args()

    if args.synthetic:
        cfg = export_synthetic(args.out, seed=args.seed, max_seq=args.max_seq)
        print(f"Wrote synthetic Gemma 4 Q4_0 model: {args.out} ({cfg['file_size']:,} bytes)")
        return 0

    if not args.hf_dir:
        parser.error("Provide either --hf-dir <path> or --synthetic")

    cfg = export_hf_gemma4(args.hf_dir, args.out, max_seq=args.max_seq)
    gb = cfg["file_size"] / (1024 ** 3)
    print(f"Exported Gemma 4 E4B Q4_0 model: {args.out} ({gb:.2f} GiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
