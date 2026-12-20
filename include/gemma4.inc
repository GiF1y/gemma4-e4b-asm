; ============================================================================
; gemma4.inc — Gemma 4 E4B Q4 (.g4bin) binary format & runtime constants
; Pure x86-64 NASM assembly (zero libc, zero external dependencies)
;
; Based on alesha-pro/llm.asm conventions (Linux x86-64 syscalls, Q4_0 block
; layout with FP16 scales, AVX2/SSE2 dual-target support).
; ============================================================================

; --- Linux x86-64 syscall numbers ---
%define SYS_read                0
%define SYS_write               1
%define SYS_close               3
%define SYS_fstat               5
%define SYS_mmap                9
%define SYS_munmap              11
%define SYS_madvise             28
%define SYS_sched_yield         24
%define SYS_clone               56
%define SYS_exit                60
%define SYS_futex               202
%define SYS_sched_getaffinity   204
%define SYS_clock_gettime       228
%define SYS_exit_group          231
%define SYS_openat              257

; --- Linux constants ---
%define AT_FDCWD                -100
%define O_RDONLY                0
%define O_WRONLY_CREAT_TR       0x241
%define MODE_0644               0o644
%define PROT_READ               1
%define PROT_RW                 3
%define MAP_PRIVATE             2
%define MAP_PRIV_ANON           0x22
%define CLOCK_MONOTONIC         1
%define STAT_SIZE               144
%define STAT_ST_SIZE            48

; --- .g4bin v1 Header Layout (256 bytes, little-endian, 64-byte aligned) ---
%define G4BIN_MAGIC             0x4D423447  ; "G4BM"
%define G4BIN_VERSION           1
%define G4BIN_HEADER_BYTES      256

; Header flags
%define G4_FLAG_TIED_EMB        (1 << 0)    ; lm_head tied to embed_tokens
%define G4_FLAG_QK_NORM         (1 << 1)    ; Q and K RMSNorm enabled
%define G4_FLAG_POST_NORM       (1 << 2)    ; post-attn / post-ffn RMSNorm enabled
%define G4_FLAG_K_EQ_V_GLOBAL   (1 << 3)    ; global attention layers use K=V
%define G4_FLAG_PLE             (1 << 4)    ; Per-Layer Embeddings enabled
%define G4_FLAG_Q4_0            (1 << 5)    ; 2D weights quantized in Q4_0 (FP16 scale)
%define G4_FLAG_Q4_PLE          (1 << 6)    ; PLE lookup tables quantized in Q4_0
%define G4_FLAG_LOGIT_SOFTCAP   (1 << 7)    ; final logit soft-capping enabled
%define G4_FLAG_RMS_PLUS_ONE    (1 << 8)    ; RMSNorm uses (1.0 + weight) scaling

; Header field offsets (256 bytes total)
%define G4H_MAGIC               0           ; u32 "G4BM"
%define G4H_VERSION             4           ; u32 = 1
%define G4H_FLAGS               8           ; u32 G4_FLAG_*
%define G4H_QUANT_TYPE          12          ; u32 1 = Q4_0, 2 = Q8_0

%define G4H_DIM                 16          ; u32 hidden_size (E4B: 2560)
%define G4H_INTERMEDIATE        20          ; u32 intermediate_size (MLP FFN)
%define G4H_N_LAYERS            24          ; u32 num_hidden_layers (E4B: 42)
%define G4H_N_HEADS             28          ; u32 num_attention_heads
%define G4H_N_KV_HEADS          32          ; u32 num_key_value_heads (sliding)
%define G4H_HEAD_DIM            36          ; u32 sliding head_dim
%define G4H_GLOBAL_HEAD_DIM     40          ; u32 global head_dim
%define G4H_N_KV_HEADS_GLOBAL   44          ; u32 num_key_value_heads (global)

%define G4H_VOCAB_SIZE          48          ; u32 vocab_size (E4B: 262144)
%define G4H_MAX_SEQ_LEN         52          ; u32 max context length (target: 2048..4096 for low RAM)
%define G4H_SLIDING_WINDOW      56          ; u32 sliding_window (E4B: 512)
%define G4H_N_KV_SHARED         60          ; u32 num_kv_shared_layers (E4B: 18)

%define G4H_PLE_DIM             64          ; u32 hidden_size_per_layer_input (E4B: 256)
%define G4H_RMS_EPS             68          ; f32 rms_norm_eps (e.g. 1e-6)
%define G4H_ROPE_LOCAL_THETA    72          ; f32 sliding-window RoPE base
%define G4H_ROPE_GLOBAL_THETA   76          ; f32 global p-RoPE base

%define G4H_ROPE_GLOBAL_PARTIAL 80          ; f32 fraction of global head_dim rotated (p-RoPE, e.g. 0.25)
%define G4H_FINAL_SOFTCAP       84          ; f32 final_logit_softcapping (0 = off)
%define G4H_ATTN_SOFTCAP        88          ; f32 attn_logit_softcapping (0 = off)
%define G4H_EMBED_SCALE         92          ; f32 embedding scale (sqrt(hidden_size))

%define G4H_BOS_ID              96          ; u32 BOS token id
%define G4H_EOS_ID_1            100         ; u32 EOS token id #1
%define G4H_EOS_ID_2            104         ; u32 EOS token id #2 (<end_of_turn>)
%define G4H_THINK_ID            108         ; u32 optional <|think|> token id

%define G4H_OFF_TOKENIZER       112         ; u64 byte offset of embedded vocab table
%define G4H_OFF_EMBED           120         ; u64 byte offset of embed_tokens [vocab, dim]
%define G4H_OFF_LAYER_TABLE     128         ; u64 byte offset of layer descriptor array
%define G4H_OFF_FINAL_NORM      136         ; u64 byte offset of final RMSNorm [dim] f32
%define G4H_OFF_LM_HEAD         144         ; u64 byte offset of lm_head (0 if tied)
%define G4H_OFF_PLE_MODEL_IN    152         ; u64 byte offset of global PLE input table (if shared)
%define G4H_OFF_PLE_MODEL_PROJ  160         ; u64 byte offset of PLE model projection [n_layers*ple_dim, dim]
%define G4H_OFF_PLE_MODEL_NORM  168         ; u64 byte offset of PLE model projection norm [ple_dim] f32
%define G4H_FILE_SIZE           176         ; u64 total .g4bin file size
%define G4H_BYTES_TOKENIZER     184         ; u64 byte size of tokenizer table
; bytes 192..255 reserved (zeroed)

; --- Per-Layer Descriptor (128 bytes per layer) ---
%define G4L_BYTES               128

; Layer flags
%define G4L_FLAG_GLOBAL         (1 << 0)    ; 1 = global attention, 0 = sliding window
%define G4L_FLAG_KV_SHARED      (1 << 1)    ; 1 = reuses KV cache from kv_source_layer
%define G4L_FLAG_K_EQ_V         (1 << 2)    ; 1 = V projection omitted, V = K
%define G4L_FLAG_HAS_PLE        (1 << 3)    ; 1 = layer has Per-Layer Embedding gating/proj

%define G4L_FLAGS               0           ; u32 G4L_FLAG_*
%define G4L_KV_SOURCE           4           ; u32 index of layer owning KV cache (self if !KV_SHARED)
%define G4L_HEAD_DIM            8           ; u32 active head_dim for this layer
%define G4L_N_KV_HEADS          12          ; u32 active n_kv_heads for this layer

%define G4L_OFF_INPUT_NORM      16          ; u64 f32[dim]
%define G4L_OFF_POST_ATTN_NORM  24          ; u64 f32[dim]
%define G4L_OFF_PRE_FFN_NORM    32          ; u64 f32[dim]
%define G4L_OFF_POST_FFN_NORM   40          ; u64 f32[dim]
%define G4L_OFF_Q_NORM          48          ; u64 f32[head_dim] (0 if none)
%define G4L_OFF_K_NORM          56          ; u64 f32[head_dim] (0 if none)

%define G4L_OFF_WQ              64          ; u64 Q4_0/Q8_0 [n_heads*head_dim, dim]
%define G4L_OFF_WK              72          ; u64 Q4_0/Q8_0 [n_kv_heads*head_dim, dim] (0 if KV_SHARED)
%define G4L_OFF_WV              80          ; u64 Q4_0/Q8_0 [n_kv_heads*head_dim, dim] (0 if KV_SHARED or K_EQ_V)
%define G4L_OFF_WO              88          ; u64 Q4_0/Q8_0 [dim, n_heads*head_dim]

%define G4L_OFF_W_GATE          96          ; u64 Q4_0/Q8_0 [intermediate, dim] (GeGLU gate)
%define G4L_OFF_W_UP            104         ; u64 Q4_0/Q8_0 [intermediate, dim] (GeGLU up)
%define G4L_OFF_W_DOWN          112         ; u64 Q4_0/Q8_0 [dim, intermediate]

%define G4L_OFF_PLE_BLOCK       120         ; u64 offset of 40-byte PLE descriptor (0 if !HAS_PLE)

; --- Per-Layer PLE Descriptor (40 bytes) ---
%define G4PLE_BYTES             40
%define G4PLE_OFF_TABLE         0           ; u64 Q4_0/Q8_0 [vocab, ple_dim] (per-layer token table)
%define G4PLE_OFF_GATE          8           ; u64 Q4_0/Q8_0 [ple_dim, dim] (per_layer_input_gate)
%define G4PLE_OFF_PROJ          16          ; u64 Q4_0/Q8_0 [dim, ple_dim] (per_layer_projection)
%define G4PLE_OFF_POST_NORM     24          ; u64 f32[dim] (post_per_layer_input_norm)
%define G4PLE_SCALE             32          ; f32 residual scale (e.g. 1/sqrt(2))
%define G4PLE_RESERVED          36          ; u32 = 0

; --- Q4_0 Block Format (matching llm.asm FP16-scale layout) ---
; Each block of 32 weights is 18 bytes:
;   [0..1]   : IEEE-754 fp16 scale d
;   [2..17]  : 16 packed bytes (32 x 4-bit unsigned nibbles; val = (nibble - 8) * d)
; Row stride for K elements (K multiple of 32): (K / 32) * 18 bytes = K/2 + K/16.
%define Q4_0_BLOCK_ELEMS        32
%define Q4_0_BLOCK_BYTES        18

; --- Tokenizer Binary Entry Format (simple length-prefixed UTF-8 table) ---
; u32 vocab_size
; repeated vocab_size times:
;   u16 byte_len
;   u8[byte_len] raw_utf8_piece
;   f32 score

; --- Gemma 4 E4B Reference Defaults ---
%define G4_E4B_DIM              2560
%define G4_E4B_N_LAYERS         42
%define G4_E4B_N_KV_SHARED      18
%define G4_E4B_SLIDING_WINDOW   512
%define G4_E4B_PLE_DIM          256
%define G4_E4B_DEFAULT_MAX_SEQ  2048        ; conservative RAM default for weak PCs

; --- Runtime State Struct (allocated in BSS/mmap arena) ---
%define G4RT_HDR                0           ; u64 ptr to mapped .g4bin header
%define G4RT_LAYERS             8           ; u64 ptr to G4L descriptor array
%define G4RT_BASE               16          ; u64 base address of .g4bin file
%define G4RT_FILE_SIZE          24          ; u64 mapped file size
%define G4RT_DIM                32          ; u64 dim
%define G4RT_INTER              40          ; u64 intermediate
%define G4RT_N_LAYERS           48          ; u64 n_layers
%define G4RT_N_HEADS            56          ; u64 n_heads
%define G4RT_VOCAB              64          ; u64 vocab_size
%define G4RT_MAX_SEQ            72          ; u64 max_seq_len
%define G4RT_PLE_DIM            80          ; u64 ple_dim
%define G4RT_SLIDING_WIN        88          ; u64 sliding_window
; Activation buffers (f32 arrays, 32-byte aligned)
%define G4RT_X                  96          ; u64 [dim]
%define G4RT_XB                 104         ; u64 [dim]
%define G4RT_XB2                112         ; u64 [dim]
%define G4RT_Q                  120         ; u64 [n_heads * max_head_dim]
%define G4RT_K                  128         ; u64 [max_kv_dim]
%define G4RT_V                  136         ; u64 [max_kv_dim]
%define G4RT_ATT                144         ; u64 [n_heads * max_seq_len]
%define G4RT_HB                 152         ; u64 [intermediate]
%define G4RT_HB2                160         ; u64 [intermediate]
%define G4RT_PLE_BUF            168         ; u64 [ple_dim]
%define G4RT_PLE_TOK            176         ; u64 [ple_dim]
%define G4RT_LOGITS             184         ; u64 [vocab_size]
%define G4RT_KV_OFFSETS_K       192         ; u64 ptr to u64[n_layers] K-cache base ptrs
%define G4RT_KV_OFFSETS_V       200         ; u64 ptr to u64[n_layers] V-cache base ptrs
%define G4RT_ARENA_BASE         208         ; u64 arena mmap base
%define G4RT_ARENA_BYTES        216         ; u64 arena mmap size
%define G4RT_BYTES              224
