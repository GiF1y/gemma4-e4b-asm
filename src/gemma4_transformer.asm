; ============================================================================
; gemma4_transformer.asm — WIP EXPERIMENTAL Gemma 4 E4B Q4 forward skeleton
; (pure x86-64 NASM; NOT used by shipped start_web / start_terminal launchers)
;
; Currently implemented:
;   - Token embedding lookup (Q4_0) scaled by sqrt(dim)
;   - Pre-/Post-Norm RMSNorm ((1 + weight) or direct weight scaling)
;   - Q / K / V linear projections (Q4_0)
;   - GeGLU Feed-Forward Network
;   - Per-Layer Embeddings (PLE) when per-layer G4PLE_OFF_TABLE != 0
;   - Tied LM head (Q4_0) + final logit soft-capping
;   - Greedy argmax token selection
;
; WIP / NOT YET IMPLEMENTED (do not rely on this for real inference):
;   - Scaled dot-product / GQA attention, sliding window, attn_softcap
;     (currently raw rt->q is fed directly into W_o; K/V are discarded)
;   - KV cache read/write & cross-layer KV sharing (G4L_KV_SOURCE)
;   - Dual RoPE / Proportional p-RoPE (pos is currently unused)
;   - QK-Norm (G4L_OFF_Q_NORM / G4L_OFF_K_NORM)
;   - Shared global PLE table (G4H_OFF_PLE_MODEL_*), G4PLE_SCALE multiply
;   - layer_output_scale.weight from real Gemma 4 E4B checkpoints
;
; Note: Uses SSE2-baseline g4_q4_0_matvec_f32 / g4_ops so it runs on any
; x86-64 CPU (even older machines without AVX2).
; ============================================================================

bits 64
default rel

%include "gemma4.inc"

extern g4_rmsnorm_f32
extern g4_geglu_f32
extern g4_softcap_f32
extern g4_vec_add_f32
extern g4_vec_scale_f32
extern g4_softmax_f32
extern g4_dequant_q4_0_row
extern g4_q4_0_matvec_f32

section .text

global g4_forward_token
global g4_argmax_f32

; ----------------------------------------------------------------------------
; g4_argmax_f32(logits=rdi, n=rsi) -> token_id in rax
; ----------------------------------------------------------------------------
g4_argmax_f32:
    xor     eax, eax                    ; best_idx = 0
    cmp     rsi, 1
    jle     .done
    movss   xmm0, [rdi]                 ; best_val = logits[0]
    mov     rcx, 1
.lp:
    cmp     rcx, rsi
    jge     .done
    movss   xmm1, [rdi + rcx * 4]
    ucomiss xmm1, xmm0
    jbe     .next
    movaps  xmm0, xmm1
    mov     rax, rcx
.next:
    inc     rcx
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; g4_forward_token(rt=rdi, token_id=esi, pos=edx) -> logits pointer in rax
;
; Executes one forward step through all G4H_N_LAYERS layers and writes
; [vocab_size] float32 logits into rt->logits.
; ----------------------------------------------------------------------------
g4_forward_token:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     rbx, rdi                    ; rt
    mov     r12d, esi                   ; token_id
    mov     r13d, edx                   ; pos
    mov     r14, [rbx + G4RT_BASE]      ; mapped .g4bin base
    mov     r15, [rbx + G4RT_HDR]       ; header ptr

    ; --- 1. Embedding lookup (Q4_0) -> rt->x ---
    mov     rax, [rbx + G4RT_DIM]
    mov     rcx, rax
    shr     rcx, 5
    imul    rcx, Q4_0_BLOCK_BYTES       ; row_stride bytes
    mov     rdx, r12
    imul    rdx, rcx                    ; row byte offset
    mov     rsi, [r15 + G4H_OFF_EMBED]
    add     rsi, r14
    add     rsi, rdx                    ; src_q4 row ptr
    mov     rdi, [rbx + G4RT_X]
    mov     rdx, rax                    ; n_elems = dim
    call    g4_dequant_q4_0_row

    ; Scale embeddings by embed_scale (sqrt(dim))
    mov     rdi, [rbx + G4RT_X]
    movss   xmm0, [r15 + G4H_EMBED_SCALE]
    mov     rsi, [rbx + G4RT_DIM]
    call    g4_vec_scale_f32

    ; --- 2. Layer loop: l = 0 .. n_layers-1 ---
    xor     ecx, ecx
    mov     [rbp - 48], rcx             ; current layer index
.layer_lp:
    mov     rcx, [rbp - 48]
    cmp     rcx, [rbx + G4RT_N_LAYERS]
    jge     .final_norm

    ; layer descriptor ptr = rt->layers + l * G4L_BYTES
    mov     rax, rcx
    imul    rax, G4L_BYTES
    add     rax, [rbx + G4RT_LAYERS]
    mov     [rbp - 56], rax             ; desc ptr

    ; determine RMSNorm (1 + weight) flag
    mov     r8d, [r15 + G4H_FLAGS]
    and     r8d, G4_FLAG_RMS_PLUS_ONE
    shr     r8d, 8

    ; 2a. input_layernorm(rt->xb, rt->x, input_norm, dim, eps, plus_one)
    mov     rdi, [rbx + G4RT_XB]
    mov     rsi, [rbx + G4RT_X]
    mov     rdx, [rax + G4L_OFF_INPUT_NORM]
    add     rdx, r14
    mov     rcx, [rbx + G4RT_DIM]
    movss   xmm0, [r15 + G4H_RMS_EPS]
    call    g4_rmsnorm_f32

    ; 2b. Q projection: rt->q = Wq @ rt->xb
    mov     rax, [rbp - 56]
    mov     r9d, [rax + G4L_HEAD_DIM]
    mov     r10, [rbx + G4RT_N_HEADS]
    imul    r10, r9                     ; q_dim = n_heads * head_dim
    mov     [rbp - 64], r10             ; save q_dim
    mov     rdi, [rbx + G4RT_Q]
    mov     rsi, [rax + G4L_OFF_WQ]
    add     rsi, r14
    mov     rdx, [rbx + G4RT_XB]
    mov     rcx, r10                    ; rows = q_dim
    mov     r8, [rbx + G4RT_DIM]        ; cols = dim
    call    g4_q4_0_matvec_f32

    ; 2c. K/V projections (skipped when layer has G4L_FLAG_KV_SHARED)
    mov     rax, [rbp - 56]
    test    dword [rax + G4L_FLAGS], G4L_FLAG_KV_SHARED
    jnz     .after_kv_proj

    mov     r9d, [rax + G4L_HEAD_DIM]
    mov     r10d, [rax + G4L_N_KV_HEADS]
    imul    r10, r9                     ; kv_dim
    mov     rdi, [rbx + G4RT_K]
    mov     rsi, [rax + G4L_OFF_WK]
    add     rsi, r14
    mov     rdx, [rbx + G4RT_XB]
    mov     rcx, r10
    mov     r8, [rbx + G4RT_DIM]
    call    g4_q4_0_matvec_f32

    ; If G4L_FLAG_K_EQ_V (global layer), V reuses K (no Wv projection!)
    mov     rax, [rbp - 56]
    test    dword [rax + G4L_FLAGS], G4L_FLAG_K_EQ_V
    jnz     .after_kv_proj

    mov     r9d, [rax + G4L_HEAD_DIM]
    mov     r10d, [rax + G4L_N_KV_HEADS]
    imul    r10, r9
    mov     rdi, [rbx + G4RT_V]
    mov     rsi, [rax + G4L_OFF_WV]
    add     rsi, r14
    mov     rdx, [rbx + G4RT_XB]
    mov     rcx, r10
    mov     r8, [rbx + G4RT_DIM]
    call    g4_q4_0_matvec_f32

.after_kv_proj:
    ; WIP: QK-norm, Dual/p-RoPE, KV-cache, and attention (softmax(Q*K^T)*V)
    ; are NOT yet implemented here; raw rt->q is currently passed into W_o.
    ; 2d. Output projection + post-attention norm + residual add
    mov     rax, [rbp - 56]
    mov     rdi, [rbx + G4RT_XB2]
    mov     rsi, [rax + G4L_OFF_WO]
    add     rsi, r14
    mov     rdx, [rbx + G4RT_Q]
    mov     rcx, [rbx + G4RT_DIM]       ; rows = dim
    mov     r8, [rbp - 64]              ; cols = q_dim
    call    g4_q4_0_matvec_f32

    mov     rax, [rbp - 56]
    mov     r8d, [r15 + G4H_FLAGS]
    and     r8d, G4_FLAG_RMS_PLUS_ONE
    shr     r8d, 8
    mov     rdi, [rbx + G4RT_XB2]
    mov     rsi, [rbx + G4RT_XB2]
    mov     rdx, [rax + G4L_OFF_POST_ATTN_NORM]
    add     rdx, r14
    mov     rcx, [rbx + G4RT_DIM]
    movss   xmm0, [r15 + G4H_RMS_EPS]
    call    g4_rmsnorm_f32

    mov     rdi, [rbx + G4RT_X]
    mov     rsi, [rbx + G4RT_XB2]
    mov     rdx, [rbx + G4RT_DIM]
    call    g4_vec_add_f32

    ; 2e. Pre-FFN norm + GeGLU FFN + post-FFN norm + residual
    mov     rax, [rbp - 56]
    mov     r8d, [r15 + G4H_FLAGS]
    and     r8d, G4_FLAG_RMS_PLUS_ONE
    shr     r8d, 8
    mov     rdi, [rbx + G4RT_XB]
    mov     rsi, [rbx + G4RT_X]
    mov     rdx, [rax + G4L_OFF_PRE_FFN_NORM]
    add     rdx, r14
    mov     rcx, [rbx + G4RT_DIM]
    movss   xmm0, [r15 + G4H_RMS_EPS]
    call    g4_rmsnorm_f32

    mov     rax, [rbp - 56]
    mov     rdi, [rbx + G4RT_HB]
    mov     rsi, [rax + G4L_OFF_W_GATE]
    add     rsi, r14
    mov     rdx, [rbx + G4RT_XB]
    mov     rcx, [rbx + G4RT_INTER]
    mov     r8, [rbx + G4RT_DIM]
    call    g4_q4_0_matvec_f32

    mov     rax, [rbp - 56]
    mov     rdi, [rbx + G4RT_HB2]
    mov     rsi, [rax + G4L_OFF_W_UP]
    add     rsi, r14
    mov     rdx, [rbx + G4RT_XB]
    mov     rcx, [rbx + G4RT_INTER]
    mov     r8, [rbx + G4RT_DIM]
    call    g4_q4_0_matvec_f32

    mov     rdi, [rbx + G4RT_HB]
    mov     rsi, [rbx + G4RT_HB]
    mov     rdx, [rbx + G4RT_HB2]
    mov     rcx, [rbx + G4RT_INTER]
    call    g4_geglu_f32

    mov     rax, [rbp - 56]
    mov     rdi, [rbx + G4RT_XB2]
    mov     rsi, [rax + G4L_OFF_W_DOWN]
    add     rsi, r14
    mov     rdx, [rbx + G4RT_HB]
    mov     rcx, [rbx + G4RT_DIM]
    mov     r8, [rbx + G4RT_INTER]
    call    g4_q4_0_matvec_f32

    mov     rax, [rbp - 56]
    mov     r8d, [r15 + G4H_FLAGS]
    and     r8d, G4_FLAG_RMS_PLUS_ONE
    shr     r8d, 8
    mov     rdi, [rbx + G4RT_XB2]
    mov     rsi, [rbx + G4RT_XB2]
    mov     rdx, [rax + G4L_OFF_POST_FFN_NORM]
    add     rdx, r14
    mov     rcx, [rbx + G4RT_DIM]
    movss   xmm0, [r15 + G4H_RMS_EPS]
    call    g4_rmsnorm_f32

    mov     rdi, [rbx + G4RT_X]
    mov     rsi, [rbx + G4RT_XB2]
    mov     rdx, [rbx + G4RT_DIM]
    call    g4_vec_add_f32

    ; 2f. Per-Layer Embedding (PLE) residual gating (when G4L_FLAG_HAS_PLE)
    mov     rax, [rbp - 56]
    mov     r11, [rax + G4L_OFF_PLE_BLOCK]
    test    r11, r11
    jz      .next_layer
    add     r11, r14                    ; PLE descriptor ptr
    mov     [rbp - 72], r11

    ; gate = gate_proj @ rt->x
    mov     rdi, [rbx + G4RT_PLE_BUF]
    mov     rsi, [r11 + G4PLE_OFF_GATE]
    add     rsi, r14
    mov     rdx, [rbx + G4RT_X]
    mov     rcx, [rbx + G4RT_PLE_DIM]
    mov     r8, [rbx + G4RT_DIM]
    call    g4_q4_0_matvec_f32

    ; lookup token PLE vector if per-layer table exists
    mov     r11, [rbp - 72]
    mov     rsi, [r11 + G4PLE_OFF_TABLE]
    test    rsi, rsi
    jz      .ple_proj
    mov     rax, [rbx + G4RT_PLE_DIM]
    mov     rcx, rax
    shr     rcx, 5
    imul    rcx, Q4_0_BLOCK_BYTES
    imul    rcx, r12                    ; token_id * row_stride
    add     rsi, r14
    add     rsi, rcx
    mov     rdi, [rbx + G4RT_PLE_TOK]
    mov     rdx, rax
    call    g4_dequant_q4_0_row

    ; out = gelu(gate) * ple_tok (via g4_geglu_f32)
    mov     rdi, [rbx + G4RT_PLE_BUF]
    mov     rsi, [rbx + G4RT_PLE_BUF]
    mov     rdx, [rbx + G4RT_PLE_TOK]
    mov     rcx, [rbx + G4RT_PLE_DIM]
    call    g4_geglu_f32

.ple_proj:
    mov     r11, [rbp - 72]
    mov     rdi, [rbx + G4RT_XB2]
    mov     rsi, [r11 + G4PLE_OFF_PROJ]
    add     rsi, r14
    mov     rdx, [rbx + G4RT_PLE_BUF]
    mov     rcx, [rbx + G4RT_DIM]
    mov     r8, [rbx + G4RT_PLE_DIM]
    call    g4_q4_0_matvec_f32

    mov     r11, [rbp - 72]
    mov     r8d, [r15 + G4H_FLAGS]
    and     r8d, G4_FLAG_RMS_PLUS_ONE
    shr     r8d, 8
    mov     rdi, [rbx + G4RT_XB2]
    mov     rsi, [rbx + G4RT_XB2]
    mov     rdx, [r11 + G4PLE_OFF_POST_NORM]
    add     rdx, r14
    mov     rcx, [rbx + G4RT_DIM]
    movss   xmm0, [r15 + G4H_RMS_EPS]
    call    g4_rmsnorm_f32

    mov     rdi, [rbx + G4RT_X]
    mov     rsi, [rbx + G4RT_XB2]
    mov     rdx, [rbx + G4RT_DIM]
    call    g4_vec_add_f32

.next_layer:
    inc     qword [rbp - 48]
    jmp     .layer_lp

.final_norm:
    ; --- 3. Final RMSNorm ---
    mov     r8d, [r15 + G4H_FLAGS]
    and     r8d, G4_FLAG_RMS_PLUS_ONE
    shr     r8d, 8
    mov     rdi, [rbx + G4RT_X]
    mov     rsi, [rbx + G4RT_X]
    mov     rdx, [r15 + G4H_OFF_FINAL_NORM]
    add     rdx, r14
    mov     rcx, [rbx + G4RT_DIM]
    movss   xmm0, [r15 + G4H_RMS_EPS]
    call    g4_rmsnorm_f32

    ; --- 4. LM Head (tied to embed_tokens when G4H_OFF_LM_HEAD == 0) ---
    mov     rsi, [r15 + G4H_OFF_LM_HEAD]
    test    rsi, rsi
    jnz     .have_lm
    mov     rsi, [r15 + G4H_OFF_EMBED]
.have_lm:
    add     rsi, r14
    mov     rdi, [rbx + G4RT_LOGITS]
    mov     rdx, [rbx + G4RT_X]
    mov     rcx, [rbx + G4RT_VOCAB]
    mov     r8, [rbx + G4RT_DIM]
    call    g4_q4_0_matvec_f32

    ; --- 5. Optional final logit soft-capping ---
    movss   xmm0, [r15 + G4H_FINAL_SOFTCAP]
    xorps   xmm1, xmm1
    ucomiss xmm0, xmm1
    jbe     .ret_logits
    mov     rdi, [rbx + G4RT_LOGITS]
    mov     rsi, [rbx + G4RT_VOCAB]
    call    g4_softcap_f32

.ret_logits:
    mov     rax, [rbx + G4RT_LOGITS]
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret
