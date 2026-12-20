; ============================================================================
; gemma4_ops.asm — Pure x86-64 NASM math & Q4_0 primitives for Gemma 4 E4B
; Zero libc, zero libm, System V AMD64 ABI (SSE2 baseline — runs on ANY x86-64
; CPU including older weak machines without AVX2).
;
; Exports:
;   g4_f16_to_f32         (u16 bits in edi -> f32 in xmm0)
;   g4_rmsnorm_f32        (out=rdi, x=rsi, w=rdx, n=rcx, eps=xmm0, plus_one=r8d)
;   g4_tanh_scalar        (x=xmm0 -> tanh(x) in xmm0)
;   g4_softcap_f32        (x=rdi, n=rsi, cap=xmm0)
;   g4_geglu_f32          (out=rdi, gate=rsi, up=rdx, n=rcx)
;   g4_vec_add_f32        (dst=rdi, src=rsi, n=rdx)
;   g4_vec_scale_f32      (dst=rdi, scale=xmm0, n=rsi)
;   g4_softmax_f32        (x=rdi, n=rsi)
;   g4_rope_dual_f32      (vec=rdi, head_dim=rsi, rotary_dim=rdx, pos=rcx, theta=xmm0)
;   g4_dequant_q4_0_row   (dst_f32=rdi, src_q4=rsi, n_elems=rdx)
;   g4_q4_0_matvec_f32    (out=rdi, w_q4=rsi, x_f32=rdx, rows=rcx, cols=r8)
; ============================================================================

bits 64
default rel

%include "gemma4.inc"

section .rodata align=16
c_one:          dd 1.0
c_half:         dd 0.5
c_clamp_hi:     dd 9.0
c_gelu_k:       dd 0.7978845608        ; sqrt(2 / pi)
c_gelu_a:       dd 0.044715
c_exp_hi:       dd 88.3762626647949
c_exp_lo:       dd -88.3762626647949
c_log2e:        dd 1.4426950408889634
c_exp_p0:       dd 1.0
c_exp_p1:       dd 0.6931471805599453  ; ln(2)
c_exp_p2:       dd 0.2402265069591007  ; ln(2)^2 / 2
c_exp_p3:       dd 0.05550410866482158 ; ln(2)^3 / 6
c_exp_p4:       dd 0.00961812910762848 ; ln(2)^4 / 24
c_exp_p5:       dd 0.00133335581464284 ; ln(2)^5 / 120
c_exp_p6:       dd 0.00015403530393382 ; ln(2)^6 / 720
c_f32_abs_mask: dd 0x7FFFFFFF, 0, 0, 0
c_f32_sgn_mask: dd 0x80000000, 0, 0, 0
c_zero:         dd 0.0
c_two:          dd 2.0

section .text

global g4_f16_to_f32
global g4_rmsnorm_f32
global g4_tanh_scalar
global g4_exp_scalar
global g4_softcap_f32
global g4_geglu_f32
global g4_vec_add_f32
global g4_vec_scale_f32
global g4_softmax_f32
global g4_dequant_q4_0_row
global g4_q4_0_matvec_f32

; ----------------------------------------------------------------------------
; g4_f16_to_f32(u16 h = edi) -> f32 in xmm0
; Branch-clean IEEE-754 half -> single conversion (handles zero/subnorm/norm/inf)
; ----------------------------------------------------------------------------
g4_f16_to_f32:
    movzx   eax, di
    mov     ecx, eax
    and     ecx, 0x8000
    shl     ecx, 16                     ; sign bit in bit 31
    mov     edx, eax
    and     edx, 0x7FFF                 ; magnitude
    mov     r8d, edx
    shr     r8d, 10                     ; exp (0..31)
    and     edx, 0x03FF                 ; mant (10 bits)
    test    r8d, r8d
    jz      .zero_or_sub
    cmp     r8d, 31
    je      .inf_or_nan
    add     r8d, 112                    ; 127 - 15
    shl     r8d, 23
    shl     edx, 13
    or      ecx, r8d
    or      ecx, edx
    movd    xmm0, ecx
    ret
.zero_or_sub:
    test    edx, edx
    jz      .done_bits
    ; normalize subnormal
    mov     r8d, 113
.norm_lp:
    test    edx, 0x0400
    jnz     .norm_ok
    shl     edx, 1
    dec     r8d
    jmp     .norm_lp
.norm_ok:
    and     edx, 0x03FF
    shl     r8d, 23
    shl     edx, 13
    or      ecx, r8d
    or      ecx, edx
.done_bits:
    movd    xmm0, ecx
    ret
.inf_or_nan:
    or      ecx, 0x7F800000
    shl     edx, 13
    or      ecx, edx
    movd    xmm0, ecx
    ret

; ----------------------------------------------------------------------------
; g4_exp_scalar(x = xmm0) -> exp(x) in xmm0
; Range reduction: exp(x) = 2^k * 2^f with |f| <= 0.5, 6th-order Horner poly.
; ----------------------------------------------------------------------------
g4_exp_scalar:
    minss   xmm0, [rel c_exp_hi]
    maxss   xmm0, [rel c_exp_lo]
    mulss   xmm0, [rel c_log2e]         ; t = x * log2(e)
    cvtss2si eax, xmm0                  ; k = round(t)
    cvtsi2ss xmm1, eax
    subss   xmm0, xmm1                  ; f = t - k, |f| <= 0.5

    ; Horner evaluation of 2^f
    movss   xmm2, [rel c_exp_p6]
    mulss   xmm2, xmm0
    addss   xmm2, [rel c_exp_p5]
    mulss   xmm2, xmm0
    addss   xmm2, [rel c_exp_p4]
    mulss   xmm2, xmm0
    addss   xmm2, [rel c_exp_p3]
    mulss   xmm2, xmm0
    addss   xmm2, [rel c_exp_p2]
    mulss   xmm2, xmm0
    addss   xmm2, [rel c_exp_p1]
    mulss   xmm2, xmm0
    addss   xmm2, [rel c_exp_p0]

    ; Multiply by 2^k via IEEE-754 exponent field
    add     eax, 127
    test    eax, eax
    jle     .underflow
    cmp     eax, 255
    jge     .overflow
    shl     eax, 23
    movd    xmm3, eax
    mulss   xmm2, xmm3
    movaps  xmm0, xmm2
    ret
.underflow:
    xorps   xmm0, xmm0
    ret
.overflow:
    mov     eax, 0x7F800000
    movd    xmm0, eax
    ret

; ----------------------------------------------------------------------------
; g4_tanh_scalar(x = xmm0) -> tanh(x) in xmm0
; Uses stable identity tanh(x) = (1 - exp(-2|x|)) / (1 + exp(-2|x|)) * sign(x)
; ----------------------------------------------------------------------------
g4_tanh_scalar:
    push    rbx
    movd    ebx, xmm0
    and     ebx, 0x80000000             ; save sign bit
    andps   xmm0, [rel c_f32_abs_mask]  ; |x|
    minss   xmm0, [rel c_clamp_hi]
    mulss   xmm0, [rel c_two]
    xorps   xmm0, [rel c_f32_sgn_mask]  ; -2*|x|
    call    g4_exp_scalar               ; e = exp(-2|x|) in [0, 1]
    movss   xmm1, [rel c_one]
    movaps  xmm2, xmm1
    subss   xmm1, xmm0                  ; 1 - e
    addss   xmm2, xmm0                  ; 1 + e
    divss   xmm1, xmm2                  ; |tanh(x)|
    movd    xmm3, ebx
    xorps   xmm1, xmm3                  ; restore sign
    movaps  xmm0, xmm1
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; g4_rmsnorm_f32(out=rdi, x=rsi, w=rdx, n=rcx, eps=xmm0, plus_one=r8d)
; If plus_one != 0: out[i] = x[i] * inv_rms * (1.0 + w[i])  [Gemma convention]
; Else            : out[i] = x[i] * inv_rms * w[i]
; ----------------------------------------------------------------------------
g4_rmsnorm_f32:
    test    rcx, rcx
    jz      .done
    xorps   xmm1, xmm1                  ; sum_sq = 0
    xor     rax, rax
.sum_lp:
    movss   xmm2, [rsi + rax * 4]
    mulss   xmm2, xmm2
    addss   xmm1, xmm2
    inc     rax
    cmp     rax, rcx
    jb      .sum_lp

    cvtsi2ss xmm2, rcx
    divss   xmm1, xmm2                  ; mean_sq
    addss   xmm1, xmm0                  ; + eps
    sqrtss  xmm1, xmm1                  ; rms
    movss   xmm3, [rel c_one]
    divss   xmm3, xmm1                  ; inv_rms

    movss   xmm4, [rel c_one]
    xor     rax, rax
.scale_lp:
    movss   xmm2, [rsi + rax * 4]
    mulss   xmm2, xmm3                  ; x[i] * inv_rms
    test    rdx, rdx
    jz      .store
    movss   xmm5, [rdx + rax * 4]
    test    r8d, r8d
    jz      .mul_w
    addss   xmm5, xmm4                  ; 1.0 + w[i]
.mul_w:
    mulss   xmm2, xmm5
.store:
    movss   [rdi + rax * 4], xmm2
    inc     rax
    cmp     rax, rcx
    jb      .scale_lp
.done:
    ret

; ----------------------------------------------------------------------------
; g4_softcap_f32(x=rdi, n=rsi, cap=xmm0) — in-place: x[i] = cap * tanh(x[i]/cap)
; ----------------------------------------------------------------------------
g4_softcap_f32:
    push    rbx
    push    r12
    sub     rsp, 24                     ; 2*8 + 24 = 40 -> 16B aligned before call
    mov     rbx, rdi
    mov     r12, rsi
    movss   [rsp], xmm0                 ; save cap
    ucomiss xmm0, [rel c_zero]
    jbe     .done
    movss   xmm1, [rel c_one]
    divss   xmm1, xmm0
    movss   [rsp + 4], xmm1             ; inv_cap
.lp:
    test    r12, r12
    jz      .done
    movss   xmm0, [rbx]
    mulss   xmm0, [rsp + 4]
    call    g4_tanh_scalar
    mulss   xmm0, [rsp]
    movss   [rbx], xmm0
    add     rbx, 4
    dec     r12
    jmp     .lp
.done:
    add     rsp, 24
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; g4_geglu_f32(out=rdi, gate=rsi, up=rdx, n=rcx)
; out[i] = 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3))) * up[i]
; ----------------------------------------------------------------------------
g4_geglu_f32:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
.lp:
    test    r14, r14
    jz      .done
    movss   xmm0, [r12]                 ; g
    movaps  xmm1, xmm0
    mulss   xmm1, xmm1                  ; g^2
    mulss   xmm1, xmm0                  ; g^3
    mulss   xmm1, [rel c_gelu_a]        ; 0.044715 * g^3
    addss   xmm1, xmm0                  ; g + 0.044715 * g^3
    mulss   xmm1, [rel c_gelu_k]        ; sqrt(2/pi) * (...)
    movss   [rsp], xmm0                 ; save g
    movaps  xmm0, xmm1
    call    g4_tanh_scalar
    addss   xmm0, [rel c_one]           ; 1 + tanh(...)
    mulss   xmm0, [rel c_half]          ; 0.5 * (1 + tanh(...))
    mulss   xmm0, [rsp]                 ; gelu(g)
    mulss   xmm0, [r13]                 ; * up[i]
    movss   [rbx], xmm0
    add     rbx, 4
    add     r12, 4
    add     r13, 4
    dec     r14
    jmp     .lp
.done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; g4_vec_add_f32(dst=rdi, src=rsi, n=rdx)
; ----------------------------------------------------------------------------
g4_vec_add_f32:
    xor     rax, rax
.lp:
    cmp     rax, rdx
    jge     .done
    movss   xmm0, [rdi + rax * 4]
    addss   xmm0, [rsi + rax * 4]
    movss   [rdi + rax * 4], xmm0
    inc     rax
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; g4_vec_scale_f32(dst=rdi, scale=xmm0, n=rsi)
; ----------------------------------------------------------------------------
g4_vec_scale_f32:
    xor     rax, rax
.lp:
    cmp     rax, rsi
    jge     .done
    movss   xmm1, [rdi + rax * 4]
    mulss   xmm1, xmm0
    movss   [rdi + rax * 4], xmm1
    inc     rax
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; g4_softmax_f32(x=rdi, n=rsi) — numerically stable in-place softmax
; ----------------------------------------------------------------------------
g4_softmax_f32:
    test    rsi, rsi
    jz      .done
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                     ; 3*8 + 16 = 40 -> 16B aligned before call
    mov     rbx, rdi
    mov     r12, rsi

    ; find max
    movss   xmm0, [rbx]
    mov     rax, 1
.max_lp:
    cmp     rax, r12
    jge     .exp_init
    maxss   xmm0, [rbx + rax * 4]
    inc     rax
    jmp     .max_lp

.exp_init:
    movss   [rsp], xmm0                 ; max_val
    xorps   xmm1, xmm1
    movss   [rsp + 4], xmm1             ; sum = 0
    xor     r13, r13
.exp_lp:
    cmp     r13, r12
    jge     .norm_init
    movss   xmm0, [rbx + r13 * 4]
    subss   xmm0, [rsp]
    call    g4_exp_scalar
    movss   [rbx + r13 * 4], xmm0
    addss   xmm0, [rsp + 4]
    movss   [rsp + 4], xmm0
    inc     r13
    jmp     .exp_lp

.norm_init:
    movss   xmm2, [rsp + 4]
    ucomiss xmm2, [rel c_zero]
    jbe     .pop_done                   ; guard against sum <= 0 or NaN
    movss   xmm1, [rel c_one]
    divss   xmm1, xmm2
    xor     rax, rax
.norm_lp:
    cmp     rax, r12
    jge     .pop_done
    movss   xmm0, [rbx + rax * 4]
    mulss   xmm0, xmm1
    movss   [rbx + rax * 4], xmm0
    inc     rax
    jmp     .norm_lp

.pop_done:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
.done:
    ret

; ----------------------------------------------------------------------------
; g4_dequant_q4_0_row(dst_f32=rdi, src_q4=rsi, n_elems=rdx)
; Exact llm.asm / export_gemma4_q4.py layout: 32 elems -> 18 bytes
;   [0..1]  : fp16 scale d
;   [2..17] : 16 bytes (low nibble = even idx, high nibble = odd idx; bias -8)
; ----------------------------------------------------------------------------
g4_dequant_q4_0_row:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi                    ; dst
    mov     r12, rsi                    ; src
    mov     r13, rdx
    shr     r13, 5                      ; n_blocks = n_elems / 32
.blk_lp:
    test    r13, r13
    jz      .done
    movzx   edi, word [r12]             ; fp16 scale
    call    g4_f16_to_f32               ; xmm0 = d (f32)
    add     r12, 2
    mov     ecx, 16
.byte_lp:
    movzx   eax, byte [r12]
    mov     edx, eax
    and     eax, 0x0F
    sub     eax, 8                      ; even elem
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm0
    movss   [rbx], xmm1

    shr     edx, 4
    sub     edx, 8                      ; odd elem
    cvtsi2ss xmm2, edx
    mulss   xmm2, xmm0
    movss   [rbx + 4], xmm2

    add     rbx, 8
    inc     r12
    dec     ecx
    jnz     .byte_lp
    dec     r13
    jmp     .blk_lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; g4_q4_0_matvec_f32(out=rdi, w_q4=rsi, x_f32=rdx, rows=rcx, cols=r8)
; out[r] = dot(dequant(w_q4[r]), x_f32)
; SSE2-compatible baseline; AVX2 dispatch can be layered on top via matmul.asm.
; ----------------------------------------------------------------------------
g4_q4_0_matvec_f32:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    mov     rbx, rdi                    ; out
    mov     r12, rsi                    ; w_q4 ptr
    mov     r13, rdx                    ; x_f32 ptr
    mov     r14, rcx                    ; rows remaining
    mov     r15, r8
    shr     r15, 5                      ; blocks_per_row

.row_lp:
    test    r14, r14
    jz      .done
    xorps   xmm4, xmm4                  ; row accumulator
    mov     r9, r13                     ; x cursor
    mov     r10, r15                    ; blocks remaining
.blk_lp:
    test    r10, r10
    jz      .row_done
    movzx   edi, word [r12]
    call    g4_f16_to_f32               ; xmm0 = d
    add     r12, 2
    xorps   xmm5, xmm5                  ; block dot (unscaled)
    mov     ecx, 16
.byte_lp:
    movzx   eax, byte [r12]
    mov     edx, eax
    and     eax, 0x0F
    sub     eax, 8
    cvtsi2ss xmm1, eax
    mulss   xmm1, [r9]
    addss   xmm5, xmm1

    shr     edx, 4
    sub     edx, 8
    cvtsi2ss xmm2, edx
    mulss   xmm2, [r9 + 4]
    addss   xmm5, xmm2

    add     r9, 8
    inc     r12
    dec     ecx
    jnz     .byte_lp
    mulss   xmm5, xmm0                  ; * scale d
    addss   xmm4, xmm5
    dec     r10
    jmp     .blk_lp
.row_done:
    movss   [rbx], xmm4
    add     rbx, 4
    dec     r14
    jmp     .row_lp
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
