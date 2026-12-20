; ============================================================================
; main.asm — WIP EXPERIMENTAL zero-libc static Linux x86-64 smoke loader
; for Gemma 4 E4B Q4 (.g4bin). NOT used by shipped USB launchers (those use
; build/gemma4-hub + runtime/ llama.cpp).
;
; Built with:
;   nasm -f elf64 -Iinclude src/main.asm -o build/main.o
;   ld -static -nostdlib build/main.o build/gemma4_ops.o build/gemma4_transformer.o -o build/gemma4-e4b-asm
;
; Usage:
;   ./gemma4-e4b-asm <model.g4bin>
; ============================================================================

bits 64
default rel

%include "gemma4.inc"

extern g4_forward_token
extern g4_argmax_f32

section .rodata
msg_usage:      db "Usage: gemma4-e4b-asm <model.g4bin>", 10
msg_usage_len   equ $ - msg_usage

msg_banner:     db "[gemma4-e4b-asm] Pure x86-64 NASM Q4_0 engine (zero libc)", 10
msg_banner_len  equ $ - msg_banner

msg_bad_open:   db "[error] cannot open .g4bin file", 10
msg_bad_open_len equ $ - msg_bad_open

msg_bad_magic:  db "[error] invalid G4BM magic or version", 10
msg_bad_magic_len equ $ - msg_bad_magic

msg_ok:         db "[ok] loaded .g4bin header and ran forward smoke step", 10
msg_ok_len      equ $ - msg_ok

section .bss align=64
stat_buf:       resb STAT_SIZE
rt:             resb G4RT_BYTES

section .text
global _start

; sys_write_str(buf=rdi, len=rsi)
sys_write_str:
    mov     rdx, rsi
    mov     rsi, rdi
    mov     edi, 1                      ; stdout
    mov     eax, SYS_write
    syscall
    ret

; fail(buf=rdi, len=rsi, code=edx)
fail:
    push    rdx
    call    sys_write_str
    pop     rdi
    mov     eax, SYS_exit_group
    syscall

_start:
    and     rsp, -16
    mov     rcx, [rsp]                  ; argc
    cmp     rcx, 2
    jl      .usage

    lea     rdi, [rel msg_banner]
    mov     rsi, msg_banner_len
    call    sys_write_str

    ; Open argv[1]
    mov     rsi, [rsp + 16]             ; argv[1]
    mov     edi, AT_FDCWD
    mov     edx, O_RDONLY
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .open_err
    mov     r12, rax                    ; fd

    ; fstat(fd, &stat_buf)
    mov     rdi, r12
    lea     rsi, [rel stat_buf]
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .open_err
    mov     r13, [rel stat_buf + STAT_ST_SIZE]

    ; mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
    xor     edi, edi
    mov     rsi, r13
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE
    mov     r8, r12
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4096
    ja      .open_err
    mov     r14, rax                    ; base ptr

    ; Validate header size, magic, version, and core bounds
    cmp     r13, G4BIN_HEADER_BYTES
    jb      .magic_err
    cmp     dword [r14 + G4H_MAGIC], G4BIN_MAGIC
    jne     .magic_err
    cmp     dword [r14 + G4H_VERSION], G4BIN_VERSION
    jne     .magic_err
    cmp     r13, [r14 + G4H_FILE_SIZE]
    jne     .magic_err

    ; Ensure non-zero core dimensions
    mov     eax, [r14 + G4H_DIM]
    test    eax, eax
    jz      .magic_err
    mov     eax, [r14 + G4H_N_LAYERS]
    test    eax, eax
    jz      .magic_err
    mov     ecx, [r14 + G4H_N_HEADS]
    test    ecx, ecx
    jz      .magic_err
    mov     ecx, [r14 + G4H_VOCAB_SIZE]
    test    ecx, ecx
    jz      .magic_err

    ; Ensure layer descriptor table fits within mapped file (overflow-safe)
    mov     rax, rax                    ; n_layers (zero-extended)
    imul    rax, G4L_BYTES
    mov     rcx, [r14 + G4H_OFF_LAYER_TABLE]
    add     rcx, rax
    jc      .magic_err
    cmp     rcx, r13
    ja      .magic_err

    ; Ensure core global offsets point inside the file
    cmp     [r14 + G4H_OFF_EMBED], r13
    jae     .magic_err
    cmp     [r14 + G4H_OFF_FINAL_NORM], r13
    jae     .magic_err

    ; Populate Runtime struct
    lea     rbx, [rel rt]
    mov     [rbx + G4RT_HDR], r14
    mov     [rbx + G4RT_BASE], r14
    mov     [rbx + G4RT_FILE_SIZE], r13
    mov     rax, [r14 + G4H_OFF_LAYER_TABLE]
    add     rax, r14
    mov     [rbx + G4RT_LAYERS], rax

    mov     eax, [r14 + G4H_DIM]
    mov     [rbx + G4RT_DIM], rax
    mov     eax, [r14 + G4H_INTERMEDIATE]
    mov     [rbx + G4RT_INTER], rax
    mov     eax, [r14 + G4H_N_LAYERS]
    mov     [rbx + G4RT_N_LAYERS], rax
    mov     eax, [r14 + G4H_N_HEADS]
    mov     [rbx + G4RT_N_HEADS], rax
    mov     eax, [r14 + G4H_VOCAB_SIZE]
    mov     [rbx + G4RT_VOCAB], rax
    mov     eax, [r14 + G4H_MAX_SEQ_LEN]
    mov     [rbx + G4RT_MAX_SEQ], rax
    mov     eax, [r14 + G4H_PLE_DIM]
    mov     [rbx + G4RT_PLE_DIM], rax
    mov     eax, [r14 + G4H_SLIDING_WINDOW]
    mov     [rbx + G4RT_SLIDING_WIN], rax

    ; Allocate anonymous arena for activation buffers
    ; (x, xb, xb2, q, k, v, hb, hb2, ple_buf, ple_tok, logits)
    mov     rax, [rbx + G4RT_DIM]
    imul    rax, 3
    add     rax, [rbx + G4RT_INTER]
    add     rax, [rbx + G4RT_INTER]
    add     rax, [rbx + G4RT_PLE_DIM]
    add     rax, [rbx + G4RT_PLE_DIM]
    add     rax, [rbx + G4RT_VOCAB]
    ; Reserve Q/K/V space: 3 * (n_heads * max(head_dim, global_head_dim)) floats
    mov     ecx, [r14 + G4H_HEAD_DIM]
    mov     edx, [r14 + G4H_GLOBAL_HEAD_DIM]
    cmp     edx, ecx
    cmova   ecx, edx
    imul    rcx, [rbx + G4RT_N_HEADS]   ; qkv_elems (single buffer, elements)
    mov     rdx, rcx
    imul    rdx, 3                      ; total Q+K+V elements
    add     rax, rdx
    shl     rax, 2                      ; total arena bytes
    add     rax, 4096                   ; alignment slack
    mov     r15, rax

    ; Compute single-buffer byte stride and preserve across SYS_mmap
    ; (x86-64 syscall instruction clobbers rcx and r11!)
    shl     rcx, 2                      ; qkv_stride_bytes = qkv_elems * 4
    sub     rsp, 16
    mov     [rsp], rcx

    xor     edi, edi
    mov     rsi, r15
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    mov     rcx, [rsp]                  ; restore qkv_stride_bytes
    add     rsp, 16
    cmp     rax, -4096
    ja      .open_err

    mov     [rbx + G4RT_ARENA_BASE], rax
    mov     [rbx + G4RT_ARENA_BYTES], r15

    ; Carve aligned pointers from arena (rcx = qkv_stride_bytes)
    mov     rsi, rax
    mov     [rbx + G4RT_X], rsi
    mov     rdi, [rbx + G4RT_DIM]
    shl     rdi, 2
    add     rsi, rdi
    mov     [rbx + G4RT_XB], rsi
    add     rsi, rdi
    mov     [rbx + G4RT_XB2], rsi
    add     rsi, rdi
    mov     [rbx + G4RT_Q], rsi
    add     rsi, rcx
    mov     [rbx + G4RT_K], rsi
    add     rsi, rcx
    mov     [rbx + G4RT_V], rsi
    add     rsi, rcx
    mov     [rbx + G4RT_HB], rsi
    mov     rdi, [rbx + G4RT_INTER]
    shl     rdi, 2
    add     rsi, rdi
    mov     [rbx + G4RT_HB2], rsi
    add     rsi, rdi
    mov     [rbx + G4RT_PLE_BUF], rsi
    mov     rdi, [rbx + G4RT_PLE_DIM]
    shl     rdi, 2
    add     rsi, rdi
    mov     [rbx + G4RT_PLE_TOK], rsi
    add     rsi, rdi
    mov     [rbx + G4RT_LOGITS], rsi

    ; Run smoke forward pass for BOS token at pos=0
    mov     rdi, rbx
    mov     esi, [r14 + G4H_BOS_ID]
    xor     edx, edx
    call    g4_forward_token

    mov     rdi, rax
    mov     rsi, [rbx + G4RT_VOCAB]
    call    g4_argmax_f32

    lea     rdi, [rel msg_ok]
    mov     rsi, msg_ok_len
    call    sys_write_str

    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall

.usage:
    lea     rdi, [rel msg_usage]
    mov     rsi, msg_usage_len
    mov     edx, 1
    call    fail

.open_err:
    lea     rdi, [rel msg_bad_open]
    mov     rsi, msg_bad_open_len
    mov     edx, 2
    call    fail

.magic_err:
    lea     rdi, [rel msg_bad_magic]
    mov     rsi, msg_bad_magic_len
    mov     edx, 3
    call    fail
