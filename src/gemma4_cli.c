/*
 * gemma4_cli.c — Cross-platform (Windows + Linux) zero-external-dependency
 * Gemma 4 E4B Q4_0 (.g4bin) inference engine & interactive terminal chat.
 *
 * Uses the exact same .g4bin v1 binary format as include/gemma4.inc and
 * tools/export_gemma4_q4.py (Q4_0 FP16-scale blocks, 18 bytes / 32 weights,
 * compatible with alesha-pro/llm.asm).
 *
 * Build:
 *   Windows (MinGW64): gcc -O2 -Wall -Wextra -static -s src/gemma4_cli.c -o build/gemma4-e4b.exe -lm
 *   Linux:             gcc -O2 -Wall -Wextra -static -s src/gemma4_cli.c -o build/gemma4-e4b -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <io.h>
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
typedef SOCKET sock_t;
#define INVALID_SOCK INVALID_SOCKET
#define sock_close(s) closesocket(s)
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
typedef int sock_t;
#define INVALID_SOCK (-1)
#define sock_close(s) close(s)
#endif

/* -------------------------------------------------------------------------
 * .g4bin v1 constants (MUST match include/gemma4.inc)
 * ------------------------------------------------------------------------- */
#define G4BIN_MAGIC            0x4D423447u /* "G4BM" */
#define G4BIN_VERSION          1u
#define G4BIN_HEADER_BYTES     256u
#define G4L_BYTES              128u
#define G4PLE_BYTES            40u
#define Q4_0_BLOCK_ELEMS       32u
#define Q4_0_BLOCK_BYTES       18u

#define G4_FLAG_TIED_EMB       (1u << 0)
#define G4_FLAG_QK_NORM        (1u << 1)
#define G4_FLAG_POST_NORM      (1u << 2)
#define G4_FLAG_K_EQ_V_GLOBAL  (1u << 3)
#define G4_FLAG_PLE            (1u << 4)
#define G4_FLAG_Q4_0           (1u << 5)
#define G4_FLAG_Q4_PLE         (1u << 6)
#define G4_FLAG_LOGIT_SOFTCAP  (1u << 7)
#define G4_FLAG_RMS_PLUS_ONE   (1u << 8)

#define G4L_FLAG_GLOBAL        (1u << 0)
#define G4L_FLAG_KV_SHARED     (1u << 1)
#define G4L_FLAG_K_EQ_V        (1u << 2)
#define G4L_FLAG_HAS_PLE       (1u << 3)

#pragma pack(push, 1)
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t quant_type;

    uint32_t dim;
    uint32_t intermediate;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t global_head_dim;
    uint32_t n_kv_heads_global;

    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t sliding_window;
    uint32_t n_kv_shared;

    uint32_t ple_dim;
    float    rms_eps;
    float    rope_local_theta;
    float    rope_global_theta;

    float    rope_global_partial;
    float    final_softcap;
    float    attn_softcap;
    float    embed_scale;

    uint32_t bos_id;
    uint32_t eos_id_1;
    uint32_t eos_id_2;
    uint32_t think_id;

    uint64_t off_tokenizer;
    uint64_t off_embed;
    uint64_t off_layer_table;
    uint64_t off_final_norm;
    uint64_t off_lm_head;
    uint64_t off_ple_model_in;
    uint64_t off_ple_model_proj;
    uint64_t off_ple_model_norm;
    uint64_t file_size;
    uint64_t bytes_tokenizer;
    uint8_t  reserved[64];
} G4Header;

typedef struct {
    uint32_t flags;
    uint32_t kv_source;
    uint32_t head_dim;
    uint32_t n_kv_heads;

    uint64_t off_input_norm;
    uint64_t off_post_attn_norm;
    uint64_t off_pre_ffn_norm;
    uint64_t off_post_ffn_norm;
    uint64_t off_q_norm;
    uint64_t off_k_norm;

    uint64_t off_wq;
    uint64_t off_wk;
    uint64_t off_wv;
    uint64_t off_wo;

    uint64_t off_w_gate;
    uint64_t off_w_up;
    uint64_t off_w_down;

    uint64_t off_ple_block;
} G4LayerDesc;

typedef struct {
    uint64_t off_table;
    uint64_t off_gate;
    uint64_t off_proj;
    uint64_t off_post_norm;
    float    scale;
    uint32_t reserved;
} G4PleDesc;
#pragma pack(pop)

/* -------------------------------------------------------------------------
 * Cross-platform file mapping
 * ------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *base;
    uint64_t size;
#ifdef _WIN32
    HANDLE hFile;
    HANDLE hMap;
#else
    int fd;
#endif
} MappedFile;

static int map_file_ro(const char *path, MappedFile *mf) {
    memset(mf, 0, sizeof(*mf));
#ifdef _WIN32
    mf->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (mf->hFile == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER li;
    if (!GetFileSizeEx(mf->hFile, &li)) {
        CloseHandle(mf->hFile);
        return -1;
    }
    mf->size = (uint64_t)li.QuadPart;
    mf->hMap = CreateFileMappingA(mf->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mf->hMap) {
        CloseHandle(mf->hFile);
        return -1;
    }
    mf->base = (const uint8_t *)MapViewOfFile(mf->hMap, FILE_MAP_READ, 0, 0, 0);
    if (!mf->base) {
        CloseHandle(mf->hMap);
        CloseHandle(mf->hFile);
        return -1;
    }
#else
    mf->fd = open(path, O_RDONLY);
    if (mf->fd < 0) return -1;
    struct stat st;
    if (fstat(mf->fd, &st) != 0) {
        close(mf->fd);
        return -1;
    }
    mf->size = (uint64_t)st.st_size;
    void *p = mmap(NULL, (size_t)mf->size, PROT_READ, MAP_PRIVATE, mf->fd, 0);
    if (p == MAP_FAILED) {
        close(mf->fd);
        return -1;
    }
    mf->base = (const uint8_t *)p;
#endif
    return 0;
}

static void unmap_file(MappedFile *mf) {
    if (!mf->base) return;
#ifdef _WIN32
    UnmapViewOfFile(mf->base);
    CloseHandle(mf->hMap);
    CloseHandle(mf->hFile);
#else
    munmap((void *)mf->base, (size_t)mf->size);
    close(mf->fd);
#endif
    memset(mf, 0, sizeof(*mf));
}

/* -------------------------------------------------------------------------
 * IEEE-754 float16 -> float32 (exact bit conversion)
 * ------------------------------------------------------------------------- */
static inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t m = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 113;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                e--;
            }
            m &= 0x03FFu;
            bits = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* -------------------------------------------------------------------------
 * Q4_0 helpers (18 bytes / 32 weights, low nibble = even, high = odd)
 * ------------------------------------------------------------------------- */
static inline size_t q4_row_bytes(uint32_t cols) {
    return (size_t)(cols / Q4_0_BLOCK_ELEMS) * Q4_0_BLOCK_BYTES;
}

static void dequant_q4_0_row(float *dst, const uint8_t *src, uint32_t cols) {
    uint32_t nb = cols / Q4_0_BLOCK_ELEMS;
    for (uint32_t b = 0; b < nb; b++) {
        uint16_t h;
        memcpy(&h, src, 2);
        float d = f16_to_f32(h);
        src += 2;
        for (int i = 0; i < 16; i++) {
            uint8_t byte = src[i];
            int lo = (int)(byte & 0x0Fu) - 8;
            int hi = (int)((byte >> 4) & 0x0Fu) - 8;
            dst[0] = (float)lo * d;
            dst[1] = (float)hi * d;
            dst += 2;
        }
        src += 16;
    }
}

static void q4_0_matvec(float *out, const uint8_t *w, const float *x,
                        uint32_t rows, uint32_t cols) {
    size_t rbytes = q4_row_bytes(cols);
    uint32_t nb = cols / Q4_0_BLOCK_ELEMS;
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *row = w + (size_t)r * rbytes;
        const float *xp = x;
        float sum = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
            uint16_t h;
            memcpy(&h, row, 2);
            float d = f16_to_f32(h);
            row += 2;
            float bsum = 0.0f;
            for (int i = 0; i < 16; i++) {
                uint8_t byte = row[i];
                bsum += (float)((int)(byte & 0x0Fu) - 8) * xp[0];
                bsum += (float)((int)((byte >> 4) & 0x0Fu) - 8) * xp[1];
                xp += 2;
            }
            row += 16;
            sum += bsum * d;
        }
        out[r] = sum;
    }
}

/* -------------------------------------------------------------------------
 * Gemma 4 math primitives
 * ------------------------------------------------------------------------- */
static void rmsnorm_f32(float *out, const float *x, const float *w,
                        uint32_t n, float eps, int plus_one) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (uint32_t i = 0; i < n; i++) {
        float s = w ? (plus_one ? (1.0f + w[i]) : w[i]) : 1.0f;
        out[i] = x[i] * inv * s;
    }
}

static inline float gelu_tanh_scalar(float x) {
    const float k = 0.7978845608f; /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

static void geglu_f32(float *out, const float *gate, const float *up, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        out[i] = gelu_tanh_scalar(gate[i]) * up[i];
    }
}

static void softcap_f32(float *x, uint32_t n, float cap) {
    if (cap <= 0.0f) return;
    float inv = 1.0f / cap;
    for (uint32_t i = 0; i < n; i++) x[i] = cap * tanhf(x[i] * inv);
}

static void softmax_f32(float *x, uint32_t n) {
    float m = x[0];
    for (uint32_t i = 1; i < n; i++) if (x[i] > m) m = x[i];
    float s = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - m);
        s += x[i];
    }
    float inv = 1.0f / s;
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
}

static void apply_rope_f32(float *vec, uint32_t n_heads, uint32_t head_dim,
                           uint32_t rotary_dim, uint32_t pos, float theta) {
    uint32_t half = rotary_dim / 2u;
    if (half == 0) return;
    for (uint32_t j = 0; j < half; j++) {
        float freq = 1.0f / powf(theta, (2.0f * (float)j) / (float)rotary_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle);
        float s = sinf(angle);
        for (uint32_t h = 0; h < n_heads; h++) {
            float *vh = vec + (size_t)h * head_dim;
            float x1 = vh[j];
            float x2 = vh[j + half];
            vh[j]        = x1 * c - x2 * s;
            vh[j + half] = x1 * s + x2 * c;
        }
    }
}

/* -------------------------------------------------------------------------
 * Tokenizer loader (embedded UTF-8 table in .g4bin)
 * ------------------------------------------------------------------------- */
typedef struct {
    char  **pieces;
    uint16_t *lens;
    float  *scores;
    uint32_t vocab_size;
} Tokenizer;

static int load_tokenizer(const uint8_t *base, uint64_t off, uint64_t bytes,
                          Tokenizer *tok) {
    memset(tok, 0, sizeof(*tok));
    if (bytes < 4) return -1;
    const uint8_t *p = base + off;
    const uint8_t *end = p + bytes;
    uint32_t v;
    memcpy(&v, p, 4);
    p += 4;
    tok->vocab_size = v;
    tok->pieces = (char **)calloc(v, sizeof(char *));
    tok->lens   = (uint16_t *)calloc(v, sizeof(uint16_t));
    tok->scores = (float *)calloc(v, sizeof(float));
    if (!tok->pieces || !tok->lens || !tok->scores) return -1;

    for (uint32_t i = 0; i < v; i++) {
        if (p + 2 > end) return -1;
        uint16_t len;
        memcpy(&len, p, 2);
        p += 2;
        if (p + len + 4 > end) return -1;
        char *s = (char *)malloc((size_t)len + 1);
        if (!s) return -1;
        memcpy(s, p, len);
        s[len] = '\0';
        p += len;
        float sc;
        memcpy(&sc, p, 4);
        p += 4;
        tok->pieces[i] = s;
        tok->lens[i] = len;
        tok->scores[i] = sc;
    }
    return 0;
}

static void free_tokenizer(Tokenizer *tok) {
    if (!tok->pieces) return;
    for (uint32_t i = 0; i < tok->vocab_size; i++) free(tok->pieces[i]);
    free(tok->pieces);
    free(tok->lens);
    free(tok->scores);
    memset(tok, 0, sizeof(*tok));
}

static uint32_t encode_greedy(const Tokenizer *tok, const char *text,
                              uint32_t *out, uint32_t max_out) {
    /* Simple byte/exact-piece encoder for embedded tables */
    size_t len = strlen(text);
    uint32_t n = 0;
    for (size_t i = 0; i < len && n < max_out; ) {
        int best_id = -1;
        uint16_t best_len = 0;
        for (uint32_t v = 0; v < tok->vocab_size; v++) {
            uint16_t pl = tok->lens[v];
            if (pl == 0 || pl <= best_len || i + pl > len) continue;
            if (memcmp(text + i, tok->pieces[v], pl) == 0) {
                best_len = pl;
                best_id = (int)v;
            }
        }
        if (best_id >= 0) {
            out[n++] = (uint32_t)best_id;
            i += best_len;
        } else {
            out[n++] = (uint8_t)text[i];
            i++;
        }
    }
    return n;
}

/* -------------------------------------------------------------------------
 * Runtime & forward pass
 * ------------------------------------------------------------------------- */
typedef struct {
    const G4Header    *hdr;
    const G4LayerDesc *layers;
    const uint8_t     *base;

    float *x, *xb, *xb2;
    float *q, *k, *v, *att;
    float *hb, *hb2;
    float *ple_buf, *ple_tok;
    float *logits;

    float **kv_k; /* [n_layers] allocated only for non-shared layers */
    float **kv_v; /* [n_layers] allocated only for non-shared & !K_EQ_V layers */
} Runtime;

static int init_runtime(Runtime *rt, const MappedFile *mf) {
    memset(rt, 0, sizeof(*rt));
    if (mf->size < sizeof(G4Header)) return -1;
    const G4Header *h = (const G4Header *)mf->base;
    if (h->magic != G4BIN_MAGIC || h->version != G4BIN_VERSION) return -1;

    rt->hdr = h;
    rt->base = mf->base;
    rt->layers = (const G4LayerDesc *)(mf->base + h->off_layer_table);

    uint32_t max_hd = h->global_head_dim > h->head_dim ? h->global_head_dim : h->head_dim;
    uint32_t max_nkv = h->n_kv_heads_global > h->n_kv_heads ? h->n_kv_heads_global : h->n_kv_heads;
    size_t max_q = (size_t)h->n_heads * max_hd;
    size_t max_kv = (size_t)max_nkv * max_hd;

    rt->x       = (float *)calloc(h->dim, sizeof(float));
    rt->xb      = (float *)calloc(h->dim, sizeof(float));
    rt->xb2     = (float *)calloc(h->dim, sizeof(float));
    rt->q       = (float *)calloc(max_q, sizeof(float));
    rt->k       = (float *)calloc(max_kv, sizeof(float));
    rt->v       = (float *)calloc(max_kv, sizeof(float));
    rt->att     = (float *)calloc(h->max_seq_len, sizeof(float));
    rt->hb      = (float *)calloc(h->intermediate, sizeof(float));
    rt->hb2     = (float *)calloc(h->intermediate, sizeof(float));
    rt->ple_buf = (float *)calloc(h->ple_dim ? h->ple_dim : 1, sizeof(float));
    rt->ple_tok = (float *)calloc(h->ple_dim ? h->ple_dim : 1, sizeof(float));
    rt->logits  = (float *)calloc(h->vocab_size, sizeof(float));
    rt->kv_k    = (float **)calloc(h->n_layers, sizeof(float *));
    rt->kv_v    = (float **)calloc(h->n_layers, sizeof(float *));

    if (!rt->x || !rt->xb || !rt->xb2 || !rt->q || !rt->k || !rt->v ||
        !rt->att || !rt->hb || !rt->hb2 || !rt->logits || !rt->kv_k || !rt->kv_v) {
        return -1;
    }

    for (uint32_t i = 0; i < h->n_layers; i++) {
        const G4LayerDesc *ld = &rt->layers[i];
        if (ld->flags & G4L_FLAG_KV_SHARED) continue;
        size_t kv_dim = (size_t)ld->n_kv_heads * ld->head_dim;
        rt->kv_k[i] = (float *)calloc((size_t)h->max_seq_len * kv_dim, sizeof(float));
        if (!rt->kv_k[i]) return -1;
        if (!(ld->flags & G4L_FLAG_K_EQ_V)) {
            rt->kv_v[i] = (float *)calloc((size_t)h->max_seq_len * kv_dim, sizeof(float));
            if (!rt->kv_v[i]) return -1;
        }
    }
    return 0;
}

static void free_runtime(Runtime *rt) {
    if (!rt->hdr) return;
    for (uint32_t i = 0; i < rt->hdr->n_layers; i++) {
        free(rt->kv_k[i]);
        free(rt->kv_v[i]);
    }
    free(rt->kv_k);
    free(rt->kv_v);
    free(rt->x); free(rt->xb); free(rt->xb2);
    free(rt->q); free(rt->k); free(rt->v); free(rt->att);
    free(rt->hb); free(rt->hb2);
    free(rt->ple_buf); free(rt->ple_tok);
    free(rt->logits);
    memset(rt, 0, sizeof(*rt));
}

static float *forward_token(Runtime *rt, uint32_t token_id, uint32_t pos) {
    const G4Header *h = rt->hdr;
    const uint8_t *base = rt->base;
    int plus_one = (h->flags & G4_FLAG_RMS_PLUS_ONE) != 0;

    if (token_id >= h->vocab_size) token_id = 0;
    if (pos >= h->max_seq_len) pos = h->max_seq_len - 1;

    /* 1. Embedding lookup + scale */
    size_t emb_row = q4_row_bytes(h->dim);
    dequant_q4_0_row(rt->x, base + h->off_embed + (size_t)token_id * emb_row, h->dim);
    for (uint32_t i = 0; i < h->dim; i++) rt->x[i] *= h->embed_scale;

    /* 2. Decoder layers */
    for (uint32_t l = 0; l < h->n_layers; l++) {
        const G4LayerDesc *ld = &rt->layers[l];
        int is_global = (ld->flags & G4L_FLAG_GLOBAL) != 0;
        int is_shared = (ld->flags & G4L_FLAG_KV_SHARED) != 0;
        int k_eq_v    = (ld->flags & G4L_FLAG_K_EQ_V) != 0;
        uint32_t hd   = ld->head_dim;
        uint32_t nkvh = ld->n_kv_heads;
        uint32_t q_dim  = h->n_heads * hd;
        uint32_t kv_dim = nkvh * hd;
        uint32_t rotary_dim = is_global ? (uint32_t)((float)hd * h->rope_global_partial) : hd;
        float theta = is_global ? h->rope_global_theta : h->rope_local_theta;

        /* Pre-attention norm */
        rmsnorm_f32(rt->xb, rt->x, (const float *)(base + ld->off_input_norm),
                    h->dim, h->rms_eps, plus_one);

        /* Q projection + Q-norm + RoPE */
        q4_0_matvec(rt->q, base + ld->off_wq, rt->xb, q_dim, h->dim);
        if (ld->off_q_norm) {
            const float *qn = (const float *)(base + ld->off_q_norm);
            for (uint32_t hh = 0; hh < h->n_heads; hh++) {
                float *qh = rt->q + (size_t)hh * hd;
                rmsnorm_f32(qh, qh, qn, hd, h->rms_eps, plus_one);
            }
        }
        apply_rope_f32(rt->q, h->n_heads, hd, rotary_dim, pos, theta);

        /* K/V projection (skipped for KV-shared layers) */
        if (!is_shared) {
            q4_0_matvec(rt->k, base + ld->off_wk, rt->xb, kv_dim, h->dim);
            if (ld->off_k_norm) {
                const float *kn = (const float *)(base + ld->off_k_norm);
                for (uint32_t hh = 0; hh < nkvh; hh++) {
                    float *kh = rt->k + (size_t)hh * hd;
                    rmsnorm_f32(kh, kh, kn, hd, h->rms_eps, plus_one);
                }
            }
            apply_rope_f32(rt->k, nkvh, hd, rotary_dim, pos, theta);
            memcpy(rt->kv_k[l] + (size_t)pos * kv_dim, rt->k, (size_t)kv_dim * sizeof(float));

            if (!k_eq_v) {
                q4_0_matvec(rt->v, base + ld->off_wv, rt->xb, kv_dim, h->dim);
                memcpy(rt->kv_v[l] + (size_t)pos * kv_dim, rt->v, (size_t)kv_dim * sizeof(float));
            }
        }

        /* Hybrid attention (sliding window or global) reading from kv_source */
        uint32_t src = ld->kv_source;
        const G4LayerDesc *sld = &rt->layers[src];
        int src_k_eq_v = (sld->flags & G4L_FLAG_K_EQ_V) != 0;
        const float *k_cache = rt->kv_k[src];
        const float *v_cache = src_k_eq_v ? rt->kv_k[src] : rt->kv_v[src];
        uint32_t seq_len = pos + 1;
        uint32_t start = (!is_global && seq_len > h->sliding_window)
                             ? (seq_len - h->sliding_window)
                             : 0;
        uint32_t n_att = seq_len - start;
        uint32_t group = h->n_heads / nkvh;
        float inv_sqrt_d = 1.0f / sqrtf((float)hd);

        /* Compute into rt->hb temporarily? No, use rt->xb2 after per-head into hb?
         * Safely write attention output into a slice of rt->hb (if inter >= q_dim)
         * or allocate local buffer on stack/heap via q reuse isn't safe — use malloc once?
         * Here hb is always >= dim, and for E4B inter > q_dim, fallback to xb if needed. */
        float *attn_out = (h->intermediate >= q_dim) ? rt->hb : (float *)malloc((size_t)q_dim * sizeof(float));
        for (uint32_t hh = 0; hh < h->n_heads; hh++) {
            uint32_t kvh = hh / group;
            const float *qh = rt->q + (size_t)hh * hd;
            for (uint32_t t = 0; t < n_att; t++) {
                const float *kt = k_cache + (size_t)(start + t) * kv_dim + (size_t)kvh * hd;
                float dot = 0.0f;
                for (uint32_t d = 0; d < hd; d++) dot += qh[d] * kt[d];
                rt->att[t] = dot * inv_sqrt_d;
            }
            softmax_f32(rt->att, n_att);
            float *oh = attn_out + (size_t)hh * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            for (uint32_t t = 0; t < n_att; t++) {
                float p = rt->att[t];
                const float *vt = v_cache + (size_t)(start + t) * kv_dim + (size_t)kvh * hd;
                for (uint32_t d = 0; d < hd; d++) oh[d] += p * vt[d];
            }
        }
        q4_0_matvec(rt->xb2, base + ld->off_wo, attn_out, h->dim, q_dim);
        if (attn_out != rt->hb) free(attn_out);

        rmsnorm_f32(rt->xb2, rt->xb2, (const float *)(base + ld->off_post_attn_norm),
                    h->dim, h->rms_eps, plus_one);
        for (uint32_t i = 0; i < h->dim; i++) rt->x[i] += rt->xb2[i];

        /* GeGLU FFN */
        rmsnorm_f32(rt->xb, rt->x, (const float *)(base + ld->off_pre_ffn_norm),
                    h->dim, h->rms_eps, plus_one);
        q4_0_matvec(rt->hb,  base + ld->off_w_gate, rt->xb, h->intermediate, h->dim);
        q4_0_matvec(rt->hb2, base + ld->off_w_up,   rt->xb, h->intermediate, h->dim);
        geglu_f32(rt->hb, rt->hb, rt->hb2, h->intermediate);
        q4_0_matvec(rt->xb2, base + ld->off_w_down, rt->hb, h->dim, h->intermediate);
        rmsnorm_f32(rt->xb2, rt->xb2, (const float *)(base + ld->off_post_ffn_norm),
                    h->dim, h->rms_eps, plus_one);
        for (uint32_t i = 0; i < h->dim; i++) rt->x[i] += rt->xb2[i];

        /* Per-Layer Embedding (PLE) residual gating */
        if ((ld->flags & G4L_FLAG_HAS_PLE) && ld->off_ple_block && h->ple_dim > 0) {
            const G4PleDesc *ple = (const G4PleDesc *)(base + ld->off_ple_block);
            q4_0_matvec(rt->ple_buf, base + ple->off_gate, rt->x, h->ple_dim, h->dim);
            if (ple->off_table) {
                size_t p_row = q4_row_bytes(h->ple_dim);
                dequant_q4_0_row(rt->ple_tok,
                                 base + ple->off_table + (size_t)token_id * p_row,
                                 h->ple_dim);
                geglu_f32(rt->ple_buf, rt->ple_buf, rt->ple_tok, h->ple_dim);
            }
            q4_0_matvec(rt->xb2, base + ple->off_proj, rt->ple_buf, h->dim, h->ple_dim);
            rmsnorm_f32(rt->xb2, rt->xb2, (const float *)(base + ple->off_post_norm),
                        h->dim, h->rms_eps, plus_one);
            float pscale = ple->scale;
            for (uint32_t i = 0; i < h->dim; i++) rt->x[i] += rt->xb2[i] * pscale;
        }
    }

    /* 3. Final norm + tied LM head + optional softcap */
    rmsnorm_f32(rt->x, rt->x, (const float *)(base + h->off_final_norm),
                h->dim, h->rms_eps, plus_one);
    uint64_t lm_off = h->off_lm_head ? h->off_lm_head : h->off_embed;
    q4_0_matvec(rt->logits, base + lm_off, rt->x, h->vocab_size, h->dim);
    softcap_f32(rt->logits, h->vocab_size, h->final_softcap);
    return rt->logits;
}

static uint32_t argmax_f32(const float *x, uint32_t n) {
    uint32_t best = 0;
    float bv = x[0];
    for (uint32_t i = 1; i < n; i++) {
        if (x[i] > bv) { bv = x[i]; best = i; }
    }
    return best;
}

static void print_info(const G4Header *h, uint64_t file_size) {
    printf("============================================================\n");
    printf(" gemma4-e4b-asm (Q4_0 CPU engine — Windows & Linux)\n");
    printf("------------------------------------------------------------\n");
    printf(" File size      : %.2f MiB (%.2f GiB)\n",
           (double)file_size / (1024.0 * 1024.0),
           (double)file_size / (1024.0 * 1024.0 * 1024.0));
    printf(" Architecture   : dim=%u, inter=%u, layers=%u (kv_shared=%u)\n",
           h->dim, h->intermediate, h->n_layers, h->n_kv_shared);
    printf(" Attention      : heads=%u, kv=%u/%u, hd=%u/%u, win=%u\n",
           h->n_heads, h->n_kv_heads, h->n_kv_heads_global,
           h->head_dim, h->global_head_dim, h->sliding_window);
    printf(" PLE / Vocab    : ple_dim=%u, vocab=%u, max_seq=%u\n",
           h->ple_dim, h->vocab_size, h->max_seq_len);
    printf(" RoPE / Softcap : local=%.0f, global=%.0f (p=%.2f), cap=%.1f\n",
           h->rope_local_theta, h->rope_global_theta,
           h->rope_global_partial, h->final_softcap);
    printf("============================================================\n");
}

static double now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER cnt;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

static void sock_send_all(sock_t s, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = send(s, buf + sent, (int)(len - sent), 0);
        if (n <= 0) break;
        sent += (size_t)n;
    }
}

static void http_send(sock_t s, const char *status, const char *ctype,
                      const char *body, size_t body_len) {
    char hdr[256];
    int hlen = snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %llu\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n\r\n",
        status, ctype, (unsigned long long)body_len);
    if (hlen > 0) sock_send_all(s, hdr, (size_t)hlen);
    if (body && body_len > 0) sock_send_all(s, body, body_len);
}

static char *read_file_all(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[rd] = '\0';
    *out_len = rd;
    return buf;
}

static void json_escape(const char *src, char *dst, size_t cap) {
    size_t o = 0;
    for (size_t i = 0; src[i] && o + 6 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') { dst[o++] = '\\'; dst[o++] = (char)c; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20) { o += (size_t)snprintf(dst + o, cap - o, "\\u%04x", c); }
        else dst[o++] = (char)c;
    }
    dst[o] = '\0';
}

static void json_get_string(const char *json, const char *key, char *out, size_t cap) {
    out[0] = '\0';
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return;
    p = strchr(p + strlen(pat), ':');
    if (!p) return;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != '"') return;
    p++;
    size_t o = 0;
    while (*p && *p != '"' && o + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[o++] = '\n';
            else if (*p == 'r') out[o++] = '\r';
            else if (*p == 't') out[o++] = '\t';
            else out[o++] = *p;
            p++;
        } else {
            out[o++] = *p++;
        }
    }
    out[o] = '\0';
}

static int json_get_int(const char *json, const char *key, int defval) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return defval;
    p = strchr(p + strlen(pat), ':');
    if (!p) return defval;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    return atoi(p);
}

static int serve_http(Runtime *rt, const Tokenizer *tok, int have_tok,
                      uint64_t file_size, const char *exe_path,
                      const char *vision_path, int port) {
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[error] WSAStartup failed\n");
        return 1;
    }
#endif
    MappedFile vision_mf;
    memset(&vision_mf, 0, sizeof(vision_mf));
    int vision_loaded = 0;
    /* Try loading web/index.html from cwd or next to executable */
    size_t html_len = 0;
    char *html = read_file_all("web/index.html", &html_len);
    if (!html) html = read_file_all("../web/index.html", &html_len);
    if (!html && exe_path) {
        char pbuf[1024];
        strncpy(pbuf, exe_path, sizeof(pbuf) - 1);
        pbuf[sizeof(pbuf) - 1] = '\0';
        char *sep = strrchr(pbuf, '\\');
        char *sep2 = strrchr(pbuf, '/');
        if (sep2 > sep) sep = sep2;
        if (sep) {
            snprintf(sep + 1, sizeof(pbuf) - (size_t)(sep + 1 - pbuf), "../web/index.html");
            html = read_file_all(pbuf, &html_len);
            if (!html) {
                snprintf(sep + 1, sizeof(pbuf) - (size_t)(sep + 1 - pbuf), "web/index.html");
                html = read_file_all(pbuf, &html_len);
            }
        }
    }

    sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == INVALID_SOCK) {
        fprintf(stderr, "[error] socket() failed\n");
        free(html);
        return 1;
    }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char *)&opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);

    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, 8) != 0) {
        fprintf(stderr, "[error] cannot bind to 127.0.0.1:%d\n", port);
        sock_close(srv);
        free(html);
        return 1;
    }

    printf("[web] Gemma 4 E4B Q4 server listening on http://127.0.0.1:%d\n", port);
    printf("[web] Open that URL in your browser. Press Ctrl+C to stop.\n");
    fflush(stdout);

    static char req[16384];
    static char prompt_buf[2048];
    static char reply_raw[4096];
    static char reply_esc[8192];
    static char resp[16384];
    uint32_t ids[512];

    for (;;) {
        sock_t cli = accept(srv, NULL, NULL);
        if (cli == INVALID_SOCK) continue;

        int total = 0;
        int n;
        while (total < (int)sizeof(req) - 1 &&
               (n = recv(cli, req + total, (int)sizeof(req) - 1 - total, 0)) > 0) {
            total += n;
            req[total] = '\0';
            char *hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                int cl = 0;
                const char *clp = strstr(req, "Content-Length:");
                if (!clp) clp = strstr(req, "content-length:");
                if (clp) cl = atoi(clp + 15);
                int body_got = total - (int)((hdr_end + 4) - req);
                if (body_got >= cl) break;
            }
        }
        req[total] = '\0';

        if (strncmp(req, "GET /api/info", 13) == 0) {
            const G4Header *h = rt->hdr;
            int rlen = snprintf(
                resp, sizeof(resp),
                "{\"dim\":%u,\"intermediate\":%u,\"n_layers\":%u,\"n_kv_shared\":%u,"
                "\"n_heads\":%u,\"ple_dim\":%u,\"vocab_size\":%u,\"max_seq\":%u,"
                "\"file_size\":%llu}",
                h->dim, h->intermediate, h->n_layers, h->n_kv_shared,
                h->n_heads, h->ple_dim, h->vocab_size, h->max_seq_len,
                (unsigned long long)file_size);
            http_send(cli, "200 OK", "application/json; charset=utf-8", resp, (size_t)rlen);
        } else if (strncmp(req, "GET /api/vision", 15) == 0) {
            int rlen = snprintf(
                resp, sizeof(resp),
                "{\"loaded\":%s,\"size\":%llu,\"configured\":%s}",
                vision_loaded ? "true" : "false",
                (unsigned long long)(vision_loaded ? vision_mf.size : 0),
                (vision_path && vision_path[0]) ? "true" : "false");
            http_send(cli, "200 OK", "application/json; charset=utf-8", resp, (size_t)rlen);
        } else if (strncmp(req, "POST /api/vision", 16) == 0) {
            char *body = strstr(req, "\r\n\r\n");
            body = body ? (body + 4) : (char *)"";
            int want = (strstr(body, "true") != NULL);
            const char *err = NULL;
            if (want && !vision_loaded) {
                const char *vp = (vision_path && vision_path[0])
                                     ? vision_path
                                     : "models/mmproj-google_gemma-4-E4B-it-f16.gguf";
                if (map_file_ro(vp, &vision_mf) == 0) {
                    vision_loaded = 1;
                } else {
                    err = "файл визуальной модели не найден (передайте --vision <path>)";
                }
            } else if (!want && vision_loaded) {
                unmap_file(&vision_mf);
                vision_loaded = 0;
            }
            int rlen;
            if (err) {
                rlen = snprintf(resp, sizeof(resp),
                                "{\"loaded\":false,\"size\":0,\"error\":\"%s\"}", err);
            } else {
                rlen = snprintf(resp, sizeof(resp),
                                "{\"loaded\":%s,\"size\":%llu}",
                                vision_loaded ? "true" : "false",
                                (unsigned long long)(vision_loaded ? vision_mf.size : 0));
            }
            http_send(cli, "200 OK", "application/json; charset=utf-8", resp, (size_t)rlen);
        } else if (strncmp(req, "POST /api/chat", 14) == 0) {
            char *body = strstr(req, "\r\n\r\n");
            body = body ? (body + 4) : (char *)"";
            json_get_string(body, "prompt", prompt_buf, sizeof(prompt_buf));
            int max_tok = json_get_int(body, "max_tokens", 64);
            if (max_tok < 1) max_tok = 1;
            if (max_tok > 512) max_tok = 512;

            double t0 = now_ms();
            uint32_t n_in = 0;
            ids[n_in++] = rt->hdr->bos_id;
            if (have_tok) n_in += encode_greedy(tok, prompt_buf, ids + n_in, 500);
            else {
                for (size_t i = 0; prompt_buf[i] && n_in < 500; i++) {
                    ids[n_in++] = (uint8_t)prompt_buf[i];
                }
            }

            float *logits = NULL;
            uint32_t pos = 0;
            for (uint32_t i = 0; i < n_in && pos < rt->hdr->max_seq_len; i++, pos++) {
                logits = forward_token(rt, ids[i], pos);
            }

            size_t rpos = 0;
            int generated = 0;
            for (int g = 0; g < max_tok && pos < rt->hdr->max_seq_len && logits; g++, pos++) {
                uint32_t next = argmax_f32(logits, rt->hdr->vocab_size);
                if (next == rt->hdr->eos_id_1 || next == rt->hdr->eos_id_2) break;
                if (have_tok && next < tok->vocab_size && tok->lens[next] > 0) {
                    for (uint16_t k = 0; k < tok->lens[next] && rpos + 6 < sizeof(reply_raw); k++) {
                        unsigned char ch = (unsigned char)tok->pieces[next][k];
                        if ((ch >= 32 && ch < 127) || ch == '\n' || ch == '\t') {
                            reply_raw[rpos++] = (char)ch;
                        } else {
                            rpos += (size_t)snprintf(reply_raw + rpos, sizeof(reply_raw) - rpos, "[%02X]", ch);
                        }
                    }
                } else if (rpos + 12 < sizeof(reply_raw)) {
                    rpos += (size_t)snprintf(reply_raw + rpos, sizeof(reply_raw) - rpos, "<%u>", next);
                }
                generated++;
                logits = forward_token(rt, next, pos);
            }
            reply_raw[rpos] = '\0';
            double dt = now_ms() - t0;

            json_escape(reply_raw, reply_esc, sizeof(reply_esc));
            int rlen = snprintf(
                resp, sizeof(resp),
                "{\"reply\":\"%s\",\"tokens\":%d,\"ms\":%.1f}",
                reply_esc, generated, dt);
            http_send(cli, "200 OK", "application/json; charset=utf-8", resp, (size_t)rlen);
        } else if (strncmp(req, "GET / ", 6) == 0 || strncmp(req, "GET /index.html", 15) == 0) {
            if (html) {
                http_send(cli, "200 OK", "text/html; charset=utf-8", html, html_len);
            } else {
                const char *fb = "<html><body style='background:#0f1115;color:#eee;font-family:sans-serif'>"
                                 "<h3>Gemma 4 E4B Q4 running</h3><p>Place web/index.html next to binary.</p>"
                                 "</body></html>";
                http_send(cli, "200 OK", "text/html; charset=utf-8", fb, strlen(fb));
            }
        } else {
            const char *nf = "Not Found";
            http_send(cli, "404 Not Found", "text/plain", nf, strlen(nf));
        }

        sock_close(cli);
    }

    if (vision_loaded) unmap_file(&vision_mf);
    sock_close(srv);
    free(html);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.g4bin> [--serve [port]] [--vision <mmproj>] [--dump-logits <ids_csv>] [--gen <n>]\n", argv[0]);
        return 1;
    }

    const char *model_path = argv[1];
    const char *dump_csv = NULL;
    const char *vision_path = NULL;
    int gen_n = 24;
    int serve_port = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            dump_csv = argv[++i];
        } else if (strcmp(argv[i], "--vision") == 0 && i + 1 < argc) {
            vision_path = argv[++i];
        } else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) {
            gen_n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--serve") == 0) {
            serve_port = 8080;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                int p = atoi(argv[i + 1]);
                if (p > 0 && p < 65536) { serve_port = p; i++; }
            }
        }
    }

    MappedFile mf;
    if (map_file_ro(model_path, &mf) != 0) {
        fprintf(stderr, "[error] cannot open/map %s\n", model_path);
        return 2;
    }

    Runtime rt;
    if (init_runtime(&rt, &mf) != 0) {
        fprintf(stderr, "[error] invalid .g4bin or out of memory\n");
        unmap_file(&mf);
        return 3;
    }

    Tokenizer tok;
    int have_tok = (load_tokenizer(mf.base, rt.hdr->off_tokenizer,
                                   rt.hdr->bytes_tokenizer, &tok) == 0);

    if (serve_port > 0) {
        int rc = serve_http(&rt, &tok, have_tok, mf.size, argv[0], vision_path, serve_port);
        if (have_tok) free_tokenizer(&tok);
        free_runtime(&rt);
        unmap_file(&mf);
        return rc;
    }

    /* Verification mode: --dump-logits 2,65,66,67 */
    if (dump_csv) {
        uint32_t ids[256];
        uint32_t cnt = 0;
        const char *p = dump_csv;
        while (*p && cnt < 256) {
            ids[cnt++] = (uint32_t)strtoul(p, (char **)&p, 10);
            if (*p == ',') p++;
        }
        float *logits = NULL;
        for (uint32_t i = 0; i < cnt; i++) logits = forward_token(&rt, ids[i], i);
        if (logits) {
            float mn = logits[0], mx = logits[0];
            for (uint32_t i = 1; i < rt.hdr->vocab_size; i++) {
                if (logits[i] < mn) mn = logits[i];
                if (logits[i] > mx) mx = logits[i];
            }
            uint32_t top1 = argmax_f32(logits, rt.hdr->vocab_size);
            printf("LOGITS_SUMMARY vocab=%u min=%.4f max=%.4f top1=%u\n",
                   rt.hdr->vocab_size, mn, mx, top1);
        }
        if (have_tok) free_tokenizer(&tok);
        free_runtime(&rt);
        unmap_file(&mf);
        return 0;
    }

    /* Interactive terminal chat mode */
    print_info(rt.hdr, mf.size);
    printf("Commands: /info, /help, /exit\n");
    printf("Type a message and press Enter (running on CPU, Q4_0):\n\n");

    char line[1024];
    uint32_t ids[512];
    for (;;) {
        printf("> ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (strcmp(line, "/exit") == 0 || strcmp(line, "/quit") == 0) break;
        if (strcmp(line, "/info") == 0) { print_info(rt.hdr, mf.size); continue; }
        if (strcmp(line, "/help") == 0) {
            printf("  /info  - show loaded .g4bin model parameters\n");
            printf("  /exit  - quit terminal\n");
            printf("  Note: with the tiny synthetic model, output tokens are random bytes.\n");
            printf("        Replace build/test_gemma4_q4.g4bin with a converted Gemma 4 E4B Q4 file.\n");
            continue;
        }

        uint32_t n_in = 0;
        ids[n_in++] = rt.hdr->bos_id;
        if (have_tok) n_in += encode_greedy(&tok, line, ids + n_in, 500);
        else {
            for (size_t i = 0; i < len && n_in < 500; i++) ids[n_in++] = (uint8_t)line[i];
        }

        float *logits = NULL;
        uint32_t pos = 0;
        for (uint32_t i = 0; i < n_in && pos < rt.hdr->max_seq_len; i++, pos++) {
            logits = forward_token(&rt, ids[i], pos);
        }

        printf("gemma4> ");
        for (int g = 0; g < gen_n && pos < rt.hdr->max_seq_len && logits; g++, pos++) {
            uint32_t next = argmax_f32(logits, rt.hdr->vocab_size);
            if (next == rt.hdr->eos_id_1 || next == rt.hdr->eos_id_2) break;
            if (have_tok && next < tok.vocab_size && tok.lens[next] > 0) {
                /* Print printable UTF-8 bytes or hex tag for raw control bytes */
                for (uint16_t k = 0; k < tok.lens[next]; k++) {
                    unsigned char ch = (unsigned char)tok.pieces[next][k];
                    if (ch >= 32 && ch < 127) putchar(ch);
                    else if (ch == '\n' || ch == '\t') putchar(ch);
                    else printf("[%02X]", ch);
                }
            } else {
                printf("<%u>", next);
            }
            fflush(stdout);
            logits = forward_token(&rt, next, pos);
        }
        printf("\n\n");
    }

    if (have_tok) free_tokenizer(&tok);
    free_runtime(&rt);
    unmap_file(&mf);
    return 0;
}
