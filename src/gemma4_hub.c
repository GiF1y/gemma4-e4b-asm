/*
 * gemma4_hub.c — Portable, hardened multi-threaded HTTP hub, async model loader,
 * live CPU/RAM telemetry, SSE streaming proxy, on-demand Vision manager, and
 * universal GPU (Vulkan) -> CPU auto-fallback runner for Gemma 4 E4B Q4_0.
 *
 * Build (Windows MinGW64):
 *   gcc -O2 -Wall -Wextra -static -s src/gemma4_hub.c -o build/gemma4-hub.exe -lws2_32 -lpsapi
 * Build (Linux):
 *   gcc -O2 -Wall -Wextra src/gemma4_hub.c -o build/gemma4-hub -lpthread
 */

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <psapi.h>
typedef SOCKET sock_t;
#define INVALID_SOCK INVALID_SOCKET
#define sock_close(s) closesocket(s)
#define sleep_ms(ms) Sleep(ms)
#define str_ncasecmp _strnicmp
#define str_casecmp  _stricmp
#else
#include <arpa/inet.h>
#include <dirent.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
typedef int sock_t;
#define INVALID_SOCK (-1)
#define sock_close(s) close(s)
#define sleep_ms(ms) usleep((useconds_t)(ms) * 1000u)
#define str_ncasecmp strncasecmp
#define str_casecmp  strcasecmp
#endif

#define REQ_BUF_CAP       (24u * 1024u * 1024u) /* 24 MiB max incoming request body */
#define HDR_BUF_CAP       65536u                /* 64 KiB max incoming HTTP headers */
#define BE_HDR_BUF_CAP    16384u                /* 16 KiB max backend response headers */
#define STREAM_CHUNK_SIZE 16384u                /* 16 KiB streaming proxy chunk */
#define MAX_ACTIVE_CONNS  64
#define PATH_BUF_CAP      2048
#define HEALTH_POLL_ITERS 1200                  /* 1200 * 500ms = 600s (USB 2.0 safe) */
#define HEALTH_POLL_MS    500

enum {
    DEV_MODE_AUTO = 0,
    DEV_MODE_CPU  = 1,
    DEV_MODE_GPU  = 2
};

typedef struct {
    char server_bin[PATH_BUF_CAP];
    char server_dir[PATH_BUF_CAP];
    char gpu_server_bin[PATH_BUF_CAP];
    char gpu_server_dir[PATH_BUF_CAP];
    char model_path[PATH_BUF_CAP];
    char model_lite_path[PATH_BUF_CAP];
    char active_model[16];
    char mmproj_path[PATH_BUF_CAP];
    char web_path[PATH_BUF_CAP];
    char log_path[PATH_BUF_CAP + 32];
    char active_device[16];
    char last_error[512];
    char warning[512];

    int  port;
    int  backend_port;
    int  ctx_size;
    int  threads;
    int  n_cpus;
    int  device_mode;
    int  gpu_available;
    int  lite_available;
    int  ctx_explicit;
    int  threads_explicit;

    int  vision_enabled;
    int  backend_running;
    int  loading;
    int  ready;
    int  desired_vision;
    uint64_t load_gen;

    double load_start_ms;
    double last_load_s;
    double load_peak_pct;
    uint64_t load_peak_bytes;

    uint64_t model_size;
    uint64_t model_lite_size;
    uint64_t mmproj_size;

    /* CPU sampling state */
    uint64_t prev_proc_ticks;
    double   prev_wall_ms;
    double   cpu_percent;

    /* Loaded web HTML */
    char  *html;
    size_t html_len;

    /* Listening socket for graceful shutdown */
    sock_t srv_sock;

#ifdef _WIN32
    PROCESS_INFORMATION pi;
    HANDLE job;
    CRITICAL_SECTION lock;
#else
    pid_t pid;
    pthread_mutex_t lock;
#endif
} HubState;

static HubState g_hub;

#ifdef _WIN32
static volatile LONG g_shutting_down = 0;
static volatile LONG g_active_conns  = 0;
#else
static volatile sig_atomic_t g_shutting_down = 0;
static volatile sig_atomic_t g_child_pid     = 0;
static int g_active_conns = 0;
static pthread_mutex_t g_conn_lock = PTHREAD_MUTEX_INITIALIZER;
#endif

static void hub_lock(void) {
#ifdef _WIN32
    EnterCriticalSection(&g_hub.lock);
#else
    pthread_mutex_lock(&g_hub.lock);
#endif
}

static void hub_unlock(void) {
#ifdef _WIN32
    LeaveCriticalSection(&g_hub.lock);
#else
    pthread_mutex_unlock(&g_hub.lock);
#endif
}

static void conn_inc(void) {
#ifdef _WIN32
    InterlockedIncrement(&g_active_conns);
#else
    pthread_mutex_lock(&g_conn_lock);
    g_active_conns++;
    pthread_mutex_unlock(&g_conn_lock);
#endif
}

static void conn_dec(void) {
#ifdef _WIN32
    InterlockedDecrement(&g_active_conns);
#else
    pthread_mutex_lock(&g_conn_lock);
    g_active_conns--;
    pthread_mutex_unlock(&g_conn_lock);
#endif
}

static int conn_count(void) {
#ifdef _WIN32
    return (int)InterlockedCompareExchange(&g_active_conns, 0, 0);
#else
    pthread_mutex_lock(&g_conn_lock);
    int c = g_active_conns;
    pthread_mutex_unlock(&g_conn_lock);
    return c;
#endif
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

static void copy_str(char *dst, size_t cap, const char *src) {
    if (cap == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t len = strlen(src);
    if (len >= cap) len = cap - 1;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

/* Safe snprintf length clamp so we never pass negative or >= cap to send(). */
static size_t clamp_sn(int ret, size_t cap) {
    if (ret <= 0 || cap == 0) return 0;
    if ((size_t)ret >= cap) return cap - 1;
    return (size_t)ret;
}

static void json_escape(const char *src, char *dst, size_t cap) {
    if (cap == 0) return;
    size_t o = 0;
    for (size_t i = 0; src && src[i] && o + 6 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            dst[o++] = '\\';
            dst[o++] = (char)c;
        } else if (c == '\b') {
            dst[o++] = '\\'; dst[o++] = 'b';
        } else if (c == '\f') {
            dst[o++] = '\\'; dst[o++] = 'f';
        } else if (c == '\n') {
            dst[o++] = '\\'; dst[o++] = 'n';
        } else if (c == '\r') {
            dst[o++] = '\\'; dst[o++] = 'r';
        } else if (c == '\t') {
            dst[o++] = '\\'; dst[o++] = 't';
        } else if (c < 0x20) {
            o += clamp_sn(snprintf(dst + o, cap - o, "\\u%04x", c), cap - o);
        } else {
            dst[o++] = (char)c;
        }
    }
    dst[o] = '\0';
}

/* -------------------------------------------------------------------------
 * Unicode-safe file & argv helpers (UTF-8 internally on both OSes)
 * ------------------------------------------------------------------------- */
#ifdef _WIN32
static wchar_t *utf8_to_wide_alloc(const char *s) {
    if (!s) return NULL;
    int need = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    if (need <= 0) return NULL;
    wchar_t *w = (wchar_t *)malloc((size_t)need * sizeof(wchar_t));
    if (!w) return NULL;
    if (MultiByteToWideChar(CP_UTF8, 0, s, -1, w, need) <= 0) {
        free(w);
        return NULL;
    }
    return w;
}

static char *wide_to_utf8_alloc(const wchar_t *w) {
    if (!w) return NULL;
    int need = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    if (need <= 0) return NULL;
    char *s = (char *)malloc((size_t)need);
    if (!s) return NULL;
    if (WideCharToMultiByte(CP_UTF8, 0, w, -1, s, need, NULL, NULL) <= 0) {
        free(s);
        return NULL;
    }
    return s;
}

/* Minimal CommandLineToArgvW-compatible parser (avoids linking shell32.dll). */
static char **get_utf8_argv(int *out_argc) {
    const wchar_t *cmd = GetCommandLineW();
    int cap = 32, argc = 0;
    char **argv = (char **)calloc((size_t)cap, sizeof(char *));
    if (!argv || !cmd) {
        free(argv);
        *out_argc = 0;
        return NULL;
    }

    const wchar_t *p = cmd;
    /* First token: program name (quotes toggle, no backslash escaping per Win32 spec). */
    while (*p == L' ' || *p == L'\t') p++;
    if (*p) {
        size_t tcap = 256, tlen = 0;
        wchar_t *tok = (wchar_t *)malloc(tcap * sizeof(wchar_t));
        int in_q = 0;
        while (*p && (in_q || (*p != L' ' && *p != L'\t'))) {
            if (*p == L'"') { in_q = !in_q; p++; continue; }
            if (tlen + 2 >= tcap) {
                tcap *= 2;
                wchar_t *nt = (wchar_t *)realloc(tok, tcap * sizeof(wchar_t));
                if (!nt) break;
                tok = nt;
            }
            tok[tlen++] = *p++;
        }
        tok[tlen] = L'\0';
        argv[argc++] = wide_to_utf8_alloc(tok);
        free(tok);
    }

    while (*p) {
        while (*p == L' ' || *p == L'\t') p++;
        if (!*p) break;
        size_t tcap = 256, tlen = 0;
        wchar_t *tok = (wchar_t *)malloc(tcap * sizeof(wchar_t));
        if (!tok) break;
        int in_q = 0;
        while (*p) {
            size_t bs = 0;
            while (*p == L'\\') { bs++; p++; }
            if (*p == L'"') {
                size_t lit = bs / 2;
                while (tlen + lit + 2 >= tcap) {
                    tcap *= 2;
                    wchar_t *nt = (wchar_t *)realloc(tok, tcap * sizeof(wchar_t));
                    if (!nt) goto done_tok;
                    tok = nt;
                }
                for (size_t i = 0; i < lit; i++) tok[tlen++] = L'\\';
                if (bs % 2 == 1) {
                    tok[tlen++] = L'"';
                    p++;
                } else {
                    if (in_q && p[1] == L'"') {
                        tok[tlen++] = L'"';
                        p += 2;
                    } else {
                        in_q = !in_q;
                        p++;
                    }
                }
            } else {
                while (tlen + bs + 2 >= tcap) {
                    tcap *= 2;
                    wchar_t *nt = (wchar_t *)realloc(tok, tcap * sizeof(wchar_t));
                    if (!nt) goto done_tok;
                    tok = nt;
                }
                for (size_t i = 0; i < bs; i++) tok[tlen++] = L'\\';
                if (!*p || (!in_q && (*p == L' ' || *p == L'\t'))) break;
                tok[tlen++] = *p++;
            }
        }
done_tok:
        tok[tlen] = L'\0';
        if (argc + 1 >= cap) {
            cap *= 2;
            char **na = (char **)realloc(argv, (size_t)cap * sizeof(char *));
            if (!na) { free(tok); break; }
            argv = na;
        }
        argv[argc++] = wide_to_utf8_alloc(tok);
        free(tok);
    }
    *out_argc = argc;
    return argv;
}

static void free_utf8_argv(int argc, char **argv) {
    if (!argv) return;
    for (int i = 0; i < argc; i++) free(argv[i]);
    free(argv);
}

/* Exact Windows CommandLineToArgvW quoting for CreateProcessW. */
static int append_wch(wchar_t **buf, size_t *cap, size_t *len, wchar_t ch) {
    if (*len + 2 >= *cap) {
        size_t ncap = (*cap == 0) ? 256 : (*cap * 2);
        wchar_t *nb = (wchar_t *)realloc(*buf, ncap * sizeof(wchar_t));
        if (!nb) return -1;
        *buf = nb;
        *cap = ncap;
    }
    (*buf)[(*len)++] = ch;
    (*buf)[*len] = L'\0';
    return 0;
}

static int append_win_arg(wchar_t **buf, size_t *cap, size_t *len, const char *utf8) {
    wchar_t *arg = utf8_to_wide_alloc(utf8 ? utf8 : "");
    if (!arg) return -1;
    if (*len > 0 && append_wch(buf, cap, len, L' ') != 0) { free(arg); return -1; }

    int need_q = (arg[0] == L'\0');
    for (const wchar_t *p = arg; *p && !need_q; p++) {
        if (*p == L' ' || *p == L'\t' || *p == L'"') need_q = 1;
    }
    if (!need_q) {
        for (const wchar_t *p = arg; *p; p++) {
            if (append_wch(buf, cap, len, *p) != 0) { free(arg); return -1; }
        }
        free(arg);
        return 0;
    }

    if (append_wch(buf, cap, len, L'"') != 0) { free(arg); return -1; }
    for (const wchar_t *p = arg; *p; ) {
        size_t bs = 0;
        while (*p == L'\\') { bs++; p++; }
        if (*p == L'\0') {
            for (size_t i = 0; i < bs * 2; i++) {
                if (append_wch(buf, cap, len, L'\\') != 0) { free(arg); return -1; }
            }
            break;
        } else if (*p == L'"') {
            for (size_t i = 0; i < bs * 2 + 1; i++) {
                if (append_wch(buf, cap, len, L'\\') != 0) { free(arg); return -1; }
            }
            if (append_wch(buf, cap, len, L'"') != 0) { free(arg); return -1; }
            p++;
        } else {
            for (size_t i = 0; i < bs; i++) {
                if (append_wch(buf, cap, len, L'\\') != 0) { free(arg); return -1; }
            }
            if (append_wch(buf, cap, len, *p) != 0) { free(arg); return -1; }
            p++;
        }
    }
    if (append_wch(buf, cap, len, L'"') != 0) { free(arg); return -1; }
    free(arg);
    return 0;
}

static FILE *fopen_utf8_rb(const char *path) {
    wchar_t *wp = utf8_to_wide_alloc(path);
    if (!wp) return NULL;
    FILE *fp = _wfopen(wp, L"rb");
    free(wp);
    return fp;
}

static uint64_t get_file_size(const char *path) {
    if (!path || !path[0]) return 0;
    wchar_t *wp = utf8_to_wide_alloc(path);
    if (!wp) return 0;
    WIN32_FILE_ATTRIBUTE_DATA fad;
    int ok = GetFileAttributesExW(wp, GetFileExInfoStandard, &fad);
    free(wp);
    if (!ok) return 0;
    return ((uint64_t)fad.nFileSizeHigh << 32) | (uint64_t)fad.nFileSizeLow;
}

static void init_exe_dir(char *out, size_t cap) {
    wchar_t wbuf[PATH_BUF_CAP];
    DWORD n = GetModuleFileNameW(NULL, wbuf, PATH_BUF_CAP);
    if (n == 0 || n >= PATH_BUF_CAP) { copy_str(out, cap, "."); return; }
    wbuf[n] = L'\0';
    wchar_t *sep = wcsrchr(wbuf, L'\\');
    wchar_t *sep2 = wcsrchr(wbuf, L'/');
    if (sep2 > sep) sep = sep2;
    if (sep) *sep = L'\0';
    char *u = wide_to_utf8_alloc(wbuf);
    copy_str(out, cap, u ? u : ".");
    free(u);
}

static void set_socket_cloexec(sock_t s) {
    SetHandleInformation((HANDLE)s, HANDLE_FLAG_INHERIT, 0);
}
#else
static FILE *fopen_utf8_rb(const char *path) {
    return fopen(path, "rb");
}

static uint64_t get_file_size(const char *path) {
    if (!path || !path[0]) return 0;
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    return (uint64_t)st.st_size;
}

static void init_exe_dir(char *out, size_t cap) {
    char buf[PATH_BUF_CAP];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) { copy_str(out, cap, "."); return; }
    buf[n] = '\0';
    char *sep = strrchr(buf, '/');
    if (sep) *sep = '\0';
    copy_str(out, cap, buf);
}

static void set_socket_cloexec(sock_t s) {
    int flags = fcntl(s, F_GETFD);
    if (flags >= 0) fcntl(s, F_SETFD, flags | FD_CLOEXEC);
}
#endif

static char *read_file_all(const char *path, size_t *out_len) {
    FILE *fp = fopen_utf8_rb(path);
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0 || sz > 32 * 1024 * 1024) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, fp);
    int ferr = ferror(fp);
    fclose(fp);
    if (ferr) { free(buf); return NULL; }
    buf[rd] = '\0';
    if (out_len) *out_len = rd;
    return buf;
}

/* -------------------------------------------------------------------------
 * Telemetry (RAM & CPU%)
 * ------------------------------------------------------------------------- */
static void get_sys_ram_mb(double *used_mb, double *total_mb) {
    *used_mb = 0.0;
    *total_mb = 0.0;
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        *total_mb = (double)ms.ullTotalPhys / (1024.0 * 1024.0);
        *used_mb  = (double)(ms.ullTotalPhys - ms.ullAvailPhys) / (1024.0 * 1024.0);
    }
#else
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return;
    long long mem_total = 0, mem_avail = 0;
    char key[64];
    long long val = 0;
    while (fscanf(fp, "%63s %lld kB\n", key, &val) == 2) {
        if (strcmp(key, "MemTotal:") == 0) mem_total = val;
        else if (strcmp(key, "MemAvailable:") == 0) mem_avail = val;
    }
    fclose(fp);
    *total_mb = (double)mem_total / 1024.0;
    *used_mb  = (double)(mem_total - mem_avail) / 1024.0;
#endif
}

static void get_backend_metrics_locked(double *proc_ram_mb, double *cpu_pct) {
    *proc_ram_mb = 0.0;
    *cpu_pct = 0.0;
    if (!g_hub.backend_running) {
        g_hub.prev_proc_ticks = 0;
        g_hub.prev_wall_ms = 0.0;
        g_hub.cpu_percent = 0.0;
        return;
    }
#ifdef _WIN32
    if (!g_hub.pi.hProcess) return;
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(g_hub.pi.hProcess, &pmc, sizeof(pmc))) {
        *proc_ram_mb = (double)pmc.WorkingSetSize / (1024.0 * 1024.0);
    }
    FILETIME ft_create, ft_exit, ft_kernel, ft_user;
    if (GetProcessTimes(g_hub.pi.hProcess, &ft_create, &ft_exit, &ft_kernel, &ft_user)) {
        ULARGE_INTEGER k, u;
        k.LowPart = ft_kernel.dwLowDateTime; k.HighPart = ft_kernel.dwHighDateTime;
        u.LowPart = ft_user.dwLowDateTime;   u.HighPart = ft_user.dwHighDateTime;
        uint64_t total_100ns = k.QuadPart + u.QuadPart;
        double wall = now_ms();
        if (g_hub.prev_wall_ms > 0.0 && wall > g_hub.prev_wall_ms + 50.0) {
            if (total_100ns >= g_hub.prev_proc_ticks) {
                double dt_100ns = (wall - g_hub.prev_wall_ms) * 10000.0;
                double dp = (double)(total_100ns - g_hub.prev_proc_ticks);
                double pct = (dp / (dt_100ns * (double)(g_hub.n_cpus > 0 ? g_hub.n_cpus : 1))) * 100.0;
                if (pct < 0.0) pct = 0.0;
                if (pct > 100.0) pct = 100.0;
                g_hub.cpu_percent = pct;
            }
            g_hub.prev_proc_ticks = total_100ns;
            g_hub.prev_wall_ms = wall;
        } else if (g_hub.prev_wall_ms == 0.0) {
            g_hub.prev_proc_ticks = total_100ns;
            g_hub.prev_wall_ms = wall;
        }
        *cpu_pct = g_hub.cpu_percent;
    }
#else
    if (g_hub.pid <= 0) return;
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/statm", (int)g_hub.pid);
    FILE *fp = fopen(path, "r");
    if (fp) {
        long size = 0, resident = 0;
        if (fscanf(fp, "%ld %ld", &size, &resident) == 2) {
            *proc_ram_mb = (double)resident * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0);
        }
        fclose(fp);
    }
    snprintf(path, sizeof(path), "/proc/%d/stat", (int)g_hub.pid);
    fp = fopen(path, "r");
    if (fp) {
        char buf[1024];
        size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
        fclose(fp);
        buf[n] = '\0';
        char *rp = strrchr(buf, ')');
        if (rp && rp[1] == ' ') {
            unsigned long long utime = 0, stime = 0;
            /* Fields after ") ": state(3) ppid(4) pgrp(5) session(6) tty(7) tpgid(8)
             * flags(9) minflt(10) cminflt(11) majflt(12) cmajflt(13) utime(14) stime(15) */
            char state = 0;
            long d1, d2, d3, d4, d5;
            unsigned long d6, d7, d8, d9, d10;
            if (sscanf(rp + 2, "%c %ld %ld %ld %ld %ld %lu %lu %lu %lu %lu %llu %llu",
                       &state, &d1, &d2, &d3, &d4, &d5, &d6, &d7, &d8, &d9, &d10,
                       &utime, &stime) == 13) {
                uint64_t total_ticks = (uint64_t)(utime + stime);
                double wall = now_ms();
                long hz = sysconf(_SC_CLK_TCK);
                if (hz <= 0) hz = 100;
                if (g_hub.prev_wall_ms > 0.0 && wall > g_hub.prev_wall_ms + 50.0) {
                    if (total_ticks >= g_hub.prev_proc_ticks) {
                        double dt_s = (wall - g_hub.prev_wall_ms) / 1000.0;
                        double dproc_s = (double)(total_ticks - g_hub.prev_proc_ticks) / (double)hz;
                        double pct = (dproc_s / (dt_s * (double)(g_hub.n_cpus > 0 ? g_hub.n_cpus : 1))) * 100.0;
                        if (pct < 0.0) pct = 0.0;
                        if (pct > 100.0) pct = 100.0;
                        g_hub.cpu_percent = pct;
                    }
                    g_hub.prev_proc_ticks = total_ticks;
                    g_hub.prev_wall_ms = wall;
                } else if (g_hub.prev_wall_ms == 0.0) {
                    g_hub.prev_proc_ticks = total_ticks;
                    g_hub.prev_wall_ms = wall;
                }
            }
        }
    }
    *cpu_pct = g_hub.cpu_percent;
#endif
}

static uint64_t get_backend_read_bytes_locked(void) {
    if (!g_hub.backend_running) return 0;
#ifdef _WIN32
    if (!g_hub.pi.hProcess) return 0;
    IO_COUNTERS io;
    memset(&io, 0, sizeof(io));
    if (GetProcessIoCounters(g_hub.pi.hProcess, &io)) {
        return (uint64_t)io.ReadTransferCount;
    }
    return 0;
#else
    if (g_hub.pid <= 0) return 0;
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/io", (int)g_hub.pid);
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    unsigned long long rchar = 0, read_bytes = 0;
    char key[64];
    unsigned long long val = 0;
    while (fscanf(fp, "%63s %llu", key, &val) == 2) {
        if (strcmp(key, "rchar:") == 0) rchar = val;
        else if (strcmp(key, "read_bytes:") == 0) read_bytes = val;
    }
    fclose(fp);
    return (read_bytes >= rchar) ? (uint64_t)read_bytes : (uint64_t)rchar;
#endif
}

/* -------------------------------------------------------------------------
 * Socket & HTTP primitives
 * ------------------------------------------------------------------------- */
static void set_sock_timeouts(sock_t s, int recv_ms, int send_ms) {
#ifdef _WIN32
    DWORD rto = (DWORD)(recv_ms > 0 ? recv_ms : 0);
    DWORD sto = (DWORD)(send_ms > 0 ? send_ms : 0);
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&rto, sizeof(rto));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&sto, sizeof(sto));
#else
    struct timeval tv_r, tv_s;
    tv_r.tv_sec = recv_ms / 1000; tv_r.tv_usec = (recv_ms % 1000) * 1000;
    tv_s.tv_sec = send_ms / 1000; tv_s.tv_usec = (send_ms % 1000) * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv_r, sizeof(tv_r));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv_s, sizeof(tv_s));
#endif
}

static void set_tcp_nodelay(sock_t s) {
    int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one));
}

static int sock_send_all(sock_t s, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        size_t chunk = len - sent;
        if (chunk > 65536) chunk = 65536;
#ifdef _WIN32
        int n = send(s, buf + sent, (int)chunk, 0);
#else
        int n = (int)send(s, buf + sent, chunk, MSG_NOSIGNAL);
#endif
        if (n <= 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static void http_send(sock_t s, const char *status, const char *ctype,
                      const char *body, size_t body_len) {
    char hdr[512];
    int hlen = snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %llu\r\n"
        "Cache-Control: no-store\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Connection: close\r\n\r\n",
        status, ctype, (unsigned long long)body_len);
    size_t hs = clamp_sn(hlen, sizeof(hdr));
    if (hs > 0 && sock_send_all(s, hdr, hs) == 0 && body && body_len > 0) {
        sock_send_all(s, body, body_len);
    }
}

static void http_send_empty(sock_t s, const char *status) {
    char hdr[256];
    int hlen = snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %s\r\n"
        "Content-Length: 0\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n\r\n",
        status);
    size_t hs = clamp_sn(hlen, sizeof(hdr));
    if (hs > 0) sock_send_all(s, hdr, hs);
}

static sock_t connect_backend(int port, int timeout_ms) {
    sock_t s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCK) return INVALID_SOCK;
    set_socket_cloexec(s);
    set_sock_timeouts(s, timeout_ms, timeout_ms);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        sock_close(s);
        return INVALID_SOCK;
    }
    return s;
}

static int is_port_free(int port) {
    if (port < 1 || port > 65535) return 0;
    sock_t s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCK) return 0;
#ifdef _WIN32
    int excl = 1;
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&excl, sizeof(excl));
#endif
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    int ok = (bind(s, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    sock_close(s);
    return ok;
}

static int parse_http_status_code(const char *hdr) {
    /* Expect: "HTTP/1.x NNN" */
    if (strncmp(hdr, "HTTP/", 5) != 0) return 0;
    const char *sp = strchr(hdr, ' ');
    if (!sp) return 0;
    while (*sp == ' ') sp++;
    if (!isdigit((unsigned char)sp[0]) || !isdigit((unsigned char)sp[1]) || !isdigit((unsigned char)sp[2])) {
        return 0;
    }
    return (sp[0] - '0') * 100 + (sp[1] - '0') * 10 + (sp[2] - '0');
}

static int backend_health_ok(int port) {
    sock_t s = connect_backend(port, 3000);
    if (s == INVALID_SOCK) return 0;
    const char *req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    if (sock_send_all(s, req, strlen(req)) != 0) {
        sock_close(s);
        return 0;
    }
    char buf[1024];
    int total = 0, n;
    while (total < (int)sizeof(buf) - 1 &&
           (n = (int)recv(s, buf + total, (size_t)((int)sizeof(buf) - 1 - total), 0)) > 0) {
        total += n;
        buf[total] = '\0';
        if (strstr(buf, "\r\n")) break;
    }
    sock_close(s);
    buf[total] = '\0';
    return (parse_http_status_code(buf) == 200);
}

/* -------------------------------------------------------------------------
 * Header parsing & security checks
 * ------------------------------------------------------------------------- */
static int find_header_value(const char *hdr, const char *name, char *out, size_t cap) {
    size_t nlen = strlen(name);
    const char *p = hdr;
    int found = 0;
    while ((p = strchr(p, '\n')) != NULL) {
        p++;
        if (p[0] == '\r' || p[0] == '\n' || p[0] == '\0') break;
        if (str_ncasecmp(p, name, nlen) == 0 && p[nlen] == ':') {
            const char *v = p + nlen + 1;
            while (*v == ' ' || *v == '\t') v++;
            const char *end = v;
            while (*end && *end != '\r' && *end != '\n') end++;
            while (end > v && (end[-1] == ' ' || end[-1] == '\t')) end--;
            if (out && cap > 0) {
                size_t l = (size_t)(end - v);
                if (l >= cap) l = cap - 1;
                memcpy(out, v, l);
                out[l] = '\0';
            }
            found++;
        }
    }
    return found;
}

/* Returns: 0 ok, -1 invalid/overflow/chunked, -2 duplicate conflicting */
static int parse_content_length_strict(const char *hdr, uint64_t *out_cl) {
    *out_cl = 0;
    char te[128];
    if (find_header_value(hdr, "Transfer-Encoding", te, sizeof(te)) > 0) {
        return -1;
    }
    const char *p = hdr;
    int count = 0;
    while ((p = strchr(p, '\n')) != NULL) {
        p++;
        if (p[0] == '\r' || p[0] == '\n' || p[0] == '\0') break;
        if (str_ncasecmp(p, "Content-Length:", 15) == 0) {
            const char *v = p + 15;
            while (*v == ' ' || *v == '\t') v++;
            if (!isdigit((unsigned char)*v)) return -1;
            errno = 0;
            char *endp = NULL;
            unsigned long long val = strtoull(v, &endp, 10);
            if (errno == ERANGE || endp == v) return -1;
            while (*endp == ' ' || *endp == '\t') endp++;
            if (*endp != '\r' && *endp != '\n' && *endp != '\0') return -1;
            if (count > 0 && (uint64_t)val != *out_cl) return -2;
            *out_cl = (uint64_t)val;
            count++;
        }
    }
    return 0;
}

static int host_is_loopback(const char *host) {
    if (!host || !host[0]) return 1; /* allow HTTP/1.0 absent Host */
    if (str_ncasecmp(host, "127.0.0.1", 9) == 0) {
        return (host[9] == '\0' || host[9] == ':');
    }
    if (str_ncasecmp(host, "localhost", 9) == 0) {
        return (host[9] == '\0' || host[9] == ':');
    }
    if (strncmp(host, "[::1]", 5) == 0) {
        return (host[5] == '\0' || host[5] == ':');
    }
    return 0;
}

static int origin_is_allowed(const char *origin, int port) {
    if (!origin || !origin[0]) return 1; /* non-browser CLI clients */
    char ok1[64], ok2[64], ok3[64];
    snprintf(ok1, sizeof(ok1), "http://127.0.0.1:%d", port);
    snprintf(ok2, sizeof(ok2), "http://localhost:%d", port);
    snprintf(ok3, sizeof(ok3), "http://[::1]:%d", port);
    return (str_casecmp(origin, ok1) == 0 ||
            str_casecmp(origin, ok2) == 0 ||
            str_casecmp(origin, ok3) == 0);
}

static int csrf_check_ok(const char *hdr, int is_post, int port) {
    char val[256];
    if (find_header_value(hdr, "Host", val, sizeof(val)) > 0) {
        if (!host_is_loopback(val)) return 0;
    }
    if (is_post) {
        if (find_header_value(hdr, "Origin", val, sizeof(val)) > 0) {
            if (!origin_is_allowed(val, port)) return 0;
        }
        if (find_header_value(hdr, "Sec-Fetch-Site", val, sizeof(val)) > 0) {
            if (str_casecmp(val, "cross-site") == 0) return 0;
        }
    }
    return 1;
}

/* Strict boolean parser for POST /api/vision.
 * Accepts {"enable":true|false}, {"enabled":true|false}, {"vision":true|false},
 * or bare true/false. Returns 0 on success, -1 on invalid payload. */
static int parse_vision_bool(const char *body, int *out_val) {
    if (!body) return -1;
    const char *p = body;
    while (isspace((unsigned char)*p)) p++;
    if (strncmp(p, "true", 4) == 0) {
        const char *e = p + 4;
        while (isspace((unsigned char)*e)) e++;
        if (*e == '\0') { *out_val = 1; return 0; }
    }
    if (strncmp(p, "false", 5) == 0) {
        const char *e = p + 5;
        while (isspace((unsigned char)*e)) e++;
        if (*e == '\0') { *out_val = 0; return 0; }
    }
    if (*p != '{') return -1;
    p++;
    while (*p) {
        while (isspace((unsigned char)*p) || *p == ',') p++;
        if (*p == '}' || *p == '\0') break;
        if (*p != '"') return -1;
        p++;
        const char *ks = p;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else p++;
        }
        if (*p != '"') return -1;
        size_t klen = (size_t)(p - ks);
        p++;
        while (isspace((unsigned char)*p)) p++;
        if (*p != ':') return -1;
        p++;
        while (isspace((unsigned char)*p)) p++;

        int is_target = ((klen == 6 && strncmp(ks, "enable", 6) == 0) ||
                         (klen == 7 && strncmp(ks, "enabled", 7) == 0) ||
                         (klen == 6 && strncmp(ks, "vision", 6) == 0));

        if (strncmp(p, "true", 4) == 0 && (p[4] == ',' || p[4] == '}' || isspace((unsigned char)p[4]))) {
            p += 4;
            if (is_target) { *out_val = 1; return 0; }
        } else if (strncmp(p, "false", 5) == 0 && (p[5] == ',' || p[5] == '}' || isspace((unsigned char)p[5]))) {
            p += 5;
            if (is_target) { *out_val = 0; return 0; }
        } else if (strncmp(p, "null", 4) == 0) {
            p += 4;
        } else if (*p == '"') {
            p++;
            while (*p && *p != '"') {
                if (*p == '\\' && p[1]) p += 2;
                else p++;
            }
            if (*p == '"') p++;
        } else {
            while (*p && *p != ',' && *p != '}') p++;
        }
    }
    return -1;
}

/* -------------------------------------------------------------------------
 * Child process management (Job Object / PDEATHSIG / logging / GPU fallback)
 * ------------------------------------------------------------------------- */
static void stop_backend_locked(void) {
    g_hub.ready = 0;
    g_hub.vision_enabled = 0;
#ifdef _WIN32
    if (g_hub.pi.hProcess) {
        TerminateProcess(g_hub.pi.hProcess, 1);
        WaitForSingleObject(g_hub.pi.hProcess, 1500);
        CloseHandle(g_hub.pi.hProcess);
        g_hub.pi.hProcess = NULL;
    }
    if (g_hub.pi.hThread) {
        CloseHandle(g_hub.pi.hThread);
        g_hub.pi.hThread = NULL;
    }
    memset(&g_hub.pi, 0, sizeof(g_hub.pi));
#else
    if (g_hub.pid > 0) {
        pid_t p = g_hub.pid;
        kill(-p, SIGTERM);
        kill(p, SIGTERM);
        int status = 0;
        int reaped = 0;
        for (int i = 0; i < 30; i++) {
            if (waitpid(p, &status, WNOHANG) != 0) { reaped = 1; break; }
            sleep_ms(100);
        }
        if (!reaped) {
            kill(-p, SIGKILL);
            kill(p, SIGKILL);
            waitpid(p, &status, 0);
        }
        g_hub.pid = 0;
        g_child_pid = 0;
    }
#endif
    g_hub.backend_running = 0;
    g_hub.prev_proc_ticks = 0;
    g_hub.prev_wall_ms = 0.0;
    g_hub.cpu_percent = 0.0;
}

static const char *get_active_model_path_locked(void) {
    if (strcmp(g_hub.active_model, "e2b") == 0 && g_hub.lite_available) {
        return g_hub.model_lite_path;
    }
    return g_hub.model_path;
}

static uint64_t get_active_model_size_locked(void) {
    if (strcmp(g_hub.active_model, "e2b") == 0 && g_hub.lite_available) {
        return g_hub.model_lite_size;
    }
    return g_hub.model_size;
}

static void check_ram_warning_locked(int enable_vision, const char *device) {
    double sys_used = 0.0, sys_total = 0.0;
    get_sys_ram_mb(&sys_used, &sys_total);
    char ram_msg[256];
    ram_msg[0] = '\0';
    if (sys_total > 0.0) {
        double avail_mb = sys_total - sys_used;
        double model_mb = (double)get_active_model_size_locked() / (1024.0 * 1024.0);
        double mmproj_mb = enable_vision ? ((double)g_hub.mmproj_size / (1024.0 * 1024.0)) : 0.0;
        double need_mb = model_mb * 1.08 + mmproj_mb * 1.05 + (enable_vision ? 900.0 : 512.0);
        if (strcmp(device, "gpu") == 0) {
            if (sys_total < 6200.0) {
                snprintf(ram_msg, sizeof(ram_msg),
                         "Мало ОЗУ (%.1f ГБ): на слабом ПК возможны тормоза",
                         sys_total / 1024.0);
            }
        } else if (avail_mb < need_mb) {
            snprintf(ram_msg, sizeof(ram_msg),
                     "Мало свободной ОЗУ: доступно %.1f ГБ, требуется ~%.1f ГБ — возможны тормоза или сбой",
                     avail_mb / 1024.0, need_mb / 1024.0);
        } else if (sys_total < 8200.0 && enable_vision) {
            snprintf(ram_msg, sizeof(ram_msg),
                     "Режим Vision на ПК с %.1f ГБ ОЗУ может вызывать подкачку",
                     sys_total / 1024.0);
        }
    }
    if (g_hub.warning[0] && ram_msg[0]) {
        char combined[sizeof(g_hub.warning) + sizeof(ram_msg) + 4];
        snprintf(combined, sizeof(combined), "%s. %s", g_hub.warning, ram_msg);
        copy_str(g_hub.warning, sizeof(g_hub.warning), combined);
    } else if (ram_msg[0]) {
        copy_str(g_hub.warning, sizeof(g_hub.warning), ram_msg);
    }
}

/* Spawn one backend attempt (GPU or CPU). Returns:
 *   0  = READY
 *   1  = superseded by newer load_gen / shutdown
 *  -1  = failed (spawn/crash/timeout) */
static int run_backend_attempt(int enable_vision, int use_gpu, uint64_t gen, char *err_out, size_t err_cap) {
    const char *bin = use_gpu ? g_hub.gpu_server_bin : g_hub.server_bin;
    const char *dir = use_gpu ? g_hub.gpu_server_dir : g_hub.server_dir;
    const char *dev_name = use_gpu ? "gpu" : "cpu";

    hub_lock();
    if (g_hub.load_gen != gen || g_shutting_down) {
        hub_unlock();
        return 1;
    }
    stop_backend_locked();

    /* Pick a free backend port AFTER stopping our own previous backend */
    int bport = g_hub.backend_port;
    if (!is_port_free(bport)) {
        int found = 0;
        for (int p = g_hub.port + 1; p < g_hub.port + 32 && p <= 65535; p++) {
            if (p != g_hub.port && is_port_free(p)) {
                bport = p;
                found = 1;
                break;
            }
        }
        if (!found) {
            for (int p = 18081; p < 18120; p++) {
                if (p != g_hub.port && is_port_free(p)) {
                    bport = p;
                    found = 1;
                    break;
                }
            }
        }
        if (!found) {
            snprintf(err_out, err_cap, "Нет свободного локального порта для движка");
            hub_unlock();
            return -1;
        }
    }
    g_hub.backend_port = bport;
    copy_str(g_hub.active_device, sizeof(g_hub.active_device), dev_name);
    const char *mpath = get_active_model_path_locked();
    int use_vis = (enable_vision && strcmp(g_hub.active_model, "e4b") == 0 && g_hub.mmproj_size > 0);
    g_hub.desired_vision = use_vis;
    g_hub.load_start_ms = now_ms();
    check_ram_warning_locked(use_vis, dev_name);

    printf("[hub] Starting backend (model=%s, %s, %s, port=%d, ctx=%d, t=%d)...\n",
           g_hub.active_model, dev_name, use_vis ? "TEXT+VISION" : "TEXT-ONLY",
           bport, g_hub.ctx_size, g_hub.threads);
    fflush(stdout);

#ifdef _WIN32
    /* Build properly quoted UTF-16 command line */
    wchar_t *cmd = NULL;
    size_t ccap = 0, clen = 0;
    char pstr[16], cstr[16], tstr[16];
    snprintf(pstr, sizeof(pstr), "%d", bport);
    snprintf(cstr, sizeof(cstr), "%d", g_hub.ctx_size);
    snprintf(tstr, sizeof(tstr), "%d", g_hub.threads);

    int qerr = 0;
    qerr |= append_win_arg(&cmd, &ccap, &clen, bin);
    qerr |= append_win_arg(&cmd, &ccap, &clen, "-m");
    qerr |= append_win_arg(&cmd, &ccap, &clen, mpath);
    if (use_vis) {
        qerr |= append_win_arg(&cmd, &ccap, &clen, "--mmproj");
        qerr |= append_win_arg(&cmd, &ccap, &clen, g_hub.mmproj_path);
    }
    if (use_gpu) {
        qerr |= append_win_arg(&cmd, &ccap, &clen, "-ngl");
        qerr |= append_win_arg(&cmd, &ccap, &clen, "99");
    }
    qerr |= append_win_arg(&cmd, &ccap, &clen, "--host");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "127.0.0.1");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "--port");
    qerr |= append_win_arg(&cmd, &ccap, &clen, pstr);
    qerr |= append_win_arg(&cmd, &ccap, &clen, "-c");
    qerr |= append_win_arg(&cmd, &ccap, &clen, cstr);
    qerr |= append_win_arg(&cmd, &ccap, &clen, "-t");
    qerr |= append_win_arg(&cmd, &ccap, &clen, tstr);
    qerr |= append_win_arg(&cmd, &ccap, &clen, "-np");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "1");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "-fa");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "auto");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "-ctk");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "q8_0");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "-ctv");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "q8_0");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "-b");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "512");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "-ub");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "256");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "-lm");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "none");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "-lzm");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "off");
    qerr |= append_win_arg(&cmd, &ccap, &clen, "--no-webui");
    if (qerr || !cmd) {
        free(cmd);
        snprintf(err_out, err_cap, "Ошибка формирования командной строки");
        hub_unlock();
        return -1;
    }

    /* Open inheritable log file for child stdout/stderr */
    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    wchar_t *wlog = utf8_to_wide_alloc(g_hub.log_path);
    HANDLE hLog = INVALID_HANDLE_VALUE;
    if (wlog) {
        hLog = CreateFileW(wlog, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           &sa, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        free(wlog);
    }
    if (hLog != INVALID_HANDLE_VALUE) {
        char banner[256];
        int bl = snprintf(banner, sizeof(banner),
                          "\r\n=== [hub] launching llama-server (device=%s, vision=%s, port=%d, ctx=%d, t=%d) ===\r\n",
                          dev_name, enable_vision ? "on" : "off", bport, g_hub.ctx_size, g_hub.threads);
        DWORD wr = 0;
        if (bl > 0) WriteFile(hLog, banner, (DWORD)bl, &wr, NULL);
    }

    STARTUPINFOW si;
    memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    BOOL inherit = FALSE;
    if (hLog != INVALID_HANDLE_VALUE) {
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = hLog;
        si.hStdError  = hLog;
        si.hStdInput  = INVALID_HANDLE_VALUE;
        inherit = TRUE;
    }

    wchar_t *wdir = (dir && dir[0]) ? utf8_to_wide_alloc(dir) : NULL;
    memset(&g_hub.pi, 0, sizeof(g_hub.pi));
    BOOL ok = CreateProcessW(NULL, cmd, NULL, NULL, inherit,
                             CREATE_NO_WINDOW | CREATE_SUSPENDED,
                             NULL, wdir, &si, &g_hub.pi);
    DWORD gle = ok ? 0 : GetLastError();
    free(cmd);
    free(wdir);
    if (hLog != INVALID_HANDLE_VALUE) CloseHandle(hLog);

    if (!ok) {
        snprintf(err_out, err_cap, "CreateProcessW failed (err=%lu)", (unsigned long)gle);
        hub_unlock();
        return -1;
    }
    if (g_hub.job) {
        if (!AssignProcessToJobObject(g_hub.job, g_hub.pi.hProcess)) {
            printf("[hub] Warning: AssignProcessToJobObject failed (err=%lu)\n",
                   (unsigned long)GetLastError());
            fflush(stdout);
        }
    }
    ResumeThread(g_hub.pi.hThread);
    CloseHandle(g_hub.pi.hThread);
    g_hub.pi.hThread = NULL;
#else
    /* Resolve paths to absolute before chdir() in child */
    char abs_bin[PATH_BUF_CAP], abs_model[PATH_BUF_CAP], abs_mmproj[PATH_BUF_CAP], abs_log[PATH_BUF_CAP];
    if (!realpath(bin, abs_bin)) copy_str(abs_bin, sizeof(abs_bin), bin);
    if (!realpath(mpath, abs_model)) copy_str(abs_model, sizeof(abs_model), mpath);
    if (use_vis) {
        if (!realpath(g_hub.mmproj_path, abs_mmproj)) copy_str(abs_mmproj, sizeof(abs_mmproj), g_hub.mmproj_path);
    } else {
        abs_mmproj[0] = '\0';
    }
    copy_str(abs_log, sizeof(abs_log), g_hub.log_path);

    char pstr[16], cstr[16], tstr[16];
    snprintf(pstr, sizeof(pstr), "%d", bport);
    snprintf(cstr, sizeof(cstr), "%d", g_hub.ctx_size);
    snprintf(tstr, sizeof(tstr), "%d", g_hub.threads);

    pid_t pid = fork();
    if (pid < 0) {
        snprintf(err_out, err_cap, "fork() failed (errno=%d)", errno);
        hub_unlock();
        return -1;
    }
    if (pid == 0) {
        setpgid(0, 0);
        prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() == 1) _exit(1);

        int lfd = open(abs_log, O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (lfd >= 0) {
            char banner[256];
            int bl = snprintf(banner, sizeof(banner),
                              "\n=== [hub] launching llama-server (device=%s, vision=%s, port=%d, ctx=%d, t=%d) ===\n",
                              dev_name, enable_vision ? "on" : "off", bport, g_hub.ctx_size, g_hub.threads);
            if (bl > 0) {
                ssize_t unused = write(lfd, banner, (size_t)bl);
                (void)unused;
            }
            dup2(lfd, STDOUT_FILENO);
            dup2(lfd, STDERR_FILENO);
            close(lfd);
        }
        int nfd = open("/dev/null", O_RDONLY);
        if (nfd >= 0) { dup2(nfd, STDIN_FILENO); close(nfd); }

        /* Close all inherited file descriptors >= 3 */
        DIR *d = opendir("/proc/self/fd");
        if (d) {
            int dfd = dirfd(d);
            struct dirent *de;
            while ((de = readdir(d)) != NULL) {
                int fd = atoi(de->d_name);
                if (fd >= 3 && fd != dfd) close(fd);
            }
            closedir(d);
        } else {
            long maxfd = sysconf(_SC_OPEN_MAX);
            if (maxfd < 64 || maxfd > 4096) maxfd = 1024;
            for (int fd = 3; fd < (int)maxfd; fd++) close(fd);
        }

        if (dir && dir[0]) {
            if (chdir(dir) != 0) _exit(126);
        }

        if (use_vis && use_gpu) {
            execl(abs_bin, abs_bin, "-m", abs_model, "--mmproj", abs_mmproj,
                  "-ngl", "99", "--host", "127.0.0.1", "--port", pstr,
                  "-c", cstr, "-t", tstr,
                  "-np", "1", "-fa", "auto", "-ctk", "q8_0", "-ctv", "q8_0",
                  "-b", "512", "-ub", "256", "--no-webui", (char *)NULL);
        } else if (use_vis) {
            execl(abs_bin, abs_bin, "-m", abs_model, "--mmproj", abs_mmproj,
                  "--host", "127.0.0.1", "--port", pstr,
                  "-c", cstr, "-t", tstr,
                  "-np", "1", "-fa", "auto", "-ctk", "q8_0", "-ctv", "q8_0",
                  "-b", "512", "-ub", "256", "--no-webui", (char *)NULL);
        } else if (use_gpu) {
            execl(abs_bin, abs_bin, "-m", abs_model,
                  "-ngl", "99", "--host", "127.0.0.1", "--port", pstr,
                  "-c", cstr, "-t", tstr,
                  "-np", "1", "-fa", "auto", "-ctk", "q8_0", "-ctv", "q8_0",
                  "-b", "512", "-ub", "256", "--no-webui", (char *)NULL);
        } else {
            execl(abs_bin, abs_bin, "-m", abs_model,
                  "--host", "127.0.0.1", "--port", pstr,
                  "-c", cstr, "-t", tstr,
                  "-np", "1", "-fa", "auto", "-ctk", "q8_0", "-ctv", "q8_0",
                  "-b", "512", "-ub", "256", "--no-webui", (char *)NULL);
        }
        _exit(127);
    }
    g_hub.pid = pid;
    g_child_pid = (sig_atomic_t)pid;
#endif
    g_hub.backend_running = 1;
    g_hub.vision_enabled = use_vis;
    hub_unlock();

    /* Poll child liveness FIRST, then /health (600s cap for USB 2.0 cold loads) */
    for (int i = 0; i < HEALTH_POLL_ITERS; i++) {
        hub_lock();
        if (g_hub.load_gen != gen || g_shutting_down) {
            hub_unlock();
            return 1;
        }
#ifdef _WIN32
        DWORD ec = 0;
        int dead = (!g_hub.pi.hProcess ||
                    (GetExitCodeProcess(g_hub.pi.hProcess, &ec) && ec != STILL_ACTIVE));
        if (dead) {
            snprintf(err_out, err_cap,
                     "Процесс llama-server (%s) завершился (код %lu, см. llama-server.log)",
                     dev_name, (unsigned long)ec);
            stop_backend_locked();
            hub_unlock();
            return -1;
        }
#else
        if (g_hub.pid <= 0) {
            snprintf(err_out, err_cap, "Процесс llama-server (%s) остановлен", dev_name);
            hub_unlock();
            return -1;
        }
        int status = 0;
        pid_t r = waitpid(g_hub.pid, &status, WNOHANG);
        if (r > 0) {
            int code = WIFEXITED(status) ? WEXITSTATUS(status)
                                         : (WIFSIGNALED(status) ? 128 + WTERMSIG(status) : -1);
            g_hub.pid = 0;
            g_child_pid = 0;
            g_hub.backend_running = 0;
            g_hub.ready = 0;
            g_hub.vision_enabled = 0;
            snprintf(err_out, err_cap,
                     "Процесс llama-server (%s) завершился (код %d, см. llama-server.log)",
                     dev_name, code);
            hub_unlock();
            return -1;
        }
#endif
        hub_unlock();

        if (backend_health_ok(bport)) {
            hub_lock();
            if (g_hub.load_gen != gen || g_shutting_down) {
                hub_unlock();
                return 1;
            }
            g_hub.last_load_s = (now_ms() - g_hub.load_start_ms) / 1000.0;
            g_hub.loading = 0;
            g_hub.ready = 1;
            double ls = g_hub.last_load_s;
            hub_unlock();
            printf("[hub] Backend READY (%s, %s) in %.1fs\n",
                   dev_name, enable_vision ? "TEXT+VISION" : "TEXT-ONLY", ls);
            fflush(stdout);
            return 0;
        }
        sleep_ms(HEALTH_POLL_MS);
    }

    hub_lock();
    if (g_hub.load_gen == gen) {
        stop_backend_locked();
        snprintf(err_out, err_cap, "Таймаут загрузки модели (600 с, см. llama-server.log)");
    }
    hub_unlock();
    return -1;
}

typedef struct {
    int enable_vision;
    uint64_t gen;
} LoaderArgs;

static void start_backend_job(int enable_vision, uint64_t gen) {
    hub_lock();
    if (g_hub.load_gen != gen || g_shutting_down) {
        hub_unlock();
        return;
    }
    if (enable_vision && g_hub.mmproj_size == 0) {
        stop_backend_locked();
        copy_str(g_hub.last_error, sizeof(g_hub.last_error), "Файл mmproj не найден");
        g_hub.loading = 0;
        hub_unlock();
        return;
    }
    int mode = g_hub.device_mode;
    int has_gpu = g_hub.gpu_available;
    int has_cpu = (g_hub.server_bin[0] != '\0');
    hub_unlock();

    char err[512];
    err[0] = '\0';

    if ((mode == DEV_MODE_AUTO || mode == DEV_MODE_GPU) && has_gpu) {
        int rc = run_backend_attempt(enable_vision, 1, gen, err, sizeof(err));
        if (rc == 0 || rc == 1) return;
        if (mode == DEV_MODE_GPU || !has_cpu) {
            hub_lock();
            if (g_hub.load_gen == gen) {
                copy_str(g_hub.last_error, sizeof(g_hub.last_error), err);
                g_hub.loading = 0;
            }
            hub_unlock();
            return;
        }
        printf("[hub] GPU (Vulkan) failed (%s) — falling back to CPU...\n", err);
        fflush(stdout);
        hub_lock();
        if (g_hub.load_gen != gen || g_shutting_down) {
            hub_unlock();
            return;
        }
        copy_str(g_hub.warning, sizeof(g_hub.warning),
                 "GPU (Vulkan) недоступен — выполнено переключение на CPU");
        hub_unlock();
    }

    if (!has_cpu) {
        hub_lock();
        if (g_hub.load_gen == gen) {
            copy_str(g_hub.last_error, sizeof(g_hub.last_error), "CPU-движок llama-server не найден");
            g_hub.loading = 0;
        }
        hub_unlock();
        return;
    }

    err[0] = '\0';
    int rc = run_backend_attempt(enable_vision, 0, gen, err, sizeof(err));
    if (rc < 0) {
        hub_lock();
        int can_fallback_e2b = (g_hub.load_gen == gen && !g_shutting_down &&
                                strcmp(g_hub.active_model, "e4b") == 0 && g_hub.lite_available);
        if (can_fallback_e2b) {
            copy_str(g_hub.active_model, sizeof(g_hub.active_model), "e2b");
            g_hub.vision_enabled = 0;
            g_hub.desired_vision = 0;
            copy_str(g_hub.warning, sizeof(g_hub.warning),
                     "E4B не удалось запустить — выполнено автопереключение на облегчённую Gemma 4 E2B Q4_0");
        }
        hub_unlock();
        if (can_fallback_e2b) {
            printf("[hub] E4B failed (%s) — auto-falling back to E2B Q4_0...\n", err);
            fflush(stdout);
            err[0] = '\0';
            rc = run_backend_attempt(0, 0, gen, err, sizeof(err));
            if (rc == 0 || rc == 1) return;
        }
        hub_lock();
        if (g_hub.load_gen == gen) {
            copy_str(g_hub.last_error, sizeof(g_hub.last_error), err);
            g_hub.loading = 0;
        }
        hub_unlock();
    }
}

#ifdef _WIN32
static DWORD WINAPI loader_thread_fn(LPVOID arg) {
    LoaderArgs *la = (LoaderArgs *)arg;
    int vis = la->enable_vision;
    uint64_t gen = la->gen;
    free(la);
    start_backend_job(vis, gen);
    return 0;
}
static int spawn_loader_thread(LoaderArgs *la) {
    HANDLE th = CreateThread(NULL, 0, loader_thread_fn, la, 0, NULL);
    if (!th) return -1;
    CloseHandle(th);
    return 0;
}
#else
static void *loader_thread_fn(void *arg) {
    LoaderArgs *la = (LoaderArgs *)arg;
    int vis = la->enable_vision;
    uint64_t gen = la->gen;
    free(la);
    start_backend_job(vis, gen);
    return NULL;
}
static int spawn_loader_thread(LoaderArgs *la) {
    pthread_t th;
    if (pthread_create(&th, NULL, loader_thread_fn, la) != 0) return -1;
    pthread_detach(th);
    return 0;
}
#endif

/* Strict JSON parser for POST /api/model/select.
 * Accepts {"model":"e4b"|"e2b"}. Returns 0 on success, -1 on invalid. */
static int parse_model_variant(const char *body, char *out, size_t cap) {
    if (!body || cap < 8) return -1;
    const char *p = body;
    while (isspace((unsigned char)*p)) p++;
    if (*p != '{') return -1;
    p++;
    while (*p) {
        while (isspace((unsigned char)*p) || *p == ',') p++;
        if (*p == '}' || *p == '\0') break;
        if (*p != '"') return -1;
        p++;
        const char *ks = p;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else p++;
        }
        if (*p != '"') return -1;
        size_t klen = (size_t)(p - ks);
        p++;
        while (isspace((unsigned char)*p)) p++;
        if (*p != ':') return -1;
        p++;
        while (isspace((unsigned char)*p)) p++;
        if (*p == '"') {
            p++;
            const char *vs = p;
            while (*p && *p != '"') {
                if (*p == '\\' && p[1]) p += 2;
                else p++;
            }
            if (*p != '"') return -1;
            size_t vlen = (size_t)(p - vs);
            p++;
            if (klen == 5 && strncmp(ks, "model", 5) == 0) {
                if (vlen == 3 && (str_ncasecmp(vs, "e4b", 3) == 0 || str_ncasecmp(vs, "e2b", 3) == 0)) {
                    out[0] = (char)tolower((unsigned char)vs[0]);
                    out[1] = (char)tolower((unsigned char)vs[1]);
                    out[2] = (char)tolower((unsigned char)vs[2]);
                    out[3] = '\0';
                    return 0;
                }
                return -1;
            }
        } else {
            while (*p && *p != ',' && *p != '}') p++;
        }
    }
    return -1;
}

/* Strict JSON parser for POST /api/device.
 * Accepts {"device":"gpu"|"cpu"|"auto"}. Returns 0 on success, -1 on invalid. */
static int parse_device_mode(const char *body, int *out_mode) {
    if (!body) return -1;
    const char *p = body;
    while (isspace((unsigned char)*p)) p++;
    if (*p != '{') return -1;
    p++;
    while (*p) {
        while (isspace((unsigned char)*p) || *p == ',') p++;
        if (*p == '}' || *p == '\0') break;
        if (*p != '"') return -1;
        p++;
        const char *ks = p;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else p++;
        }
        if (*p != '"') return -1;
        size_t klen = (size_t)(p - ks);
        p++;
        while (isspace((unsigned char)*p)) p++;
        if (*p != ':') return -1;
        p++;
        while (isspace((unsigned char)*p)) p++;

        int is_target = (klen == 6 && strncmp(ks, "device", 6) == 0);
        if (*p == '"') {
            p++;
            const char *vs = p;
            while (*p && *p != '"') {
                if (*p == '\\' && p[1]) p += 2;
                else p++;
            }
            if (*p != '"') return -1;
            size_t vlen = (size_t)(p - vs);
            p++;
            if (is_target) {
                if (vlen == 3 && str_ncasecmp(vs, "gpu", 3) == 0) { *out_mode = DEV_MODE_GPU; return 0; }
                if (vlen == 3 && str_ncasecmp(vs, "cpu", 3) == 0) { *out_mode = DEV_MODE_CPU; return 0; }
                if (vlen == 4 && str_ncasecmp(vs, "auto", 4) == 0) { *out_mode = DEV_MODE_AUTO; return 0; }
                return -1;
            }
        } else {
            if (is_target) return -1;
            while (*p && *p != ',' && *p != '}') p++;
        }
    }
    return -1;
}

static const char *device_mode_name(int mode) {
    if (mode == DEV_MODE_CPU) return "cpu";
    if (mode == DEV_MODE_GPU) return "gpu";
    return "auto";
}

/* Gracefully finish sending an early error (400/403/413) to avoid Winsock TCP RST. */
static void graceful_close(sock_t cli) {
#ifdef _WIN32
    shutdown(cli, SD_SEND);
#else
    shutdown(cli, SHUT_WR);
#endif
    set_sock_timeouts(cli, 150, 150);
    char sink[1024];
    for (int i = 0; i < 8; i++) {
        int n = (int)recv(cli, sink, sizeof(sink), 0);
        if (n <= 0) break;
    }
    sock_close(cli);
}

/* Atomically cancels any in-flight load, stops the old backend immediately,
 * and starts loading the new configuration so strictly 1 backend runs at a time. */
static int request_load_full(int enable_vision, int mode_override, const char *model_override) {
    LoaderArgs *la = (LoaderArgs *)malloc(sizeof(LoaderArgs));
    if (!la) return -2;

    hub_lock();
    g_hub.load_gen++;
    uint64_t gen = g_hub.load_gen;
    /* Immediately stop/kill any currently running or loading llama-server */
    stop_backend_locked();
    if (mode_override >= 0) {
        g_hub.device_mode = mode_override;
    }
    if (model_override && model_override[0]) {
        copy_str(g_hub.active_model, sizeof(g_hub.active_model), model_override);
    }
    int vis = enable_vision;
    if (strcmp(g_hub.active_model, "e2b") == 0) vis = 0;
    g_hub.loading = 1;
    g_hub.ready = 0;
    g_hub.last_error[0] = '\0';
    g_hub.warning[0] = '\0';
    g_hub.load_start_ms = now_ms();
    g_hub.load_peak_pct = 0.0;
    g_hub.load_peak_bytes = 0;
    g_hub.desired_vision = vis;
    hub_unlock();

    la->enable_vision = vis;
    la->gen = gen;
    if (spawn_loader_thread(la) != 0) {
        hub_lock();
        if (g_hub.load_gen == gen) {
            g_hub.loading = 0;
            copy_str(g_hub.last_error, sizeof(g_hub.last_error), "Не удалось создать поток загрузки");
        }
        hub_unlock();
        free(la);
        return -2;
    }
    return 0;
}

static int request_load_mode(int enable_vision, int mode_override) {
    return request_load_full(enable_vision, mode_override, NULL);
}

static int request_load(int enable_vision) {
    return request_load_full(enable_vision, -1, NULL);
}

/* -------------------------------------------------------------------------
 * Streaming HTTP proxy for /v1/chat/completions (SSE + arbitrary body size)
 * ------------------------------------------------------------------------- */
static void proxy_chat_request(sock_t cli, const char *req_body, size_t body_len) {
    hub_lock();
    int bport = g_hub.backend_port;
    int loading = g_hub.loading;
    int running = g_hub.backend_running;
    hub_unlock();

    if (!running) {
        const char *err = loading
            ? "{\"error\":\"Модель ещё загружается. Подождите.\"}"
            : "{\"error\":\"Модель выгружена. Нажмите «Загрузить».\"}";
        http_send(cli, "503 Service Unavailable", "application/json; charset=utf-8", err, strlen(err));
        return;
    }

    sock_t be = connect_backend(bport, 600000);
    if (be == INVALID_SOCK) {
        const char *err = "{\"error\":\"Модель ещё загружается. Подождите пару секунд.\"}";
        http_send(cli, "503 Service Unavailable", "application/json; charset=utf-8", err, strlen(err));
        return;
    }
    set_sock_timeouts(be, 600000, 60000);
    set_sock_timeouts(cli, 30000, 600000);
    set_tcp_nodelay(be);
    set_tcp_nodelay(cli);

    char hdr[512];
    int hlen = snprintf(
        hdr, sizeof(hdr),
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: 127.0.0.1:%d\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %llu\r\n"
        "Connection: close\r\n\r\n",
        bport, (unsigned long long)body_len);
    size_t hs = clamp_sn(hlen, sizeof(hdr));
    if (hs == 0 || sock_send_all(be, hdr, hs) != 0 ||
        (body_len > 0 && sock_send_all(be, req_body, body_len) != 0)) {
        sock_close(be);
        const char *err = "{\"error\":\"Ошибка отправки запроса движку\"}";
        http_send(cli, "502 Bad Gateway", "application/json; charset=utf-8", err, strlen(err));
        return;
    }

    char *be_hdr = (char *)malloc(BE_HDR_BUF_CAP);
    char *chunk  = (char *)malloc(STREAM_CHUNK_SIZE);
    if (!be_hdr || !chunk) {
        free(be_hdr);
        free(chunk);
        sock_close(be);
        const char *err = "{\"error\":\"Недостаточно памяти в хабе\"}";
        http_send(cli, "500 Internal Server Error", "application/json; charset=utf-8", err, strlen(err));
        return;
    }

    size_t got = 0;
    char *hdr_end = NULL;
    while (got < BE_HDR_BUF_CAP - 1) {
        int n = (int)recv(be, be_hdr + got, (size_t)(BE_HDR_BUF_CAP - 1 - got), 0);
        if (n <= 0) break;
        got += (size_t)n;
        be_hdr[got] = '\0';
        hdr_end = strstr(be_hdr, "\r\n\r\n");
        if (hdr_end) break;
    }

    if (!hdr_end) {
        free(be_hdr);
        free(chunk);
        sock_close(be);
        const char *err = "{\"error\":\"Движок закрыл соединение без ответа (см. llama-server.log)\"}";
        http_send(cli, "502 Bad Gateway", "application/json; charset=utf-8", err, strlen(err));
        return;
    }

    /* Extract exact status line from backend */
    char status_line[128];
    const char *sl_start = strchr(be_hdr, ' ');
    const char *sl_end = strstr(be_hdr, "\r\n");
    if (sl_start && sl_end && sl_end > sl_start + 1) {
        sl_start++;
        size_t slen = (size_t)(sl_end - sl_start);
        if (slen >= sizeof(status_line)) slen = sizeof(status_line) - 1;
        memcpy(status_line, sl_start, slen);
        status_line[slen] = '\0';
    } else {
        copy_str(status_line, sizeof(status_line), "502 Bad Gateway");
    }

    *hdr_end = '\0'; /* terminate header block for safe scanning */
    char ctype[128];
    if (find_header_value(be_hdr, "Content-Type", ctype, sizeof(ctype)) == 0) {
        copy_str(ctype, sizeof(ctype), "application/json; charset=utf-8");
    }
    char te[64];
    int is_chunked = (find_header_value(be_hdr, "Transfer-Encoding", te, sizeof(te)) > 0 &&
                      str_ncasecmp(te, "chunked", 7) == 0);
    char cl_str[64];
    int has_cl = (find_header_value(be_hdr, "Content-Length", cl_str, sizeof(cl_str)) > 0);
    int is_sse = (strstr(ctype, "text/event-stream") != NULL ||
                  strstr(ctype, "TEXT/EVENT-STREAM") != NULL);

    char out_hdr[640];
    int oh = 0;
    if (is_chunked) {
        oh = snprintf(out_hdr, sizeof(out_hdr),
                      "HTTP/1.1 %s\r\n"
                      "Content-Type: %s\r\n"
                      "Transfer-Encoding: chunked\r\n"
                      "Cache-Control: no-cache\r\n"
                      "X-Accel-Buffering: no\r\n"
                      "Connection: close\r\n\r\n",
                      status_line, ctype);
    } else if (has_cl && !is_sse) {
        oh = snprintf(out_hdr, sizeof(out_hdr),
                      "HTTP/1.1 %s\r\n"
                      "Content-Type: %s\r\n"
                      "Content-Length: %s\r\n"
                      "Cache-Control: no-store\r\n"
                      "Connection: close\r\n\r\n",
                      status_line, ctype, cl_str);
    } else {
        oh = snprintf(out_hdr, sizeof(out_hdr),
                      "HTTP/1.1 %s\r\n"
                      "Content-Type: %s\r\n"
                      "Cache-Control: no-cache\r\n"
                      "X-Accel-Buffering: no\r\n"
                      "Connection: close\r\n\r\n",
                      status_line, ctype);
    }

    size_t ohs = clamp_sn(oh, sizeof(out_hdr));
    int send_ok = (ohs > 0 && sock_send_all(cli, out_hdr, ohs) == 0);

    /* Forward already-read tail of body */
    const char *body_start = hdr_end + 4;
    size_t body_got = got - (size_t)(body_start - be_hdr);
    if (send_ok && body_got > 0) {
        if (sock_send_all(cli, body_start, body_got) != 0) send_ok = 0;
    }

    /* Stream remaining response directly (no 4 MiB truncation, abort backend on client cancel) */
    while (send_ok) {
        int n = (int)recv(be, chunk, STREAM_CHUNK_SIZE, 0);
        if (n <= 0) break;
        if (sock_send_all(cli, chunk, (size_t)n) != 0) break;
    }

    free(be_hdr);
    free(chunk);
    sock_close(be);
}

/* -------------------------------------------------------------------------
 * Per-connection HTTP worker
 * ------------------------------------------------------------------------- */
static void handle_client(sock_t cli) {
    set_sock_timeouts(cli, 30000, 30000);

    char *hdr_buf = (char *)malloc(HDR_BUF_CAP);
    if (!hdr_buf) {
        sock_close(cli);
        return;
    }

    size_t total = 0;
    char *hdr_end = NULL;
    while (total < HDR_BUF_CAP - 1) {
        int n = (int)recv(cli, hdr_buf + total, (size_t)(HDR_BUF_CAP - 1 - total), 0);
        if (n <= 0) break;
        total += (size_t)n;
        hdr_buf[total] = '\0';
        hdr_end = strstr(hdr_buf, "\r\n\r\n");
        if (hdr_end) break;
    }

    if (!hdr_end) {
        if (total >= HDR_BUF_CAP - 1) {
            const char *err = "{\"error\":\"Заголовок запроса слишком большой\"}";
            http_send(cli, "431 Request Header Fields Too Large", "application/json; charset=utf-8", err, strlen(err));
        }
        free(hdr_buf);
        sock_close(cli);
        return;
    }

    /* Parse method and exact path (strip query string) */
    char method[16] = {0};
    char path[256]  = {0};
    const char *sp1 = strchr(hdr_buf, ' ');
    const char *line_end = strstr(hdr_buf, "\r\n");
    if (!sp1 || !line_end || sp1 >= line_end) {
        const char *err = "{\"error\":\"Bad Request\"}";
        http_send(cli, "400 Bad Request", "application/json; charset=utf-8", err, strlen(err));
        free(hdr_buf);
        sock_close(cli);
        return;
    }
    size_t mlen = (size_t)(sp1 - hdr_buf);
    if (mlen >= sizeof(method)) mlen = sizeof(method) - 1;
    memcpy(method, hdr_buf, mlen);
    method[mlen] = '\0';

    const char *pstart = sp1 + 1;
    const char *sp2 = strchr(pstart, ' ');
    if (!sp2 || sp2 > line_end) {
        const char *err = "{\"error\":\"Bad Request\"}";
        http_send(cli, "400 Bad Request", "application/json; charset=utf-8", err, strlen(err));
        free(hdr_buf);
        sock_close(cli);
        return;
    }
    const char *qmark = memchr(pstart, '?', (size_t)(sp2 - pstart));
    size_t plen = (size_t)((qmark ? qmark : sp2) - pstart);
    if (plen >= sizeof(path)) plen = sizeof(path) - 1;
    memcpy(path, pstart, plen);
    path[plen] = '\0';

    int is_post = (strcmp(method, "POST") == 0);
    int is_get  = (strcmp(method, "GET") == 0);

    if (!csrf_check_ok(hdr_buf, is_post, g_hub.port)) {
        const char *err = "{\"error\":\"Forbidden (Host/Origin check failed)\"}";
        http_send(cli, "403 Forbidden", "application/json; charset=utf-8", err, strlen(err));
        free(hdr_buf);
        graceful_close(cli);
        return;
    }

    /* Validate Content-Length strictly before allocating body buffer */
    uint64_t cl = 0;
    int cl_rc = parse_content_length_strict(hdr_buf, &cl);
    if (cl_rc != 0) {
        const char *err = "{\"error\":\"Invalid Content-Length or unsupported Transfer-Encoding\"}";
        http_send(cli, "400 Bad Request", "application/json; charset=utf-8", err, strlen(err));
        free(hdr_buf);
        graceful_close(cli);
        return;
    }
    if (cl > REQ_BUF_CAP) {
        const char *err = "{\"error\":\"Размер запроса превышает лимит (24 МБ). Уменьшите изображение.\"}";
        http_send(cli, "413 Payload Too Large", "application/json; charset=utf-8", err, strlen(err));
        free(hdr_buf);
        graceful_close(cli);
        return;
    }

    /* Read request body if Content-Length > 0 */
    size_t hdr_bytes = (size_t)((hdr_end + 4) - hdr_buf);
    size_t body_got = total - hdr_bytes;
    char *body = NULL;
    char *body_alloc = NULL;
    size_t body_len = (size_t)cl;

    if (cl > 0) {
        if (body_got >= body_len) {
            body = hdr_buf + hdr_bytes;
            body[body_len] = '\0';
        } else {
            body_alloc = (char *)malloc(body_len + 1);
            if (!body_alloc) {
                const char *err = "{\"error\":\"Недостаточно памяти для чтения запроса\"}";
                http_send(cli, "500 Internal Server Error", "application/json; charset=utf-8", err, strlen(err));
                free(hdr_buf);
                sock_close(cli);
                return;
            }
            memcpy(body_alloc, hdr_buf + hdr_bytes, body_got);
            size_t cur = body_got;
            while (cur < body_len) {
                size_t want = body_len - cur;
                if (want > 65536) want = 65536;
                int n = (int)recv(cli, body_alloc + cur, want, 0);
                if (n <= 0) break;
                cur += (size_t)n;
            }
            if (cur < body_len) {
                const char *err = "{\"error\":\"Incomplete request body\"}";
                http_send(cli, "400 Bad Request", "application/json; charset=utf-8", err, strlen(err));
                free(body_alloc);
                free(hdr_buf);
                sock_close(cli);
                return;
            }
            body_alloc[body_len] = '\0';
            body = body_alloc;
        }
    } else {
        body = (char *)"";
        body_len = 0;
    }

    /* Exact routing */
    if (is_get && (strcmp(path, "/api/status") == 0 || strcmp(path, "/api/vision") == 0)) {
        double proc_ram_mb = 0.0, cpu_pct = 0.0, sys_used = 0.0, sys_total = 0.0;
        get_sys_ram_mb(&sys_used, &sys_total);

        char err_esc[1024], warn_esc[1024], resp[4096];
        hub_lock();
        get_backend_metrics_locked(&proc_ram_mb, &cpu_pct);
        double elapsed_s = g_hub.loading ? ((now_ms() - g_hub.load_start_ms) / 1000.0) : g_hub.last_load_s;
        if (elapsed_s < 0.0) elapsed_s = 0.0;
        json_escape(g_hub.last_error, err_esc, sizeof(err_esc));
        json_escape(g_hub.warning, warn_esc, sizeof(warn_esc));
        int vis_avail = (g_hub.mmproj_size > 0 && strcmp(g_hub.active_model, "e4b") == 0);
        uint64_t act_mbytes = get_active_model_size_locked();
        int vis_for_load = g_hub.loading ? g_hub.desired_vision : g_hub.vision_enabled;
        uint64_t total_load_bytes = act_mbytes + (vis_for_load ? g_hub.mmproj_size : 0);
        uint64_t ram_bytes = (proc_ram_mb > 0.0) ? (uint64_t)(proc_ram_mb * 1024.0 * 1024.0) : 0;
        uint64_t io_bytes = g_hub.backend_running ? get_backend_read_bytes_locked() : 0;
        uint64_t loaded_bytes = (io_bytes > ram_bytes) ? io_bytes : ram_bytes;
        if (total_load_bytes > 0 && loaded_bytes > total_load_bytes) {
            loaded_bytes = total_load_bytes;
        }
        double load_pct = 0.0;
        int load_estimated = 0;
        double est_total_s = 0.0;
        if (g_hub.ready) {
            load_pct = 100.0;
            loaded_bytes = total_load_bytes;
        } else if (g_hub.loading && total_load_bytes > 0) {
            double real_pct = ((double)loaded_bytes / (double)total_load_bytes) * 100.0;
            if (real_pct > 99.0) real_pct = 99.0;
            if (real_pct < 0.0) real_pct = 0.0;
            /* Estimate USB cold-load time at ~20 MiB/s when Windows mmap hides in-flight reads */
            est_total_s = (double)total_load_bytes / (20.0 * 1024.0 * 1024.0);
            if (est_total_s < 15.0) est_total_s = 15.0;
            load_pct = real_pct;
            if (real_pct < 12.0 && elapsed_s > 4.0) {
                double est_pct = (elapsed_s / est_total_s) * 100.0;
                if (est_pct > 95.0) est_pct = 95.0;
                if (est_pct > real_pct + 1.0) {
                    load_pct = est_pct;
                    load_estimated = 1;
                }
            }
            /* Keep progress monotonic so Windows WorkingSet trimming never makes % go backward */
            if (loaded_bytes > g_hub.load_peak_bytes) {
                g_hub.load_peak_bytes = loaded_bytes;
            } else if (loaded_bytes < g_hub.load_peak_bytes) {
                loaded_bytes = g_hub.load_peak_bytes;
            }
            if (load_pct > g_hub.load_peak_pct) {
                g_hub.load_peak_pct = load_pct;
            } else if (load_pct < g_hub.load_peak_pct) {
                load_pct = g_hub.load_peak_pct;
            }
            if (load_pct > 99.0) load_pct = 99.0;
        }
        int rlen = snprintf(
            resp, sizeof(resp),
            "{\"ready\":%s,\"loading\":%s,\"running\":%s,\"vision\":%s,\"vision_available\":%s,"
            "\"active_model\":\"%s\",\"lite_available\":%s,\"lite_bytes\":%llu,"
            "\"device\":\"%s\",\"device_mode\":\"%s\",\"gpu_available\":%s,\"port\":%d,\"backend_port\":%d,"
            "\"load_elapsed_s\":%.1f,\"load_bytes\":%llu,\"load_total_bytes\":%llu,\"load_percent\":%.1f,"
            "\"load_estimated\":%s,\"load_est_total_s\":%.0f,"
            "\"ram_used_mb\":%.1f,\"sys_ram_used_mb\":%.1f,"
            "\"sys_ram_total_mb\":%.1f,\"cpu_percent\":%.1f,"
            "\"model_bytes\":%llu,\"mmproj_bytes\":%llu,\"ctx\":%d,\"threads\":%d,"
            "\"max_req_bytes\":%u,\"warning\":\"%s\",\"error\":\"%s\"}",
            g_hub.ready ? "true" : "false",
            g_hub.loading ? "true" : "false",
            g_hub.backend_running ? "true" : "false",
            g_hub.vision_enabled ? "true" : "false",
            vis_avail ? "true" : "false",
            g_hub.active_model[0] ? g_hub.active_model : "e4b",
            g_hub.lite_available ? "true" : "false",
            (unsigned long long)g_hub.model_lite_size,
            g_hub.active_device[0] ? g_hub.active_device : "cpu",
            device_mode_name(g_hub.device_mode),
            g_hub.gpu_available ? "true" : "false",
            g_hub.port,
            g_hub.backend_port,
            elapsed_s,
            (unsigned long long)loaded_bytes,
            (unsigned long long)total_load_bytes,
            load_pct,
            load_estimated ? "true" : "false",
            est_total_s,
            proc_ram_mb, sys_used, sys_total, cpu_pct,
            (unsigned long long)act_mbytes,
            (unsigned long long)g_hub.mmproj_size,
            g_hub.ctx_size, g_hub.threads,
            (unsigned int)REQ_BUF_CAP,
            warn_esc, err_esc);
        hub_unlock();
        http_send(cli, "200 OK", "application/json; charset=utf-8", resp, clamp_sn(rlen, sizeof(resp)));
    } else if (is_post && strcmp(path, "/api/vision") == 0) {
        int want = 0;
        if (parse_vision_bool(body, &want) != 0) {
            const char *err = "{\"ok\":false,\"error\":\"Ожидается JSON вида {\\\"enable\\\":true|false}\"}";
            http_send(cli, "400 Bad Request", "application/json; charset=utf-8", err, strlen(err));
        } else {
            int rc = request_load(want);
            if (rc == -1) {
                const char *err = "{\"ok\":false,\"error\":\"Дождитесь окончания текущей загрузки\"}";
                http_send(cli, "409 Conflict", "application/json; charset=utf-8", err, strlen(err));
            } else if (rc < 0) {
                const char *err = "{\"ok\":false,\"error\":\"Не удалось запустить загрузку\"}";
                http_send(cli, "500 Internal Server Error", "application/json; charset=utf-8", err, strlen(err));
            } else {
                char resp[128];
                int rlen = snprintf(resp, sizeof(resp),
                                    "{\"ok\":true,\"loading\":true,\"target_vision\":%s}",
                                    want ? "true" : "false");
                http_send(cli, "202 Accepted", "application/json; charset=utf-8", resp, clamp_sn(rlen, sizeof(resp)));
            }
        }
    } else if (is_post && strcmp(path, "/api/device") == 0) {
        int want_mode = DEV_MODE_AUTO;
        if (parse_device_mode(body, &want_mode) != 0) {
            const char *err = "{\"ok\":false,\"error\":\"Ожидается JSON вида {\\\"device\\\":\\\"gpu\\\"|\\\"cpu\\\"}\"}";
            http_send(cli, "400 Bad Request", "application/json; charset=utf-8", err, strlen(err));
        } else {
            hub_lock();
            int has_gpu = g_hub.gpu_available;
            int vis = g_hub.backend_running ? g_hub.vision_enabled : g_hub.desired_vision;
            hub_unlock();
            if (want_mode == DEV_MODE_GPU && !has_gpu) {
                const char *err = "{\"ok\":false,\"error\":\"GPU (Vulkan) недоступен на этом ПК\"}";
                http_send(cli, "400 Bad Request", "application/json; charset=utf-8", err, strlen(err));
            } else {
                int rc = request_load_mode(vis, want_mode);
                if (rc == -1) {
                    const char *err = "{\"ok\":false,\"error\":\"Дождитесь окончания текущей загрузки\"}";
                    http_send(cli, "409 Conflict", "application/json; charset=utf-8", err, strlen(err));
                } else if (rc < 0) {
                    const char *err = "{\"ok\":false,\"error\":\"Не удалось запустить загрузку\"}";
                    http_send(cli, "500 Internal Server Error", "application/json; charset=utf-8", err, strlen(err));
                } else {
                    char resp[160];
                    int rlen = snprintf(resp, sizeof(resp),
                                        "{\"ok\":true,\"loading\":true,\"target_device\":\"%s\",\"target_vision\":%s}",
                                        device_mode_name(want_mode),
                                        vis ? "true" : "false");
                    http_send(cli, "202 Accepted", "application/json; charset=utf-8", resp, clamp_sn(rlen, sizeof(resp)));
                }
            }
        }
    } else if (is_post && strcmp(path, "/api/model/select") == 0) {
        char target[8] = {0};
        if (parse_model_variant(body, target, sizeof(target)) != 0) {
            const char *err = "{\"ok\":false,\"error\":\"Ожидается JSON вида {\\\"model\\\":\\\"e4b\\\"|\\\"e2b\\\"}\"}";
            http_send(cli, "400 Bad Request", "application/json; charset=utf-8", err, strlen(err));
        } else {
            hub_lock();
            int has_lite = g_hub.lite_available;
            int vis = (strcmp(target, "e4b") == 0) ? g_hub.desired_vision : 0;
            hub_unlock();
            if (strcmp(target, "e2b") == 0 && !has_lite) {
                const char *err = "{\"ok\":false,\"error\":\"Облегчённая модель E2B не найдена\"}";
                http_send(cli, "400 Bad Request", "application/json; charset=utf-8", err, strlen(err));
            } else {
                int rc = request_load_full(vis, -1, target);
                if (rc < 0) {
                    const char *err = "{\"ok\":false,\"error\":\"Не удалось запустить загрузку\"}";
                    http_send(cli, "500 Internal Server Error", "application/json; charset=utf-8", err, strlen(err));
                } else {
                    char resp[160];
                    int rlen = snprintf(resp, sizeof(resp),
                                        "{\"ok\":true,\"loading\":true,\"target_model\":\"%s\",\"target_vision\":%s}",
                                        target, vis ? "true" : "false");
                    http_send(cli, "202 Accepted", "application/json; charset=utf-8", resp, clamp_sn(rlen, sizeof(resp)));
                }
            }
        }
    } else if (is_post && strcmp(path, "/api/model/unload") == 0) {
        hub_lock();
        g_hub.load_gen++;
        stop_backend_locked();
        g_hub.loading = 0;
        g_hub.last_error[0] = '\0';
        hub_unlock();
        const char *ok = "{\"ok\":true,\"running\":false}";
        http_send(cli, "200 OK", "application/json; charset=utf-8", ok, strlen(ok));
    } else if (is_post && strcmp(path, "/api/model/load") == 0) {
        hub_lock();
        int vis = g_hub.desired_vision;
        hub_unlock();
        int rc = request_load(vis);
        if (rc == -1) {
            const char *err = "{\"ok\":false,\"error\":\"Модель уже загружается\"}";
            http_send(cli, "409 Conflict", "application/json; charset=utf-8", err, strlen(err));
        } else if (rc < 0) {
            const char *err = "{\"ok\":false,\"error\":\"Не удалось запустить загрузку\"}";
            http_send(cli, "500 Internal Server Error", "application/json; charset=utf-8", err, strlen(err));
        } else {
            const char *ok = "{\"ok\":true,\"loading\":true}";
            http_send(cli, "202 Accepted", "application/json; charset=utf-8", ok, strlen(ok));
        }
    } else if (is_post && strcmp(path, "/api/quit") == 0) {
        const char *ok = "{\"ok\":true,\"stopping\":true}";
        http_send(cli, "200 OK", "application/json; charset=utf-8", ok, strlen(ok));
        printf("[hub] Shutdown requested via /api/quit.\n");
        fflush(stdout);
#ifdef _WIN32
        shutdown(cli, SD_SEND);
        InterlockedExchange(&g_shutting_down, 1);
#else
        shutdown(cli, SHUT_WR);
        g_shutting_down = 1;
#endif
        hub_lock();
        g_hub.load_gen++;
        g_hub.loading = 0;
#ifdef _WIN32
        HANDLE job = g_hub.job;
        g_hub.job = NULL;
        if (job) TerminateJobObject(job, 0);
#endif
        stop_backend_locked();
        sock_t srv = g_hub.srv_sock;
        g_hub.srv_sock = INVALID_SOCK;
        hub_unlock();
        if (srv != INVALID_SOCK) sock_close(srv);
#ifdef _WIN32
        if (job) CloseHandle(job);
        Sleep(120);
        ExitProcess(0);
#else
        sleep_ms(120);
        _exit(0);
#endif
    } else if (is_post && strcmp(path, "/v1/chat/completions") == 0) {
        if (body_len == 0) {
            const char *err = "{\"error\":\"Empty request\"}";
            http_send(cli, "400 Bad Request", "application/json; charset=utf-8", err, strlen(err));
        } else {
            proxy_chat_request(cli, body, body_len);
        }
    } else if (is_get && (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0)) {
        if (g_hub.html) {
            http_send(cli, "200 OK", "text/html; charset=utf-8", g_hub.html, g_hub.html_len);
        } else {
            const char *fb = "<html><body><h3>web/index.html not found</h3></body></html>";
            http_send(cli, "200 OK", "text/html; charset=utf-8", fb, strlen(fb));
        }
    } else if (is_get && strcmp(path, "/favicon.ico") == 0) {
        http_send_empty(cli, "204 No Content");
    } else {
        const char *nf = "Not Found";
        http_send(cli, "404 Not Found", "text/plain; charset=utf-8", nf, strlen(nf));
    }

    free(body_alloc);
    free(hdr_buf);
    sock_close(cli);
}

#ifdef _WIN32
static DWORD WINAPI conn_thread_fn(LPVOID arg) {
    sock_t cli = (sock_t)(uintptr_t)arg;
    handle_client(cli);
    conn_dec();
    return 0;
}
static int spawn_conn_thread(sock_t cli) {
    HANDLE th = CreateThread(NULL, 0, conn_thread_fn, (LPVOID)(uintptr_t)cli, 0, NULL);
    if (!th) return -1;
    CloseHandle(th);
    return 0;
}
#else
static void *conn_thread_fn(void *arg) {
    sock_t cli = (sock_t)(intptr_t)arg;
    handle_client(cli);
    conn_dec();
    return NULL;
}
static int spawn_conn_thread(sock_t cli) {
    pthread_t th;
    if (pthread_create(&th, NULL, conn_thread_fn, (void *)(intptr_t)cli) != 0) return -1;
    pthread_detach(th);
    return 0;
}
#endif

static int detect_cpu_count(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int)si.dwNumberOfProcessors;
#else
    long n_l = sysconf(_SC_NPROCESSORS_ONLN);
    int n = (n_l > 0) ? (int)n_l : 2;
#endif
    return n > 0 ? n : 1;
}

#ifdef _WIN32
static BOOL WINAPI ctrl_handler(DWORD type) {
    (void)type;
    InterlockedExchange(&g_shutting_down, 1);
    /* Deadlock-free: terminate Job Object directly without acquiring g_hub.lock */
    if (g_hub.job) {
        TerminateJobObject(g_hub.job, 0);
    }
    return FALSE;
}
#else
static void sig_handler(int sig) {
    (void)sig;
    g_shutting_down = 1;
    pid_t p = (pid_t)g_child_pid;
    if (p > 0) {
        kill(p, SIGTERM);
    }
    _exit(0);
}
#endif

static void make_abs_path(char *path, size_t cap) {
    if (!path || !path[0]) return;
#ifdef _WIN32
    wchar_t *wp = utf8_to_wide_alloc(path);
    if (!wp) return;
    wchar_t wabs[PATH_BUF_CAP];
    DWORD n = GetFullPathNameW(wp, PATH_BUF_CAP, wabs, NULL);
    free(wp);
    if (n > 0 && n < PATH_BUF_CAP) {
        char *u = wide_to_utf8_alloc(wabs);
        if (u) {
            copy_str(path, cap, u);
            free(u);
        }
    }
#else
    char rbuf[PATH_BUF_CAP];
    if (realpath(path, rbuf)) copy_str(path, cap, rbuf);
#endif
}

static int hub_main(int argc, char **argv) {
    memset(&g_hub, 0, sizeof(g_hub));
    g_hub.srv_sock = INVALID_SOCK;
#ifdef _WIN32
    InitializeCriticalSection(&g_hub.lock);
    /* Create Kill-On-Close Job Object so hub crash/kill never leaves zombie llama-server */
    g_hub.job = CreateJobObjectW(NULL, NULL);
    if (g_hub.job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli;
        memset(&jeli, 0, sizeof(jeli));
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(g_hub.job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }
#else
    pthread_mutex_init(&g_hub.lock, NULL);
    signal(SIGPIPE, SIG_IGN);
#endif

    char exe_dir[PATH_BUF_CAP];
    init_exe_dir(exe_dir, sizeof(exe_dir));
    snprintf(g_hub.log_path, sizeof(g_hub.log_path), "%s/llama-server.log", exe_dir);

    g_hub.port = 8080;
    g_hub.device_mode = DEV_MODE_AUTO;
    copy_str(g_hub.active_device, sizeof(g_hub.active_device), "cpu");
    copy_str(g_hub.active_model, sizeof(g_hub.active_model), "e4b");
    g_hub.n_cpus = detect_cpu_count();

    double sys_used = 0.0, sys_total = 0.0;
    get_sys_ram_mb(&sys_used, &sys_total);
    if (sys_total > 0.0 && sys_total <= 5500.0) g_hub.ctx_size = 1024;
    else if (sys_total > 0.0 && sys_total <= 9000.0) g_hub.ctx_size = 2048;
    else g_hub.ctx_size = 4096;
    int def_t;
    if (g_hub.n_cpus <= 4) def_t = g_hub.n_cpus;
    else def_t = g_hub.n_cpus / 2;
    if (def_t < 1) def_t = 1;
    if (def_t > 12) def_t = 12;
    g_hub.threads = def_t;

    int start_vision = 0;
    int port_explicit = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--server") == 0 && i + 1 < argc) copy_str(g_hub.server_bin, sizeof(g_hub.server_bin), argv[++i]);
        else if (strcmp(argv[i], "--server-dir") == 0 && i + 1 < argc) copy_str(g_hub.server_dir, sizeof(g_hub.server_dir), argv[++i]);
        else if (strcmp(argv[i], "--gpu-server") == 0 && i + 1 < argc) copy_str(g_hub.gpu_server_bin, sizeof(g_hub.gpu_server_bin), argv[++i]);
        else if (strcmp(argv[i], "--gpu-server-dir") == 0 && i + 1 < argc) copy_str(g_hub.gpu_server_dir, sizeof(g_hub.gpu_server_dir), argv[++i]);
        else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            const char *d = argv[++i];
            if (str_casecmp(d, "cpu") == 0) g_hub.device_mode = DEV_MODE_CPU;
            else if (str_casecmp(d, "gpu") == 0) g_hub.device_mode = DEV_MODE_GPU;
            else g_hub.device_mode = DEV_MODE_AUTO;
        }
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) copy_str(g_hub.model_path, sizeof(g_hub.model_path), argv[++i]);
        else if (strcmp(argv[i], "--model-lite") == 0 && i + 1 < argc) copy_str(g_hub.model_lite_path, sizeof(g_hub.model_lite_path), argv[++i]);
        else if (strcmp(argv[i], "--model-variant") == 0 && i + 1 < argc) {
            const char *mv = argv[++i];
            if (str_casecmp(mv, "e2b") == 0) copy_str(g_hub.active_model, sizeof(g_hub.active_model), "e2b");
            else copy_str(g_hub.active_model, sizeof(g_hub.active_model), "e4b");
        }
        else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) copy_str(g_hub.mmproj_path, sizeof(g_hub.mmproj_path), argv[++i]);
        else if (strcmp(argv[i], "--web") == 0 && i + 1 < argc) copy_str(g_hub.web_path, sizeof(g_hub.web_path), argv[++i]);
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            int p = atoi(argv[++i]);
            if (p >= 1 && p <= 65534) { g_hub.port = p; port_explicit = 1; }
            else { fprintf(stderr, "[hub] Invalid --port (must be 1..65534)\n"); return 1; }
        }
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            int c = atoi(argv[++i]);
            if (c < 256) c = 256;
            if (c > 32768) c = 32768;
            g_hub.ctx_size = c;
            g_hub.ctx_explicit = 1;
        }
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            int t = atoi(argv[++i]);
            if (t < 1) t = 1;
            if (t > 128) t = 128;
            g_hub.threads = t;
            g_hub.threads_explicit = 1;
        }
        else if (strcmp(argv[i], "--vision") == 0) start_vision = 1;
    }

    if ((!g_hub.server_bin[0] && !g_hub.gpu_server_bin[0]) || !g_hub.model_path[0]) {
        fprintf(stderr, "Usage: %s --server <cpu-llama-server> [--gpu-server <vulkan-llama-server>] [--device auto|cpu|gpu] --model <model.gguf> [--mmproj <mmproj.gguf>] [--web <index.html>] [--port 8080]\n", argv[0]);
        return 1;
    }

    /* Resolve all paths to absolute so relative args from .bat/.sh work even after cwd=runtime/win* */
    make_abs_path(g_hub.server_bin, sizeof(g_hub.server_bin));
    make_abs_path(g_hub.server_dir, sizeof(g_hub.server_dir));
    make_abs_path(g_hub.gpu_server_bin, sizeof(g_hub.gpu_server_bin));
    make_abs_path(g_hub.gpu_server_dir, sizeof(g_hub.gpu_server_dir));
    make_abs_path(g_hub.model_path, sizeof(g_hub.model_path));
    make_abs_path(g_hub.model_lite_path, sizeof(g_hub.model_lite_path));
    make_abs_path(g_hub.mmproj_path, sizeof(g_hub.mmproj_path));
    make_abs_path(g_hub.web_path, sizeof(g_hub.web_path));

    g_hub.model_size = get_file_size(g_hub.model_path);
    g_hub.model_lite_size = get_file_size(g_hub.model_lite_path);
    g_hub.lite_available = (g_hub.model_lite_size > 0) ? 1 : 0;
    g_hub.mmproj_size = get_file_size(g_hub.mmproj_path);
    g_hub.gpu_available = (g_hub.gpu_server_bin[0] && get_file_size(g_hub.gpu_server_bin) > 0) ? 1 : 0;

    if (strcmp(g_hub.active_model, "e2b") == 0 && !g_hub.lite_available) {
        copy_str(g_hub.active_model, sizeof(g_hub.active_model), "e4b");
    }
    if (g_hub.model_size == 0 && g_hub.lite_available) {
        copy_str(g_hub.active_model, sizeof(g_hub.active_model), "e2b");
    } else if (g_hub.model_size == 0) {
        fprintf(stderr, "[hub] Model not found: %s\n", g_hub.model_path);
        return 2;
    }

    if ((g_hub.device_mode == DEV_MODE_AUTO || g_hub.device_mode == DEV_MODE_GPU) && g_hub.gpu_available) {
        copy_str(g_hub.active_device, sizeof(g_hub.active_device), "gpu");
    } else {
        copy_str(g_hub.active_device, sizeof(g_hub.active_device), "cpu");
    }

#ifdef _WIN32
    SetConsoleCtrlHandler(ctrl_handler, TRUE);
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[hub] WSAStartup failed\n");
        return 3;
    }
#else
    signal(SIGINT, sig_handler);
    signal(SIGTERM, sig_handler);
#endif

    g_hub.html = g_hub.web_path[0] ? read_file_all(g_hub.web_path, &g_hub.html_len) : NULL;
    if (!g_hub.html) g_hub.html = read_file_all("web/index.html", &g_hub.html_len);
    if (!g_hub.html) {
        char alt[PATH_BUF_CAP + 32];
        snprintf(alt, sizeof(alt), "%s/../web/index.html", exe_dir);
        g_hub.html = read_file_all(alt, &g_hub.html_len);
    }

    /* Bind hub socket (auto-pick free port pair if default 8080 is busy) */
    sock_t srv = INVALID_SOCK;
    int bound = 0;
    int tries = port_explicit ? 1 : 10;
    int base_port = g_hub.port;
    for (int i = 0; i < tries; i++) {
        int cand = base_port + i * 2;
        if (cand > 65534) break;
        sock_t s = socket(AF_INET, SOCK_STREAM, 0);
        if (s == INVALID_SOCK) continue;
        set_socket_cloexec(s);
#ifdef _WIN32
        int excl = 1;
        setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&excl, sizeof(excl));
#else
        int opt = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons((uint16_t)cand);
        if (bind(s, (struct sockaddr *)&addr, sizeof(addr)) == 0 && listen(s, 32) == 0) {
            srv = s;
            g_hub.port = cand;
            g_hub.backend_port = cand + 1;
            bound = 1;
            break;
        }
        sock_close(s);
    }
    if (!bound) {
        fprintf(stderr, "[hub] Cannot bind to http://127.0.0.1:%d\n", base_port);
        free(g_hub.html);
#ifdef _WIN32
        WSACleanup();
#endif
        return 6;
    }
    g_hub.srv_sock = srv;

    printf("============================================================\n");
    printf(" Gemma 4 E4B Q4 — Local Portable Hub (Windows & Linux)\n");
    printf(" Web UI : http://127.0.0.1:%d  (instant start!)\n", g_hub.port);
    printf(" Model  : %s (%.2f GiB)\n", g_hub.model_path, (double)g_hub.model_size / (1024.0 * 1024.0 * 1024.0));
    printf(" Vision : %s (%.1f MiB, %s)\n",
           g_hub.mmproj_size ? g_hub.mmproj_path : "not found",
           (double)g_hub.mmproj_size / (1024.0 * 1024.0),
           start_vision ? "ON" : "OFF by default");
    printf(" Device : %s (gpu_available=%s)\n",
           g_hub.device_mode == DEV_MODE_CPU ? "cpu" :
           (g_hub.device_mode == DEV_MODE_GPU ? "gpu" : "auto"),
           g_hub.gpu_available ? "yes" : "no");
    printf(" CPU    : %d threads / %d logical, ctx=%d, RAM=%.1f/%.1f GiB\n",
           g_hub.threads, g_hub.n_cpus, g_hub.ctx_size,
           sys_used / 1024.0, sys_total / 1024.0);
    printf(" Log    : %s\n", g_hub.log_path);
    printf("============================================================\n");
    fflush(stdout);

    /* Start loading model in background so HTTP responds IMMEDIATELY */
    request_load(start_vision);

    while (!g_shutting_down) {
        sock_t cli = accept(srv, NULL, NULL);
        if (cli == INVALID_SOCK) {
            if (g_shutting_down) break;
            sleep_ms(5);
            continue;
        }
        set_socket_cloexec(cli);
        if (conn_count() >= MAX_ACTIVE_CONNS) {
            const char *busy = "{\"error\":\"Too many concurrent connections\"}";
            http_send(cli, "503 Service Unavailable", "application/json; charset=utf-8", busy, strlen(busy));
            sock_close(cli);
            continue;
        }
        conn_inc();
        if (spawn_conn_thread(cli) != 0) {
            conn_dec();
            sock_close(cli);
        }
    }

    hub_lock();
    g_hub.load_gen++;
    stop_backend_locked();
    if (g_hub.srv_sock != INVALID_SOCK) {
        sock_close(g_hub.srv_sock);
        g_hub.srv_sock = INVALID_SOCK;
    }
    hub_unlock();

    /* Briefly wait for in-flight HTTP threads to finish */
    for (int i = 0; i < 40 && conn_count() > 0; i++) sleep_ms(50);

    free(g_hub.html);
#ifdef _WIN32
    if (g_hub.job) { CloseHandle(g_hub.job); g_hub.job = NULL; }
    DeleteCriticalSection(&g_hub.lock);
    WSACleanup();
#else
    pthread_mutex_destroy(&g_hub.lock);
#endif
    return 0;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    int uargc = 0;
    char **uargv = get_utf8_argv(&uargc);
    int rc;
    if (uargv && uargc > 0) {
        rc = hub_main(uargc, uargv);
        free_utf8_argv(uargc, uargv);
    } else {
        rc = hub_main(argc, argv);
    }
    return rc;
#else
    return hub_main(argc, argv);
#endif
}
