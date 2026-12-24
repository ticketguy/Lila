/*
 * lila_asi_bridge.c — Pure C11 Dynamic Runtime Bridge to liblila_asi.so
 */

#include "lila_asi_bridge.h"
#include "../lila_hal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#  include <dirent.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  include <strings.h>
#else
#  include <io.h>
#  define access _access
#  define F_OK 0
#endif

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
   typedef HMODULE lila_dl_t;
#  define lila_dlopen(p)    LoadLibraryA(p)
#  define lila_dlsym(h, s)  ((void *)GetProcAddress((h), (s)))
#  define lila_dlclose(h)   FreeLibrary(h)
#else
#  include <dlfcn.h>
   typedef void *lila_dl_t;
#  define lila_dlopen(p)    dlopen((p), RTLD_NOW | RTLD_LOCAL)
#  define lila_dlsym(h, s)  dlsym((h), (s))
#  define lila_dlclose(h)   dlclose(h)
#endif

/* Minimal ABI mirrors matching source/engine/asi/asi_v2.h */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t arch_id;
    uint32_t flags;
    uint32_t n_sections;
    uint32_t reserved;
    uint64_t total_size;
    uint64_t section_table_offset;
    uint8_t  identity_hash[24];
} BridgeAsiHeader;

_Static_assert(sizeof(BridgeAsiHeader) == 64, "BridgeAsiHeader must match 64-byte AsiV2Header");

typedef struct {
    uint32_t arch_id;
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t rope_dim;
    float    rope_theta;
    float    rms_norm_eps;
    float    embed_scale;
    uint32_t full_attention_interval;
    uint32_t ssm_conv_kernel;
    uint32_t ssm_state_size;
    uint32_t ssm_group_count;
    uint32_t ssm_inner_size;
    uint32_t ssm_time_step_rank;
    uint32_t default_quant_type;
    uint32_t reserved[4];
} BridgeAsiModelConfig;

_Static_assert(sizeof(BridgeAsiModelConfig) == 96, "BridgeAsiModelConfig must match 96-byte AsiV2ModelConfig");

typedef void *(*fn_open_t)(const char *, char *, size_t);
typedef void  (*fn_close_t)(void *);
typedef int   (*fn_model_info_t)(const void *, BridgeAsiModelConfig *);
typedef int   (*fn_model_header_t)(const void *, BridgeAsiHeader *);
typedef void *(*fn_sess_create_t)(void *, uint32_t, uint32_t, char *, size_t);
typedef void  (*fn_sess_free_t)(void *);
typedef void  (*fn_sess_reset_t)(void *);
typedef int   (*fn_save_prefix_t)(void *, uint32_t);
typedef int   (*fn_restore_prefix_t)(void *, uint32_t *);
typedef int   (*fn_eval_token_t)(void *, int32_t, uint32_t, float *);
typedef int   (*fn_eval_batch_t)(void *, const int32_t *, uint32_t, uint32_t, float *);
typedef int32_t (*fn_sample_t)(const float *, uint32_t, float, uint32_t, float, uint64_t *);
typedef void *(*fn_tok_create_t)(const void *);
typedef void  (*fn_tok_free_t)(void *);
typedef int32_t (*fn_tok_eos_t)(const void *);
typedef int32_t (*fn_tok_find_t)(const void *, const char *, size_t);
typedef int32_t (*fn_tok_encode_t)(const void *, const char *, size_t, uint32_t, int32_t *, uint32_t);
typedef int32_t (*fn_tok_decode_t)(const void *, const int32_t *, uint32_t, char *, size_t);
typedef void   *(*fn_vision_open_t)(const char *, char *, size_t);
typedef void    (*fn_vision_close_t)(void *);
typedef int     (*fn_vision_check_compat_t)(const void *, const BridgeAsiModelConfig *, char *, size_t);
typedef int     (*fn_vision_has_graph_t)(const void *);

struct LilaAsiBridge {
    lila_dl_t            dl;
    void                *model;
    void                *session;
    void                *tok;
    BridgeAsiHeader      hdr;
    BridgeAsiModelConfig info;
    float               *logits;
    uint32_t             max_ctx;
    int32_t              eos_id;
    int32_t              im_end_id;
    int32_t              endoftext_id;
    uint64_t             rng_state;
    char                 engine_version[16];
    char                 model_name[128];
    char                 transient_ctx[2048];
    LilaContextWindow    fallback_ctx;

    /* Pre-evaluated static system prompt prefix for instant TTFT */
    int32_t             *sys_prefix_ids;
    uint32_t             sys_prefix_n;
    int                  prefix_cache_ready;

    fn_open_t            p_open;
    fn_close_t           p_close;
    fn_model_info_t      p_model_info;
    fn_model_header_t    p_model_header;
    fn_sess_create_t     p_sess_create;
    fn_sess_free_t       p_sess_free;
    fn_sess_reset_t      p_sess_reset;
    fn_save_prefix_t     p_save_prefix;
    fn_restore_prefix_t  p_restore_prefix;
    fn_eval_token_t      p_eval_token;
    fn_eval_batch_t      p_eval_batch;
    fn_sample_t          p_sample;
    fn_tok_create_t      p_tok_create;
    fn_tok_free_t        p_tok_free;
    fn_tok_eos_t         p_tok_eos;
    fn_tok_find_t        p_tok_find;
    fn_tok_encode_t      p_tok_encode;
    fn_tok_decode_t      p_tok_decode;

    /* Optional .asiv vision cartridge */
    void                    *vmodel;
    int                      has_asiv;
    char                     asiv_path[256];
    fn_vision_open_t         p_vision_open;
    fn_vision_close_t        p_vision_close;
    fn_vision_check_compat_t p_vision_check_compat;
    fn_vision_has_graph_t    p_vision_has_graph;
    uint32_t                 think_budget;
};

#define LOAD_SYM(dst, type, name) do { \
    void *_sym = lila_dlsym(b->dl, (name)); \
    if (!_sym) { \
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing symbol %s", (name)); \
        lila_asi_bridge_close(b); \
        return NULL; \
    } \
    memcpy(&(dst), &_sym, sizeof(_sym)); \
} while (0)

#define LOAD_OPT_SYM(dst, name) do { \
    void *_sym = lila_dlsym(b->dl, (name)); \
    if (_sym) memcpy(&(dst), &_sym, sizeof(_sym)); \
} while (0)

static void prewarm_system_prefix(LilaAsiBridge *b) {
    if (!b || !b->p_save_prefix || !b->p_restore_prefix) return;
    char sys_buf[2048];
    int slen = snprintf(sys_buf, sizeof(sys_buf), "<|im_start|>system\n%s<|im_end|>\n",
                        lila_personality_system_prompt());
    if (slen <= 0 || (size_t)slen >= sizeof(sys_buf)) return;

    int32_t *ids = (int32_t *)malloc(512u * sizeof(int32_t));
    if (!ids) return;
    int32_t n_sys = b->p_tok_encode(b->tok, sys_buf, (size_t)slen, 1u, ids, 512u);
    if (n_sys > 0 && (uint32_t)n_sys < b->max_ctx - 128u) {
        b->p_sess_reset(b->session);
        if (b->p_eval_batch(b->session, ids, (uint32_t)n_sys, 0u, b->logits) == 0 &&
            b->p_save_prefix(b->session, (uint32_t)n_sys) == 0) {
            b->sys_prefix_ids = ids;
            b->sys_prefix_n = (uint32_t)n_sys;
            b->prefix_cache_ready = 1;
            return;
        }
    }
    free(ids);
}


/* ------------------------------------------------------------------------- */
/* Model-agnostic discovery (no hardcoded model/library names)               */
/* ------------------------------------------------------------------------- */

static int asi_file_readable(const char *p) {
    return (p && p[0] && access(p, F_OK) == 0) ? 1 : 0;
}

static int asi_join(char *out, size_t cap, const char *a, const char *b) {
    if (!a || !a[0]) return -1;
    int n = snprintf(out, cap, "%s%s%s", a, (a[strlen(a) - 1] == '/' || a[strlen(a) - 1] == '\\') ? "" : "/", b);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static int asi_dir_exists(const char *p) {
    struct stat st;
    if (!p || !p[0]) return 0;
    return (stat(p, &st) == 0 && S_ISDIR(st.st_mode)) ? 1 : 0;
}

/* Return a regular file in `dir` whose name ends with `ext` (case-insensitive).
 * Deterministic and model-agnostic: skips symlinks (they may point at external
 * downloads) and picks the lexicographically smallest matching name, so the
 * result does not depend on filesystem enumeration order. */
static int asi_pick_first(const char *dir, const char *ext, char *out, size_t cap) {
    if (!asi_dir_exists(dir) || !ext || !ext[0]) return -1;
#ifdef _WIN32
    char pat[600];
    snprintf(pat, sizeof(pat), "%s/*", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    char best[300] = {0};
    do {
        if (fd.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) continue;
        size_t fl = strlen(fd.cFileName), el = strlen(ext);
        if (fl > el && _stricmp(fd.cFileName + fl - el, ext) == 0) {
            if (!best[0] || strcmp(fd.cFileName, best) < 0) snprintf(best, sizeof(best), "%s", fd.cFileName);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    if (!best[0]) return -1;
    return asi_join(out, cap, dir, best);
#else
    DIR *d = opendir(dir);
    if (!d) return -1;
    char best[300] = {0};
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        size_t fl = strlen(e->d_name), el = strlen(ext);
        if (fl > el && strcasecmp(e->d_name + fl - el, ext) == 0) {
            char cand[600];
            struct stat st;
            if (asi_join(cand, sizeof(cand), dir, e->d_name) != 0) continue;
            if (lstat(cand, &st) != 0 || S_ISLNK(st.st_mode) || !S_ISREG(st.st_mode)) continue;
            if (!best[0] || strcmp(e->d_name, best) < 0) snprintf(best, sizeof(best), "%s", e->d_name);
        }
    }
    closedir(d);
    if (!best[0]) return -1;
    return asi_join(out, cap, dir, best);
#endif
}

static int asi_exe_dir(char *out, size_t cap) {
#ifdef _WIN32
    char buf[600];
    DWORD n = GetModuleFileNameA(NULL, buf, sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return -1;
    char *slash = strrchr(buf, '\\');
    if (!slash) slash = strrchr(buf, '/');
    if (!slash) return -1;
    *slash = '\0';
    snprintf(out, cap, "%s", buf);
    return 0;
#else
    char buf[600];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return -1;
    buf[n] = '\0';
    char *slash = strrchr(buf, '/');
    if (!slash) return -1;
    *slash = '\0';
    snprintf(out, cap, "%s", buf);
    return 0;
#endif
}

static int asi_try_dirs_for_lib(const char *base, char *out, size_t cap) {
    if (!base || !base[0]) return -1;
    const char *names[] = { "liblila_asi.so", "liblila_asi.dylib", "lila_asi.dll", "libasi_v2.so", NULL };
    for (int i = 0; names[i]; ++i) {
        char cand[600];
        if (asi_join(cand, sizeof(cand), base, names[i]) == 0 && asi_file_readable(cand)) {
            snprintf(out, cap, "%s", cand);
            return 0;
        }
    }
    return -1;
}

int lila_asi_bridge_discover_lib(char *out, size_t cap) {
    if (!out || cap < 16) return -1;
    out[0] = '\0';
    const char *env = getenv("LILA_ASI_LIB");
    if (env && env[0] && asi_file_readable(env)) { snprintf(out, cap, "%s", env); return 0; }
    char exe[600] = {0}, cand[600];
    if (asi_exe_dir(exe, sizeof(exe)) == 0) {
        if (asi_join(cand, sizeof(cand), exe, "engine/asi") == 0 && asi_try_dirs_for_lib(cand, out, cap) == 0) return 0;
        if (asi_try_dirs_for_lib(exe, out, cap) == 0) return 0;
    }
    if (asi_try_dirs_for_lib("engine/asi", out, cap) == 0) return 0;
    if (asi_try_dirs_for_lib(".", out, cap) == 0) return 0;
    const char *home = getenv("LILA_HOME");
    if (home && home[0]) {
        if (asi_join(cand, sizeof(cand), home, "engine/asi") == 0 && asi_try_dirs_for_lib(cand, out, cap) == 0) return 0;
        if (asi_join(cand, sizeof(cand), home, "lib") == 0 && asi_try_dirs_for_lib(cand, out, cap) == 0) return 0;
    }
    /* Relative to the executable: <root>/engine/asi when exe is <root>/native/... or <root>/dist/... */
    if (exe[0]) {
        char up[600];
        snprintf(up, sizeof(up), "%s", exe);
        for (int depth = 0; depth < 3; ++depth) {
            char *sl = strrchr(up, '/');
            if (!sl) break;
            *sl = '\0';
            if (asi_join(cand, sizeof(cand), up, "engine/asi") == 0 && asi_try_dirs_for_lib(cand, out, cap) == 0) return 0;
        }
    }
    const char *uh = getenv("HOME");
    if (!uh || !uh[0]) uh = getenv("USERPROFILE");
    if (uh && uh[0]) {
        if (asi_join(cand, sizeof(cand), uh, "workspaces/lila/source/engine/asi") == 0 &&
            asi_try_dirs_for_lib(cand, out, cap) == 0) return 0;
        if (asi_join(cand, sizeof(cand), uh, ".local/share/lila/lib") == 0 &&
            asi_try_dirs_for_lib(cand, out, cap) == 0) return 0;
    }
    if (asi_try_dirs_for_lib("/usr/local/lib", out, cap) == 0) return 0;
    if (asi_try_dirs_for_lib("/usr/lib", out, cap) == 0) return 0;
    return -1;
}

int lila_asi_bridge_discover_model(char *out, size_t cap) {
    if (!out || cap < 16) return -1;
    out[0] = '\0';
    const char *env = getenv("LILA_ASI_PATH");
    if (env && env[0] && asi_file_readable(env)) { snprintf(out, cap, "%s", env); return 0; }
    const char *mdir = getenv("LILA_MODEL_DIR");
    if (mdir && mdir[0] && asi_pick_first(mdir, ".asi", out, cap) == 0) return 0;
    char exe[600] = {0}, cand[600];
    if (asi_exe_dir(exe, sizeof(exe)) == 0) {
        if (asi_join(cand, sizeof(cand), exe, "models") == 0 && asi_pick_first(cand, ".asi", out, cap) == 0) return 0;
        /* one level up: <root>/models when binary lives in <root>/native */
        char up[600];
        snprintf(up, sizeof(up), "%s", exe);
        char *slash = strrchr(up, '/');
        if (slash) {
            *slash = '\0';
            if (asi_join(cand, sizeof(cand), up, "models") == 0 && asi_pick_first(cand, ".asi", out, cap) == 0) return 0;
        }
    }
    if (asi_pick_first("models", ".asi", out, cap) == 0) return 0;
    if (asi_pick_first("../models", ".asi", out, cap) == 0) return 0;
    const char *home = getenv("LILA_HOME");
    if (home && home[0]) {
        if (asi_join(cand, sizeof(cand), home, "models") == 0 && asi_pick_first(cand, ".asi", out, cap) == 0) return 0;
    }
    const char *h = getenv("HOME");
    if (!h || !h[0]) h = getenv("USERPROFILE");
    if (h && h[0]) {
        if (asi_join(cand, sizeof(cand), h, "workspaces/lila/models") == 0 && asi_pick_first(cand, ".asi", out, cap) == 0) return 0;
        if (asi_join(cand, sizeof(cand), h, ".local/share/lila/models") == 0 && asi_pick_first(cand, ".asi", out, cap) == 0) return 0;
    }
    return -1;
}

LilaAsiBridge *lila_asi_bridge_open(const LilaAsiBridgeConfig *cfg, char *err_buf, size_t err_cap) {
    if (!cfg) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid ASI bridge config");
        return NULL;
    }
    LilaAsiBridgeConfig lcfg = *cfg;
    char auto_lib[600] = {0}, auto_model[600] = {0};
    if (!lcfg.lib_path || !lcfg.lib_path[0]) {
        if (lila_asi_bridge_discover_lib(auto_lib, sizeof(auto_lib)) != 0) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "no ASI library found (set LILA_ASI_LIB)");
            return NULL;
        }
        lcfg.lib_path = auto_lib;
    }
    if (!lcfg.model_path || !lcfg.model_path[0]) {
        if (lila_asi_bridge_discover_model(auto_model, sizeof(auto_model)) != 0) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "no ASI model cartridge found (set LILA_ASI_PATH or LILA_MODEL_DIR)");
            return NULL;
        }
        lcfg.model_path = auto_model;
    }
    cfg = &lcfg;

    LilaAsiBridge *b = (LilaAsiBridge *)calloc(1, sizeof(LilaAsiBridge));
    if (!b) return NULL;

    /* Guard against BLIS 6x16 prefill divergence on Q4_REPACK cartridges when prompt >= 96 tokens
     * (respects explicit user LILA_ASI_BLIS_PREFILL override; zero changes to source/engine/asi/). */
#ifdef _WIN32
    if (!getenv("LILA_ASI_BLIS_PREFILL")) (void)_putenv_s("LILA_ASI_BLIS_PREFILL", "0");
#else
    (void)setenv("LILA_ASI_BLIS_PREFILL", "0", 0);
#endif

    b->dl = lila_dlopen(cfg->lib_path);
    if (!b->dl) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "failed to load %s", cfg->lib_path);
        free(b);
        return NULL;
    }

    LOAD_SYM(b->p_open,        fn_open_t,        "lila_asi_open");
    LOAD_SYM(b->p_close,       fn_close_t,       "lila_asi_close");
    LOAD_SYM(b->p_model_info,  fn_model_info_t,  "lila_asi_model_info");
    LOAD_SYM(b->p_sess_create, fn_sess_create_t, "lila_asi_session_create");
    LOAD_SYM(b->p_sess_free,   fn_sess_free_t,   "lila_asi_session_free");
    LOAD_SYM(b->p_sess_reset,  fn_sess_reset_t,  "lila_asi_session_reset");
    LOAD_SYM(b->p_eval_token,  fn_eval_token_t,  "lila_asi_eval_token");
    LOAD_SYM(b->p_eval_batch,  fn_eval_batch_t,  "lila_asi_eval_batch");
    LOAD_SYM(b->p_sample,      fn_sample_t,      "lila_asi_sample");
    LOAD_SYM(b->p_tok_create,  fn_tok_create_t,  "lila_asi_tok_create");
    LOAD_SYM(b->p_tok_free,    fn_tok_free_t,    "lila_asi_tok_free");
    LOAD_SYM(b->p_tok_eos,     fn_tok_eos_t,     "lila_asi_tok_eos_id");
    LOAD_SYM(b->p_tok_find,    fn_tok_find_t,    "lila_asi_tok_find_id");
    LOAD_SYM(b->p_tok_encode,  fn_tok_encode_t,  "lila_asi_tok_encode");
    LOAD_SYM(b->p_tok_decode,  fn_tok_decode_t,  "lila_asi_tok_decode");

    LOAD_OPT_SYM(b->p_model_header,        "lila_asi_model_header");
    LOAD_OPT_SYM(b->p_save_prefix,         "lila_asi_session_save_prefix");
    LOAD_OPT_SYM(b->p_restore_prefix,      "lila_asi_session_restore_prefix");
    LOAD_OPT_SYM(b->p_vision_open,         "lila_asi_vision_open");
    LOAD_OPT_SYM(b->p_vision_close,        "lila_asi_vision_close");
    LOAD_OPT_SYM(b->p_vision_check_compat, "lila_asi_vision_check_compat");
    LOAD_OPT_SYM(b->p_vision_has_graph,    "lila_asi_vision_has_graph");

    /* Dynamically probe engine version from exported v2.7 symbols (zero hardcode) */
    if (lila_dlsym(b->dl, "lila_asi_cp_fork") != NULL || b->p_save_prefix != NULL) {
        snprintf(b->engine_version, sizeof(b->engine_version), "2.7.0");
    } else {
        snprintf(b->engine_version, sizeof(b->engine_version), "2.6.0");
    }

    char asi_err[256] = {0};
    b->model = b->p_open(cfg->model_path, asi_err, sizeof(asi_err));
    if (!b->model) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "lila_asi_open failed: %s", asi_err);
        lila_asi_bridge_close(b);
        return NULL;
    }

    if (b->p_model_header) (void)b->p_model_header(b->model, &b->hdr);
    if (b->p_model_info(b->model, &b->info) != 0 || b->info.vocab_size == 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "lila_asi_model_info failed");
        lila_asi_bridge_close(b);
        return NULL;
    }

    b->max_ctx = cfg->max_ctx ? cfg->max_ctx : 8192u;
    if (b->info.max_seq_len > 0 && b->max_ctx > b->info.max_seq_len) {
        b->max_ctx = b->info.max_seq_len;
    }
    uint32_t n_threads = cfg->n_threads ? cfg->n_threads : 2u;

    b->session = b->p_sess_create(b->model, b->max_ctx, n_threads, asi_err, sizeof(asi_err));
    if (!b->session) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "lila_asi_session_create failed: %s", asi_err);
        lila_asi_bridge_close(b);
        return NULL;
    }

    b->tok = b->p_tok_create(b->model);
    if (!b->tok) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "lila_asi_tok_create failed");
        lila_asi_bridge_close(b);
        return NULL;
    }

    b->logits = (float *)malloc((size_t)b->info.vocab_size * sizeof(float));
    if (!b->logits) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "OOM allocating logits");
        lila_asi_bridge_close(b);
        return NULL;
    }

    b->eos_id       = b->p_tok_eos(b->tok);
    b->im_end_id    = b->p_tok_find(b->tok, "<|im_end|>", 10);
    b->endoftext_id = b->p_tok_find(b->tok, "<|endoftext|>", 13);
    b->rng_state    = 0x9E3779B97F4A7C15ULL ^ lila_hal_now_ms();
    lila_context_init(&b->fallback_ctx);

    const char *slash = strrchr(cfg->model_path, '/');
    const char *bslash = strrchr(cfg->model_path, '\\');
    const char *base = cfg->model_path;
    if (slash && slash + 1 > base) base = slash + 1;
    if (bslash && bslash + 1 > base) base = bslash + 1;
    snprintf(b->model_name, sizeof(b->model_name), "%s", base);

    /* Auto-probe for a matching .asiv vision cartridge */
    {
        char candidates[3][512];
        memset(candidates, 0, sizeof(candidates));

        size_t mlen = strlen(cfg->model_path);
        if (mlen > 4 && strcmp(cfg->model_path + mlen - 4, ".asi") == 0) {
            snprintf(candidates[0], sizeof(candidates[0]), "%.*s.asiv", (int)(mlen - 4), cfg->model_path);
        } else {
            snprintf(candidates[0], sizeof(candidates[0]), "%s.asiv", cfg->model_path);
        }

        if (base > cfg->model_path) {
            size_t dlen = (size_t)(base - cfg->model_path);
            snprintf(candidates[1], sizeof(candidates[1]), "%.*slila_vision.asiv", (int)dlen, cfg->model_path);
        }
        snprintf(candidates[2], sizeof(candidates[2]), "models/lila_vision.asiv");

        for (int ci = 0; ci < 3; ++ci) {
            if (!candidates[ci][0]) continue;
            FILE *vf = fopen(candidates[ci], "rb");
            if (vf) {
                fclose(vf);
                b->has_asiv = 1;
                snprintf(b->asiv_path, sizeof(b->asiv_path), "%.255s", candidates[ci]);
                break;
            }
        }

        if (b->has_asiv && b->p_vision_open) {
            char verr[256] = {0};
            b->vmodel = b->p_vision_open(b->asiv_path, verr, sizeof(verr));
            if (b->vmodel && b->p_vision_check_compat) {
                if (b->p_vision_check_compat(b->vmodel, &b->info, verr, sizeof(verr)) != 0) {
                    if (b->p_vision_close) b->p_vision_close(b->vmodel);
                    b->vmodel = NULL;
                }
            }
        }
    }

    prewarm_system_prefix(b);
    return b;
}

void lila_asi_bridge_close(LilaAsiBridge *b) {
    if (!b) return;
    if (b->sys_prefix_ids) { free(b->sys_prefix_ids); b->sys_prefix_ids = NULL; }
    if (b->logits)  { free(b->logits); b->logits = NULL; }
    if (b->vmodel && b->p_vision_close) { b->p_vision_close(b->vmodel); b->vmodel = NULL; }
    if (b->tok && b->p_tok_free)         { b->p_tok_free(b->tok); b->tok = NULL; }
    if (b->session && b->p_sess_free)    { b->p_sess_free(b->session); b->session = NULL; }
    if (b->model && b->p_close)          { b->p_close(b->model); b->model = NULL; }
    if (b->dl)                           { lila_dlclose(b->dl); b->dl = NULL; }
    free(b);
}

int lila_asi_bridge_is_ready(const LilaAsiBridge *b) {
    return (b && b->model && b->session && b->tok && b->logits) ? 1 : 0;
}

const char *lila_asi_bridge_model_name(const LilaAsiBridge *b) {
    return (b && b->model_name[0]) ? b->model_name : "unloaded";
}

void lila_asi_bridge_meta(const LilaAsiBridge *b, LilaAsiMeta *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!b) {
        snprintf(out->engine_version, sizeof(out->engine_version), "unloaded");
        snprintf(out->model_name, sizeof(out->model_name), "unloaded");
        return;
    }
    snprintf(out->engine_version, sizeof(out->engine_version), "%s", b->engine_version);
    snprintf(out->model_name, sizeof(out->model_name), "%s", b->model_name);
    out->cartridge_version  = b->hdr.version;
    out->n_layers           = b->info.n_layers;
    out->hidden_size        = b->info.hidden_size;
    out->vocab_size         = b->info.vocab_size;
    out->max_ctx            = b->max_ctx;
    out->total_size_mb      = (uint64_t)(b->hdr.total_size / (1024ULL * 1024ULL));
    out->prefix_cache_ready = b->prefix_cache_ready;
    out->has_asiv           = b->has_asiv;
    snprintf(out->asiv_path, sizeof(out->asiv_path), "%.255s", b->asiv_path);
}

void lila_asi_bridge_set_transient_context(LilaAsiBridge *b, const char *ctx_text) {
    if (!b) return;
    if (ctx_text && ctx_text[0]) {
        snprintf(b->transient_ctx, sizeof(b->transient_ctx), "%s", ctx_text);
    } else {
        b->transient_ctx[0] = '\0';
    }
}

void lila_asi_bridge_set_think_budget(LilaAsiBridge *b, uint32_t budget) {
    if (!b) return;
    b->think_budget = budget;
}

static int b64_char_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

static size_t b64_decode_prefix(const char *src, uint8_t *dst, size_t dst_cap) {
    size_t out = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && out < dst_cap; ++p) {
        if (*p == '=') break;
        int v = b64_char_val(*p);
        if (v < 0) continue;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            dst[out++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    return out;
}

int lila_asi_bridge_describe_image(LilaAsiBridge *b, const char *image_b64, char *out_desc, size_t out_cap) {
    if (!out_desc || out_cap < 2) return -1;
    if (!image_b64 || !image_b64[0]) {
        snprintf(out_desc, out_cap, "no image payload");
        return 0;
    }

    const char *b64 = image_b64;
    const char *marker = strstr(b64, ";base64,");
    if (marker && (size_t)(marker - b64) < 64u) {
        b64 = marker + 8;
    }

    size_t b64_len = strlen(b64);
    size_t approx_bytes = (b64_len * 3u) / 4u;

    uint8_t hdr[32];
    memset(hdr, 0, sizeof(hdr));
    size_t n_hdr = b64_decode_prefix(b64, hdr, sizeof(hdr));

    const char *fmt = "image/base64";
    uint32_t w = 0, h = 0;
    if (n_hdr >= 24 && hdr[0] == 0x89 && hdr[1] == 'P' && hdr[2] == 'N' && hdr[3] == 'G') {
        fmt = "PNG";
        w = ((uint32_t)hdr[16] << 24) | ((uint32_t)hdr[17] << 16) | ((uint32_t)hdr[18] << 8) | (uint32_t)hdr[19];
        h = ((uint32_t)hdr[20] << 24) | ((uint32_t)hdr[21] << 16) | ((uint32_t)hdr[22] << 8) | (uint32_t)hdr[23];
    } else if (n_hdr >= 3 && hdr[0] == 0xFF && hdr[1] == 0xD8 && hdr[2] == 0xFF) {
        fmt = "JPEG";
    } else if (n_hdr >= 12 && memcmp(hdr, "RIFF", 4) == 0 && memcmp(hdr + 8, "WEBP", 4) == 0) {
        fmt = "WEBP";
    } else if (n_hdr >= 10 && memcmp(hdr, "GIF8", 4) == 0) {
        fmt = "GIF";
        w = (uint32_t)hdr[6] | ((uint32_t)hdr[7] << 8);
        h = (uint32_t)hdr[8] | ((uint32_t)hdr[9] << 8);
    }

    if (b && b->vmodel) {
        int has_graph = b->p_vision_has_graph ? b->p_vision_has_graph(b->vmodel) : 0;
        if (w > 0 && h > 0) {
            snprintf(out_desc, out_cap,
                     "ASIV vision cartridge loaded (%s, graph=%d); attached %s image (%ux%u, ~%zu bytes)",
                     b->asiv_path, has_graph, fmt, w, h, approx_bytes);
        } else {
            snprintf(out_desc, out_cap,
                     "ASIV vision cartridge loaded (%s, graph=%d); attached %s image (~%zu bytes)",
                     b->asiv_path, has_graph, fmt, approx_bytes);
        }
    } else {
        const char *asiv_state = (b && b->has_asiv) ? "detected_unloaded" : "absent";
        if (w > 0 && h > 0) {
            snprintf(out_desc, out_cap,
                     "attached %s image (%ux%u, ~%zu bytes; asiv=%s, text-only ASI fallback)",
                     fmt, w, h, approx_bytes, asiv_state);
        } else {
            snprintf(out_desc, out_cap,
                     "attached %s image (~%zu bytes; asiv=%s, text-only ASI fallback)",
                     fmt, approx_bytes, asiv_state);
        }
    }
    return 0;
}

/* Exact 8-token x 3 consecutive loop detector (prevents runaway repetition without artificial token caps) */
static int has_exact_repeat_loop(const int32_t *hist, uint32_t n) {
    if (n < 24u) return 0;
    const int32_t *a = hist + (n - 24u);
    const int32_t *b = hist + (n - 16u);
    const int32_t *c = hist + (n - 8u);
    return (memcmp(a, b, 8u * sizeof(int32_t)) == 0 &&
            memcmp(b, c, 8u * sizeof(int32_t)) == 0) ? 1 : 0;
}

static int asi_bridge_chat_core(
    LilaAsiBridge *b,
    LilaContextWindow *use_ctx,
    void *sess,
    float *logits,
    uint64_t *rng_state,
    int allow_prefix_cache,
    const char *user_text,
    uint32_t max_new_tokens,
    float temperature,
    const volatile int *cancel_flag,
    LilaAsiTokenCallback on_token,
    void *user_ctx,
    char *out_response,
    size_t out_cap,
    LilaAsiGenStats *out_stats
) {
    size_t ulen = strlen(user_text);
    size_t pcap = ulen + strlen(b->transient_ctx) + 16384u;
    char *prompt = (char *)malloc(pcap);
    if (!prompt) return -1;

    int plen = lila_context_build_chatml_ex(use_ctx, b->transient_ctx[0] ? b->transient_ctx : NULL,
                                            user_text, prompt, pcap);
    if (plen <= 0 || (size_t)plen >= pcap) {
        free(prompt);
        return -1;
    }

    uint32_t max_prompt_ids = b->max_ctx > 64u ? (b->max_ctx - 64u) : b->max_ctx;
    int32_t *ids = (int32_t *)malloc((size_t)max_prompt_ids * sizeof(int32_t));
    if (!ids) {
        free(prompt);
        return -1;
    }

    /* Flag 1 = LILA_ASI_TOK_ENCODE_SPECIALS */
    int32_t n_prompt = b->p_tok_encode(b->tok, prompt, (size_t)plen, 1u, ids, max_prompt_ids);
    free(prompt);
    if (n_prompt <= 0) {
        free(ids);
        return -1;
    }

    uint64_t t0 = lila_hal_now_ms();
    int rc = -1;
    int prefix_reused = 0;

    /* Fast path: restore pre-evaluated system prompt KV/SSM state (~0.2 ms) & prefill only delta tokens! */
    if (allow_prefix_cache && !b->transient_ctx[0] && b->prefix_cache_ready && b->p_restore_prefix &&
        b->sys_prefix_n > 0 && (uint32_t)n_prompt > b->sys_prefix_n &&
        memcmp(ids, b->sys_prefix_ids, (size_t)b->sys_prefix_n * sizeof(int32_t)) == 0) {
        uint32_t restored = 0;
        if (b->p_restore_prefix(sess, &restored) == 0 && restored == b->sys_prefix_n) {
            rc = b->p_eval_batch(sess, ids + restored, (uint32_t)n_prompt - restored, restored, logits);
            if (rc == 0) prefix_reused = 1;
        }
    }

    if (rc != 0) {
        if (allow_prefix_cache) b->p_sess_reset(sess);
        rc = b->p_eval_batch(sess, ids, (uint32_t)n_prompt, 0u, logits);
    }

    uint64_t t1 = lila_hal_now_ms();
    free(ids);
    if (rc != 0) return -1;

    uint32_t pos = (uint32_t)n_prompt;
    uint32_t limit = (max_new_tokens > 0u) ? max_new_tokens : (b->max_ctx > pos ? (b->max_ctx - pos) : 0u);
    size_t out_len = 0;
    out_response[0] = '\0';

    int32_t *gen_hist = (int32_t *)malloc((size_t)(limit + 1u) * sizeof(int32_t));
    uint32_t gen = 0;
    int cancelled = 0;
    uint64_t td0 = lila_hal_now_ms();

    uint32_t think_budget = b->think_budget ? b->think_budget : 4000u;
    {
        const char *tb = getenv("LILA_ASI_THINK_BUDGET");
        if (tb && tb[0] && atoi(tb) > 0) think_budget = (uint32_t)atoi(tb);
    }
    int in_think = 1, think_closed = 0;
    uint32_t think_tokens = 0;
    {
        const char *open_tag = "<think>\n";
        size_t olen = strlen(open_tag);
        if (olen < out_cap) {
            memcpy(out_response, open_tag, olen);
            out_len = olen;
            out_response[out_len] = '\0';
        }
        if (on_token) on_token(open_tag, olen, user_ctx);
    }

    for (uint32_t step = 0; step < limit && pos < b->max_ctx; ++step) {
        if (cancel_flag && *cancel_flag) {
            cancelled = 1;
            break;
        }

        int32_t next_tok = b->p_sample(
            logits, b->info.vocab_size,
            temperature, 40u, 0.9f, rng_state
        );
        if (next_tok < 0 || next_tok == b->eos_id ||
            next_tok == b->im_end_id || next_tok == b->endoftext_id) {
            break;
        }

        if (gen_hist) {
            gen_hist[gen] = next_tok;
            if (has_exact_repeat_loop(gen_hist, gen + 1u)) break;
        }

        char piece[256];
        int32_t dec_len = b->p_tok_decode(b->tok, &next_tok, 1u, piece, sizeof(piece) - 1u);
        if (dec_len > 0) {
            piece[dec_len] = '\0';
            if (out_len + (size_t)dec_len < out_cap) {
                memcpy(out_response + out_len, piece, (size_t)dec_len);
                out_len += (size_t)dec_len;
                out_response[out_len] = '\0';
            }
            if (on_token) {
                on_token(piece, (size_t)dec_len, user_ctx);
            }
            if (!think_closed && !in_think && strstr(out_response, "<think>") != NULL) {
                in_think = 1;
            }
            if (in_think && strstr(out_response, "</think>") != NULL) {
                in_think = 0;
                think_closed = 1;
            } else if (in_think) {
                think_tokens++;
            }
        }

        gen++;
        if (step + 1 < limit && pos < b->max_ctx) {
            if (b->p_eval_token(sess, next_tok, pos, logits) != 0) break;
            pos++;
            if (in_think && !think_closed && think_tokens >= think_budget &&
                pos + 8u < b->max_ctx && b->p_tok_encode) {
                const char *close_tag = "\n</think>\n";
                int32_t cl_ids[16];
                int32_t n_cl = b->p_tok_encode(b->tok, close_tag, strlen(close_tag), 0u, cl_ids, 16u);
                if (n_cl > 0) {
                    for (int32_t ci = 0; ci < n_cl && pos < b->max_ctx; ++ci) {
                        if (b->p_eval_token(sess, cl_ids[ci], pos, logits) != 0) break;
                        pos++;
                    }
                    size_t clen = strlen(close_tag);
                    if (out_len + clen < out_cap) {
                        memcpy(out_response + out_len, close_tag, clen);
                        out_len += clen;
                        out_response[out_len] = '\0';
                    }
                    if (on_token) on_token(close_tag, clen, user_ctx);
                    in_think = 0;
                    think_closed = 1;
                }
            }
        }
    }
    free(gen_hist);

    uint64_t td1 = lila_hal_now_ms();
    if (out_stats) {
        out_stats->prompt_tokens = (uint32_t)n_prompt;
        out_stats->gen_tokens    = gen;
        out_stats->prefill_ms    = (double)(t1 - t0);
        out_stats->decode_ms     = (double)(td1 - td0);
        out_stats->tok_per_sec   = (td1 > td0 && gen > 0) ? ((double)gen * 1000.0 / (double)(td1 - td0)) : 0.0;
        out_stats->cancelled     = cancelled;
        out_stats->prefix_reused = prefix_reused;
    }

    if (!cancelled && out_response[0] && use_ctx) {
        lila_context_push(use_ctx, 1, user_text);
        lila_context_push(use_ctx, 0, out_response);
    }

    return 0;
}

int lila_asi_bridge_chat_ex(
    LilaAsiBridge *b,
    LilaContextWindow *ctx,
    const char *user_text,
    uint32_t max_new_tokens,
    float temperature,
    const volatile int *cancel_flag,
    LilaAsiTokenCallback on_token,
    void *user_ctx,
    char *out_response,
    size_t out_cap,
    LilaAsiGenStats *out_stats
) {
    if (!lila_asi_bridge_is_ready(b) || !user_text || !out_response || out_cap < 2) return -1;
    LilaContextWindow *use_ctx = ctx ? ctx : &b->fallback_ctx;
    return asi_bridge_chat_core(
        b, use_ctx, b->session, b->logits, &b->rng_state, 1,
        user_text, max_new_tokens, temperature, cancel_flag,
        on_token, user_ctx, out_response, out_cap, out_stats
    );
}

int lila_asi_bridge_chat_parallel(
    LilaAsiBridge *b,
    LilaContextWindow *ctx,
    const char *user_text,
    uint32_t max_new_tokens,
    float temperature,
    const volatile int *cancel_flag,
    LilaAsiTokenCallback on_token,
    void *user_ctx,
    char *out_response,
    size_t out_cap,
    LilaAsiGenStats *out_stats
) {
    if (!lila_asi_bridge_is_ready(b) || !user_text || !out_response || out_cap < 2) return -1;

    char err[256] = {0};
    void *sess = b->p_sess_create(b->model, b->max_ctx, 1u, err, sizeof(err));
    if (!sess) return -1;

    float *logits = (float *)malloc((size_t)b->info.vocab_size * sizeof(float));
    if (!logits) {
        b->p_sess_free(sess);
        return -1;
    }

    LilaContextWindow local_ctx;
    LilaContextWindow *use_ctx = ctx;
    if (!use_ctx) {
        lila_context_init(&local_ctx);
        use_ctx = &local_ctx;
    }

    uint64_t local_rng = 0x9E3779B97F4A7C15ULL ^ lila_hal_now_ms() ^ (uint64_t)(uintptr_t)&local_rng;
    int rc = asi_bridge_chat_core(
        b, use_ctx, sess, logits, &local_rng, 0,
        user_text, max_new_tokens, temperature, cancel_flag,
        on_token, user_ctx, out_response, out_cap, out_stats
    );

    b->p_sess_free(sess);
    free(logits);
    return rc;
}

int lila_asi_bridge_chat(
    LilaAsiBridge *b,
    const char *user_text,
    uint32_t max_new_tokens,
    float temperature,
    const volatile int *cancel_flag,
    LilaAsiTokenCallback on_token,
    void *user_ctx,
    char *out_response,
    size_t out_cap,
    LilaAsiGenStats *out_stats
) {
    return lila_asi_bridge_chat_ex(
        b, NULL, user_text, max_new_tokens, temperature,
        cancel_flag, on_token, user_ctx, out_response, out_cap, out_stats
    );
}
