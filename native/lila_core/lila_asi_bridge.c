/*
 * lila_asi_bridge.c — Pure C11 Dynamic Runtime Bridge to liblila_asi.so
 */

#include "lila_asi_bridge.h"
#include "lila_personality.h"
#include "../lila_hal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

/* Minimal ABI mirrors matching source/engine/asi/asi_v2.h (96-byte AsiV2ModelConfig) */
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
typedef void *(*fn_sess_create_t)(void *, uint32_t, uint32_t, char *, size_t);
typedef void  (*fn_sess_free_t)(void *);
typedef void  (*fn_sess_reset_t)(void *);
typedef int   (*fn_eval_token_t)(void *, int32_t, uint32_t, float *);
typedef int   (*fn_eval_batch_t)(void *, const int32_t *, uint32_t, uint32_t, float *);
typedef int32_t (*fn_sample_t)(const float *, uint32_t, float, uint32_t, float, uint64_t *);
typedef void *(*fn_tok_create_t)(const void *);
typedef void  (*fn_tok_free_t)(void *);
typedef int32_t (*fn_tok_eos_t)(const void *);
typedef int32_t (*fn_tok_find_t)(const void *, const char *, size_t);
typedef int32_t (*fn_tok_encode_t)(const void *, const char *, size_t, uint32_t, int32_t *, uint32_t);
typedef int32_t (*fn_tok_decode_t)(const void *, const int32_t *, uint32_t, char *, size_t);

struct LilaAsiBridge {
    lila_dl_t            dl;
    void                *model;
    void                *session;
    void                *tok;
    BridgeAsiModelConfig info;
    float               *logits;
    uint32_t             max_ctx;
    int32_t              eos_id;
    int32_t              im_end_id;
    int32_t              endoftext_id;
    uint64_t             rng_state;
    char                 model_name[128];
    char                 transient_ctx[2048];

    fn_open_t            p_open;
    fn_close_t           p_close;
    fn_model_info_t      p_model_info;
    fn_sess_create_t     p_sess_create;
    fn_sess_free_t       p_sess_free;
    fn_sess_reset_t      p_sess_reset;
    fn_eval_token_t      p_eval_token;
    fn_eval_batch_t      p_eval_batch;
    fn_sample_t          p_sample;
    fn_tok_create_t      p_tok_create;
    fn_tok_free_t        p_tok_free;
    fn_tok_eos_t         p_tok_eos;
    fn_tok_find_t        p_tok_find;
    fn_tok_encode_t      p_tok_encode;
    fn_tok_decode_t      p_tok_decode;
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

LilaAsiBridge *lila_asi_bridge_open(const LilaAsiBridgeConfig *cfg, char *err_buf, size_t err_cap) {
    if (!cfg || !cfg->lib_path || !cfg->model_path) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid ASI bridge config");
        return NULL;
    }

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

    char asi_err[256] = {0};
    b->model = b->p_open(cfg->model_path, asi_err, sizeof(asi_err));
    if (!b->model) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "lila_asi_open failed: %s", asi_err);
        lila_asi_bridge_close(b);
        return NULL;
    }

    if (b->p_model_info(b->model, &b->info) != 0 || b->info.vocab_size == 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "lila_asi_model_info failed");
        lila_asi_bridge_close(b);
        return NULL;
    }

    b->max_ctx = cfg->max_ctx ? cfg->max_ctx : 2048u;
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

    const char *slash = strrchr(cfg->model_path, '/');
    const char *bslash = strrchr(cfg->model_path, '\\');
    const char *base = cfg->model_path;
    if (slash && slash + 1 > base) base = slash + 1;
    if (bslash && bslash + 1 > base) base = bslash + 1;
    snprintf(b->model_name, sizeof(b->model_name), "%s", base);

    return b;
}

void lila_asi_bridge_close(LilaAsiBridge *b) {
    if (!b) return;
    if (b->logits)  { free(b->logits); b->logits = NULL; }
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

void lila_asi_bridge_set_transient_context(LilaAsiBridge *b, const char *ctx_text) {
    if (!b) return;
    if (ctx_text && ctx_text[0]) {
        snprintf(b->transient_ctx, sizeof(b->transient_ctx), "%s", ctx_text);
    } else {
        b->transient_ctx[0] = '\0';
    }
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
    if (!lila_asi_bridge_is_ready(b) || !user_text || !out_response || out_cap < 2) return -1;
    if (max_new_tokens == 0 || max_new_tokens > 1024u) max_new_tokens = 256u;

    /* Full Lila behavioral identity + transient capability telemetry + sliding turn history */
    size_t ulen = strlen(user_text);
    size_t pcap = ulen + strlen(b->transient_ctx) + 4096u;
    char *prompt = (char *)malloc(pcap);
    if (!prompt) return -1;

    static LilaContextWindow g_ctx;
    int plen = lila_context_build_chatml_ex(&g_ctx, b->transient_ctx[0] ? b->transient_ctx : NULL,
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

    b->p_sess_reset(b->session);

    uint64_t t0 = lila_hal_now_ms();
    int rc = b->p_eval_batch(b->session, ids, (uint32_t)n_prompt, 0u, b->logits);
    uint64_t t1 = lila_hal_now_ms();
    free(ids);
    if (rc != 0) return -1;

    uint32_t pos = (uint32_t)n_prompt;
    size_t out_len = 0;
    out_response[0] = '\0';

    uint32_t gen = 0;
    int cancelled = 0;
    uint64_t td0 = lila_hal_now_ms();

    for (uint32_t step = 0; step < max_new_tokens && pos < b->max_ctx; ++step) {
        if (cancel_flag && *cancel_flag) {
            cancelled = 1;
            break;
        }

        int32_t next_tok = b->p_sample(
            b->logits, b->info.vocab_size,
            temperature, 40u, 0.9f, &b->rng_state
        );
        if (next_tok < 0 || next_tok == b->eos_id ||
            next_tok == b->im_end_id || next_tok == b->endoftext_id) {
            break;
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
        }

        gen++;
        if (step + 1 < max_new_tokens && pos < b->max_ctx) {
            if (b->p_eval_token(b->session, next_tok, pos, b->logits) != 0) break;
            pos++;
        }
    }

    uint64_t td1 = lila_hal_now_ms();
    if (out_stats) {
        out_stats->prompt_tokens = (uint32_t)n_prompt;
        out_stats->gen_tokens    = gen;
        out_stats->prefill_ms    = (double)(t1 - t0);
        out_stats->decode_ms     = (double)(td1 - td0);
        out_stats->tok_per_sec   = (td1 > td0 && gen > 0) ? ((double)gen * 1000.0 / (double)(td1 - td0)) : 0.0;
        out_stats->cancelled     = cancelled;
    }

    if (!cancelled && out_response[0]) {
        lila_context_push(&g_ctx, 1, user_text);
        lila_context_push(&g_ctx, 0, out_response);
    }

    return 0;
}
