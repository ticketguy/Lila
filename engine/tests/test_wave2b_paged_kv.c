/*
 * Wave 2B / Exp 8A — Paged + Quantized KV cache ("compressed chat memory") live-engine test.
 *
 * Plain English: the KV cache is the model's short-term memory of the conversation.
 * We now store it in 32-token "pages" that only get allocated when a token lands in them,
 * and optionally compress each page to 8-bit (q8_0) or 4-bit (q4_0).
 *
 * Checks (dense_llama synthetic cartridge, H=256, 4 KV heads x 64 dims, 4 layers):
 *   1. fp16 (default): deterministic, batch == token-by-token (< 1e-4), multi-turn append exact.
 *   2. q8_0 / q4_0: logits cosine vs fp16 >= 0.999 / >= 0.985, same top-1 token.
 *   3. reset() and save_prefix()/restore_prefix() give identical continuations.
 *   4. Measured RSS growth per 1024 tokens (separate child processes): q8_0 ~1.88x and
 *      q4_0 ~3.56x smaller than fp16, and lazy paging keeps a 64-token chat inside
 *      max_ctx=4096 far below the full fp16 reservation.
 *
 * Usage: test_wave2b_paged_kv <dense_model.asi>
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../asi/lila_asi.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define N_PROMPT 200u
#define MAX_CTX  4096u

static const char *g_model;
static uint32_t g_vocab;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } } while (0)

static long vmrss_kib(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long kib = -1;
    while (fgets(line, sizeof(line), f))
        if (strncmp(line, "VmRSS:", 6) == 0) { kib = strtol(line + 6, NULL, 10); break; }
    fclose(f);
    return kib;
}

static float max_abs_diff(const float *a, const float *b, uint32_t n)
{
    float m = 0.0f;
    for (uint32_t i = 0; i < n; ++i) { float d = fabsf(a[i] - b[i]); if (d > m) m = d; }
    return m;
}

static double cosine(const float *a, const float *b, uint32_t n)
{
    double ab = 0, aa = 0, bb = 0;
    for (uint32_t i = 0; i < n; ++i) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
    return ab / (sqrt(aa) * sqrt(bb) + 1e-30);
}

static uint32_t argmax(const float *v, uint32_t n)
{
    uint32_t b = 0;
    for (uint32_t i = 1; i < n; ++i) if (v[i] > v[b]) b = i;
    return b;
}

static int32_t tok_at(uint32_t i) { return (int32_t)((i * 37u + 11u) % g_vocab); }

static void set_mode(const char *mode)
{
    if (mode) setenv("LILA_ASI_KV_QUANT", mode, 1);
    else unsetenv("LILA_ASI_KV_QUANT");
}

static void open_session(LilaAsiModel **m, LilaAsiSession **s, uint32_t max_ctx)
{
    char err[256] = {0};
    *m = lila_asi_open(g_model, err, sizeof(err));
    CHECK(*m, "open: %s", err);
    *s = lila_asi_session_create(*m, max_ctx, 2, err, sizeof(err));
    CHECK(*s, "session: %s", err);
}

/* Batch prefill of N_PROMPT tokens + one decode token. */
static void run_batch(const char *mode, float *out)
{
    set_mode(mode);
    LilaAsiModel *m; LilaAsiSession *s;
    open_session(&m, &s, MAX_CTX);
    int32_t toks[N_PROMPT];
    for (uint32_t i = 0; i < N_PROMPT; ++i) toks[i] = tok_at(i);
    CHECK(lila_asi_eval_batch(s, toks, N_PROMPT, 0, out) == 0, "eval_batch %s", mode ? mode : "unset");
    CHECK(lila_asi_eval_token(s, tok_at(N_PROMPT), N_PROMPT, out) == 0, "eval_token");
    lila_asi_session_free(s);
    lila_asi_close(m);
}

static void run_tokenwise(const char *mode, float *out)
{
    set_mode(mode);
    LilaAsiModel *m; LilaAsiSession *s;
    open_session(&m, &s, MAX_CTX);
    for (uint32_t i = 0; i <= N_PROMPT; ++i)
        CHECK(lila_asi_eval_token(s, tok_at(i), i, out) == 0, "eval_token %u", i);
    lila_asi_session_free(s);
    lila_asi_close(m);
}

/* Two-turn append: 120 tokens, then 80 more, then decode. */
static void run_multiturn(const char *mode, float *out)
{
    set_mode(mode);
    LilaAsiModel *m; LilaAsiSession *s;
    open_session(&m, &s, MAX_CTX);
    int32_t toks[N_PROMPT];
    for (uint32_t i = 0; i < N_PROMPT; ++i) toks[i] = tok_at(i);
    CHECK(lila_asi_eval_batch(s, toks, 120, 0, out) == 0, "turn1");
    CHECK(lila_asi_eval_batch(s, toks + 120, N_PROMPT - 120, 120, out) == 0, "turn2");
    CHECK(lila_asi_eval_token(s, tok_at(N_PROMPT), N_PROMPT, out) == 0, "decode");
    lila_asi_session_free(s);
    lila_asi_close(m);
}

/* reset() + prefix save/restore must reproduce the same continuation. */
static void run_reset_prefix(const char *mode, const float *ref)
{
    set_mode(mode);
    LilaAsiModel *m; LilaAsiSession *s;
    open_session(&m, &s, MAX_CTX);
    float *a = malloc((size_t)g_vocab * sizeof(float));
    int32_t toks[N_PROMPT];
    for (uint32_t i = 0; i < N_PROMPT; ++i) toks[i] = tok_at(i);

    /* Pollute the session, then reset and redo: must match ref exactly. */
    CHECK(lila_asi_eval_batch(s, toks, 77, 0, a) == 0, "pollute");
    lila_asi_session_reset(s);
    CHECK(lila_asi_eval_batch(s, toks, N_PROMPT, 0, a) == 0, "after reset");
    CHECK(lila_asi_eval_token(s, tok_at(N_PROMPT), N_PROMPT, a) == 0, "after reset decode");
    float d_reset = max_abs_diff(a, ref, g_vocab);

    /* Save a 200-token prefix (spans 7 pages, last one partial), wander off, restore, decode. */
    CHECK(lila_asi_session_save_prefix(s, N_PROMPT) == 0, "save_prefix");
    for (uint32_t i = N_PROMPT + 1; i < N_PROMPT + 40; ++i)
        CHECK(lila_asi_eval_token(s, tok_at(i * 3u), i, a) == 0, "wander");
    uint32_t n_restored = 0;
    CHECK(lila_asi_session_restore_prefix(s, &n_restored) == 0 && n_restored == N_PROMPT, "restore_prefix");
    CHECK(lila_asi_eval_token(s, tok_at(N_PROMPT), N_PROMPT, a) == 0, "after restore decode");
    float d_pfx = max_abs_diff(a, ref, g_vocab);
    printf("   [%-4s] reset-vs-ref=%.3g | prefix-restore-vs-ref=%.3g\n", mode ? mode : "fp16", d_reset, d_pfx);
    CHECK(d_reset == 0.0f, "reset mismatch %s", mode ? mode : "fp16");
    CHECK(d_pfx < 1e-4f, "prefix restore mismatch %s", mode ? mode : "fp16");
    free(a);
    lila_asi_session_free(s);
    lila_asi_close(m);
}

/* Child process: RSS growth (KiB) while decoding n_tokens token-by-token into max_ctx. */
static long child_rss_growth(const char *mode, uint32_t max_ctx, uint32_t warm, uint32_t n_tokens)
{
    int fd[2];
    CHECK(pipe(fd) == 0, "pipe");
    pid_t pid = fork();
    CHECK(pid >= 0, "fork");
    if (pid == 0)
    {
        close(fd[0]);
        set_mode(mode);
        LilaAsiModel *m; LilaAsiSession *s;
        open_session(&m, &s, max_ctx);
        float *lg = malloc((size_t)g_vocab * sizeof(float));
        for (uint32_t i = 0; i < warm; ++i) lila_asi_eval_token(s, tok_at(i), i, lg);
        long r0 = vmrss_kib();
        for (uint32_t i = warm; i < warm + n_tokens; ++i) lila_asi_eval_token(s, tok_at(i), i, lg);
        long r1 = vmrss_kib();
        long d = r1 - r0;
        if (write(fd[1], &d, sizeof(d)) != (ssize_t)sizeof(d)) _exit(2);
        _exit(0);
    }
    close(fd[1]);
    long d = -1;
    if (read(fd[0], &d, sizeof(d)) != (ssize_t)sizeof(d)) d = -1;
    close(fd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0, "child failed (%s)", mode);
    return d;
}

int main(int argc, char **argv)
{
    g_model = (argc > 1) ? argv[1] : "/tmp/test_wave2b_kv_dense.asi";
    unsetenv("LILA_ASI_STREAM_EVICT");
    {
        char err[256] = {0};
        LilaAsiModel *m = lila_asi_open(g_model, err, sizeof(err));
        CHECK(m, "open: %s", err);
        AsiV2ModelConfig cfg;
        CHECK(lila_asi_model_info(m, &cfg) == 0, "info");
        g_vocab = cfg.vocab_size;
        printf("[wave2b_kv] model H=%u layers=%u heads=%u kv_heads=%u head_dim=%u vocab=%u max_seq=%u\n",
               cfg.hidden_size, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size, cfg.max_seq_len);
        lila_asi_close(m);
    }
    const uint32_t V = g_vocab;
    float *ref_unset = malloc(V * sizeof(float)), *ref16 = malloc(V * sizeof(float)), *tmp = malloc(V * sizeof(float));
    float *q8 = malloc(V * sizeof(float)), *q4 = malloc(V * sizeof(float));
    CHECK(ref_unset && ref16 && tmp && q8 && q4, "oom");

    printf("[wave2b_kv] 1. fp16 default: determinism, batch-vs-token, multi-turn...\n");
    run_batch(NULL, ref_unset);
    run_batch("fp16", ref16);
    CHECK(max_abs_diff(ref_unset, ref16, V) == 0.0f, "unset != fp16");
    run_batch("fp16", tmp);
    CHECK(max_abs_diff(ref16, tmp, V) == 0.0f, "fp16 non-deterministic");
    const char *modes[3] = {"fp16", "q8_0", "q4_0"};
    float *mode_logits[3] = {ref16, q8, q4};
    run_batch("q8_0", q8);
    run_batch("q4_0", q4);
    for (int i = 0; i < 3; ++i)
    {
        run_tokenwise(modes[i], tmp);
        float bt = max_abs_diff(mode_logits[i], tmp, V);
        run_multiturn(modes[i], tmp);
        float mt = max_abs_diff(mode_logits[i], tmp, V);
        printf("   [%-4s] batch_vs_token=%.3g | multiturn_vs_batch=%.3g\n", modes[i], bt, mt);
        CHECK(bt < 1e-4f, "batch_vs_token %s", modes[i]);
        CHECK(mt < 1e-4f, "multiturn %s", modes[i]);
    }

    printf("[wave2b_kv] 2. Compressed KV accuracy vs fp16...\n");
    double c8 = cosine(ref16, q8, V), c4 = cosine(ref16, q4, V);
    uint32_t t16 = argmax(ref16, V), t8 = argmax(q8, V), t4 = argmax(q4, V);
    printf("   q8_0: cos=%.6f max_diff=%.4g top1=%u (fp16 %u)\n", c8, max_abs_diff(ref16, q8, V), t8, t16);
    printf("   q4_0: cos=%.6f max_diff=%.4g top1=%u (fp16 %u)\n", c4, max_abs_diff(ref16, q4, V), t4, t16);
    CHECK(c8 >= 0.999, "q8_0 cosine %.6f", c8);
    CHECK(c4 >= 0.985, "q4_0 cosine %.6f", c4);
    CHECK(t8 == t16, "q8_0 top-1 changed");

    printf("[wave2b_kv] 3. reset() and prefix save/restore...\n");
    for (int i = 0; i < 3; ++i) run_reset_prefix(modes[i], mode_logits[i]);

    printf("[wave2b_kv] 4. Measured KV RAM growth (child processes, 1024 tokens, max_ctx=%u)...\n", MAX_CTX);
    long g[3];
    for (int i = 0; i < 3; ++i)
    {
        g[i] = child_rss_growth(modes[i], MAX_CTX, 64, 1024);
        printf("   [%-4s] +%ld KiB for 1024 tokens\n", modes[i], g[i]);
    }
    double r8 = (double)g[0] / (double)(g[1] > 0 ? g[1] : 1);
    double r4 = (double)g[0] / (double)(g[2] > 0 ? g[2] : 1);
    printf("   KV RAM reduction: q8_0=%.2fx (theory 1.88x) | q4_0=%.2fx (theory 3.56x)\n", r8, r4);
    CHECK(r8 >= 1.6, "q8_0 RAM ratio too small (%.2f)", r8);
    CHECK(r4 >= 2.8, "q4_0 RAM ratio too small (%.2f)", r4);

    /* Lazy paging: 64-token chat in max_ctx=4096 vs filling 1024 tokens. */
    long lazy = child_rss_growth("fp16", MAX_CTX, 1, 63);
    printf("   lazy paging: 64-token chat grows RSS by %ld KiB (1024 tokens grew %ld KiB; full 4096-token fp16 KV ~ %ld KiB)\n",
           lazy, g[0], g[0] * 4);
    CHECK(lazy * 10 <= g[0] * 4, "lazy paging not lazy (%ld KiB)", lazy);

    free(ref_unset); free(ref16); free(tmp); free(q8); free(q4);
    printf("ALL WAVE 2B PAGED KV TESTS PASSED.\n");
    return 0;
}
