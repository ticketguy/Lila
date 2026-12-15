#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include "asi_graph_vm.h"
#include "asi_planner.h"
#include "engine_v27/asi/asi_tokenizer.h"

#define P3_MAX_K       64u
#define P3_MAX_PROMPT  512u
#define P3_MAX_GEN     256u
#define P3_NGRAM_CAP   1024u
#define P3_NGRAM_LEN   6u
#define P3_JACOBI_W    8u

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int32_t argmax_f32(const float *v, uint32_t n)
{
    int32_t best = 0;
    float best_v = v[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > best_v) {
            best_v = v[i];
            best = (int32_t)i;
        }
    }
    return best;
}

static double peak_rss_mb(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        unsigned long kb = 0;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "VmHWM: %lu kB", &kb) == 1) {
                fclose(f);
                return (double)kb / 1024.0;
            }
        }
        fclose(f);
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return (double)ru.ru_maxrss / 1024.0;
    }
    return 0.0;
}

static long major_faults(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) return ru.ru_majflt;
    return 0;
}

static void drop_page_cache(const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }
}

/* --- Lookahead N-Gram Pool --- */
typedef struct {
    int32_t  toks[P3_NGRAM_LEN];
    uint32_t len;
    uint64_t stamp;
    uint32_t hits;
} NGramEntry;

typedef struct {
    NGramEntry entries[P3_NGRAM_CAP];
    uint32_t   count;
    uint64_t   clock;
} NGramPool;

static void ngram_pool_init(NGramPool *pool)
{
    memset(pool, 0, sizeof(*pool));
}

static void ngram_pool_add(NGramPool *pool, const int32_t *seq, uint32_t len)
{
    if (!pool || !seq || len < 2u) return;
    if (len > P3_NGRAM_LEN) len = P3_NGRAM_LEN;
    pool->clock++;

    /* Deduplicate exact sequence in pool and bump recency/hits */
    for (uint32_t i = 0; i < pool->count; ++i) {
        NGramEntry *e = &pool->entries[i];
        if (e->len == len && memcmp(e->toks, seq, (size_t)len * sizeof(int32_t)) == 0) {
            e->stamp = pool->clock;
            e->hits++;
            return;
        }
    }

    uint32_t slot = pool->count;
    if (pool->count < P3_NGRAM_CAP) {
        pool->count++;
    } else {
        /* Evict oldest */
        uint64_t oldest = UINT64_MAX;
        slot = 0;
        for (uint32_t i = 0; i < P3_NGRAM_CAP; ++i) {
            if (pool->entries[i].stamp < oldest) {
                oldest = pool->entries[i].stamp;
                slot = i;
            }
        }
    }
    NGramEntry *dst = &pool->entries[slot];
    memcpy(dst->toks, seq, (size_t)len * sizeof(int32_t));
    dst->len = len;
    dst->stamp = pool->clock;
    dst->hits = 1u;
}

static void ngram_pool_ingest_seq(NGramPool *pool, const int32_t *seq, uint32_t n)
{
    for (uint32_t i = 0; i + 1u < n; ++i) {
        uint32_t max_l = n - i;
        if (max_l > P3_NGRAM_LEN) max_l = P3_NGRAM_LEN;
        ngram_pool_add(pool, seq + i, max_l);
    }
}

/* --- Set-Deduplicated Permutation Tree Builder --- */
typedef struct {
    int32_t  tokens[P3_MAX_K];
    int32_t  parents[P3_MAX_K];
    uint32_t n_nodes;
    uint32_t raw_path_tokens;
} SetTree;

static void set_tree_init(SetTree *tree, int32_t root_tok)
{
    tree->tokens[0] = root_tok;
    tree->parents[0] = -1;
    tree->n_nodes = 1u;
    tree->raw_path_tokens = 1u;
}

static void set_tree_merge_path(SetTree *tree, const int32_t *path, uint32_t len, uint32_t max_nodes, uint32_t max_depth)
{
    if (!tree || !path || len < 2u || path[0] != tree->tokens[0]) return;
    if (len > max_depth + 1u) len = max_depth + 1u;
    if (len < 2u) return;

    int32_t cur = 0;
    uint32_t merged_tokens = 1u; /* counts root */
    for (uint32_t d = 1u; d < len; ++d) {
        int32_t tok = path[d];
        int32_t found = -1;
        for (uint32_t c = 1u; c < tree->n_nodes; ++c) {
            if (tree->parents[c] == cur && tree->tokens[c] == tok) {
                found = (int32_t)c;
                break;
            }
        }
        if (found >= 0) {
            cur = found;
            merged_tokens++;
        } else if (tree->n_nodes < max_nodes) {
            int32_t nid = (int32_t)tree->n_nodes++;
            tree->tokens[nid] = tok;
            tree->parents[nid] = cur;
            cur = nid;
            merged_tokens++;
        } else {
            break;
        }
    }
    if (merged_tokens > 1u) {
        tree->raw_path_tokens += merged_tokens;
    }
}

/* --- Benchmark Result Struct --- */
typedef struct {
    uint32_t method;
    uint32_t k_sweet;
    uint32_t n_gen;
    uint32_t n_sweeps;
    uint64_t total_raw_tokens;
    uint64_t total_unique_nodes;
    double   gen_s;
    double   prefill_s;
    double   accepted_tok_s;
    double   eff_tok_per_sweep;
    double   dedup_ratio;
    double   quartz_byte_hit_pct;
    double   ring_byte_hit_pct;
    double   ssd_mb;
    double   ssd_mb_s;
    double   vmhwm_mb;
    long     majflt;
    double   cold_pct;
    uint32_t parity_mismatch;
    int32_t  gen_tokens[P3_MAX_GEN];
} MethodResult;

static int prefill_prompt(AsiGraphVM *vm, const int32_t *prompt_ids, uint32_t n_prompt,
                          uint32_t chunk_b, uint32_t V, float *logits,
                          int32_t *out_first_tok, double *out_prefill_s)
{
    double t0 = now_s();
    if (chunk_b == 0u) chunk_b = 1u;
    /* Batch-prefill prompt_ids[0 .. n_prompt - 2] in chunks of chunk_b, then run last token for logits */
    uint32_t i = 0u;
    while (i + 1u < n_prompt) {
        uint32_t rem = (n_prompt - 1u) - i;
        uint32_t b = (rem < chunk_b) ? rem : chunk_b;
        if (asi_graph_vm_forward_batch(vm, prompt_ids + i, b, i, 0, NULL) != 0) return -1;
        i += b;
    }
    if (asi_graph_vm_forward_token(vm, prompt_ids[n_prompt - 1u], n_prompt - 1u, logits) != 0) return -1;
    *out_prefill_s = now_s() - t0;
    *out_first_tok = argmax_f32(logits, V);
    return 0;
}

static int run_method(AsiPlanner *planner,
                      const int32_t *prompt_ids,
                      uint32_t n_prompt,
                      uint32_t n_gen,
                      uint32_t method,
                      uint32_t k_sweet,
                      uint32_t prefill_b,
                      const int32_t *ref_tokens,
                      const char *model_path,
                      int cold_start,
                      MethodResult *res)
{
    memset(res, 0, sizeof(*res));
    res->method = method;
    res->k_sweet = (method == 1u) ? 1u : k_sweet;
    res->n_gen = n_gen;

    if (cold_start) drop_page_cache(model_path);

    AsiGraphVM *vm = asi_planner_vm(planner);
    const AsiV2Cartridge *cart = asi_planner_cartridge(planner);
    uint32_t V = cart->config.vocab_size;

    asi_graph_vm_reset(vm);

    uint32_t max_b = (method == 1u) ? 1u : k_sweet;
    if (max_b > P3_MAX_K) max_b = P3_MAX_K;
    float *logits = (float *)malloc((size_t)max_b * (size_t)V * sizeof(float));
    if (!logits) return -1;

    int32_t cur_tok = 0;
    if (prefill_prompt(vm, prompt_ids, n_prompt, prefill_b, V, logits, &cur_tok, &res->prefill_s) != 0) {
        free(logits);
        return -1;
    }

    AsiPlannerStats pstats_before;
    asi_planner_get_stats(planner, &pstats_before);

    NGramPool pool;
    ngram_pool_init(&pool);
    if (method == 3u) {
        ngram_pool_ingest_seq(&pool, prompt_ids, n_prompt);
    }

    int32_t jacobi[P3_JACOBI_W];
    for (uint32_t i = 0; i < P3_JACOBI_W; ++i) jacobi[i] = cur_tok;

    uint32_t gen_count = 0u;
    uint32_t pos = n_prompt;
    int32_t prev_committed = (n_prompt > 0) ? prompt_ids[n_prompt - 1u] : cur_tok;

    double tg0 = now_s();

    if (method == 1u) {
        /* Method 1: B=1 Baseline */
        while (gen_count < n_gen) {
            if (asi_graph_vm_forward_token(vm, cur_tok, pos, logits) != 0) {
                free(logits);
                return -1;
            }
            res->gen_tokens[gen_count] = cur_tok;
            res->n_sweeps++;
            res->total_raw_tokens++;
            res->total_unique_nodes++;
            gen_count++;
            pos++;
            cur_tok = argmax_f32(logits, V);
        }
    } else if (method == 2u) {
        /* Method 2: Pure Jacobi Block Decoding (W = 8 window, zero n-gram pool) */
        uint32_t W = P3_JACOBI_W;
        if (W > k_sweet) W = k_sweet;
        while (gen_count < n_gen) {
            uint32_t rem = n_gen - gen_count;
            uint32_t B = (rem < W) ? rem : W;
            int32_t tree_toks[P3_MAX_K];
            int32_t tree_parents[P3_MAX_K];
            tree_toks[0] = cur_tok;
            tree_parents[0] = -1;
            for (uint32_t i = 1u; i < B; ++i) {
                tree_toks[i] = jacobi[i];
                tree_parents[i] = (int32_t)(i - 1u);
            }

            if (asi_graph_vm_forward_tree(vm, tree_toks, tree_parents, B, pos, logits) != 0) {
                free(logits);
                return -1;
            }
            res->n_sweeps++;
            res->total_raw_tokens += B;
            res->total_unique_nodes += B;

            int32_t preds[P3_MAX_K];
            for (uint32_t i = 0; i < B; ++i) {
                preds[i] = argmax_f32(logits + (size_t)i * V, V);
            }

            /* Longest exact greedy match along chain 0 -> 1 -> ... -> B-1 */
            uint32_t win_len = 1u;
            res->gen_tokens[gen_count++] = cur_tok;
            while (win_len < B && gen_count < n_gen && tree_toks[win_len] == preds[win_len - 1u]) {
                res->gen_tokens[gen_count++] = tree_toks[win_len];
                win_len++;
            }
            int32_t win_node = (int32_t)(win_len - 1u);
            if (asi_graph_vm_commit_tree_path(vm, tree_parents, B, pos, win_node) < 0) {
                free(logits);
                return -1;
            }
            pos += win_len;
            cur_tok = preds[win_node];

            /* Update Jacobi window from predictions */
            int32_t new_jacobi[P3_JACOBI_W];
            new_jacobi[0] = cur_tok;
            for (uint32_t i = 1u; i < W; ++i) {
                uint32_t src_idx = win_len - 1u + i;
                if (src_idx < B) new_jacobi[i] = preds[src_idx];
                else new_jacobi[i] = preds[B - 1u];
            }
            memcpy(jacobi, new_jacobi, sizeof(jacobi));
        }
    } else {
        /* Method 3: Lookahead N-Gram Pool + Set-Deduplicated Permutation Tree */
        uint32_t W = P3_JACOBI_W;
        if (W > k_sweet) W = k_sweet;
        while (gen_count < n_gen) {
            uint32_t rem = n_gen - gen_count;
            uint32_t max_depth = (rem > 0u) ? (rem - 1u) : 0u;
            if (max_depth >= P3_NGRAM_LEN) max_depth = P3_NGRAM_LEN - 1u;

            SetTree tree;
            set_tree_init(&tree, cur_tok);

            /* 1. Merge Jacobi trajectory chain */
            if (rem > 1u) {
                int32_t jpath[P3_JACOBI_W];
                jpath[0] = cur_tok;
                for (uint32_t i = 1u; i < W; ++i) jpath[i] = jacobi[i];
                set_tree_merge_path(&tree, jpath, W, k_sweet, max_depth);
            }

            /* 2. Merge 2-gram context matches (prev_committed, cur_tok, ...) first (most recent first) */
            for (int32_t pass = 0; pass < 2 && tree.n_nodes < k_sweet; ++pass) {
                /* Scan pool in reverse recency order */
                /* Simple selection of top matching entries by stamp */
                uint8_t used[P3_NGRAM_CAP];
                memset(used, 0, pool.count);
                for (uint32_t iter = 0; iter < pool.count && tree.n_nodes < k_sweet; ++iter) {
                    int32_t best_idx = -1;
                    uint64_t best_score = 0;
                    for (uint32_t i = 0; i < pool.count; ++i) {
                        if (used[i]) continue;
                        const NGramEntry *e = &pool.entries[i];
                        if (pass == 0) {
                            /* 2-gram prefix: e->toks[0] == prev_committed && e->toks[1] == cur_tok */
                            if (e->len >= 3u && e->toks[0] == prev_committed && e->toks[1] == cur_tok) {
                                uint64_t sc = e->stamp + (uint64_t)e->hits * 16u;
                                if (sc > best_score) { best_score = sc; best_idx = (int32_t)i; }
                            }
                        } else {
                            /* 1-gram prefix: e->toks[0] == cur_tok */
                            if (e->len >= 2u && e->toks[0] == cur_tok) {
                                uint64_t sc = e->stamp + (uint64_t)e->hits * 16u;
                                if (sc > best_score) { best_score = sc; best_idx = (int32_t)i; }
                            }
                        }
                    }
                    if (best_idx < 0) break;
                    used[best_idx] = 1u;
                    const NGramEntry *e = &pool.entries[best_idx];
                    if (pass == 0) {
                        set_tree_merge_path(&tree, e->toks + 1, e->len - 1u, k_sweet, max_depth);
                    } else {
                        set_tree_merge_path(&tree, e->toks, e->len, k_sweet, max_depth);
                    }
                }
            }

            if (asi_graph_vm_forward_tree(vm, tree.tokens, tree.parents, tree.n_nodes, pos, logits) != 0) {
                free(logits);
                return -1;
            }
            res->n_sweeps++;
            res->total_raw_tokens += tree.raw_path_tokens;
            res->total_unique_nodes += tree.n_nodes;

            int32_t preds[P3_MAX_K];
            for (uint32_t i = 0; i < tree.n_nodes; ++i) {
                preds[i] = argmax_f32(logits + (size_t)i * V, V);
            }

            /* Harvest Jacobi trajectory n-grams from tree predictions */
            for (uint32_t t = 0; t < tree.n_nodes; ++t) {
                int32_t p = tree.parents[t];
                if (p >= 0) {
                    int32_t seq[P3_NGRAM_LEN];
                    uint32_t slen = 0u;
                    int32_t cur = (int32_t)t;
                    while (cur >= 0 && slen < P3_NGRAM_LEN) {
                        seq[slen++] = preds[cur];
                        cur = tree.parents[cur];
                    }
                    for (uint32_t j = 0; j < slen / 2u; ++j) {
                        int32_t tmp = seq[j]; seq[j] = seq[slen - 1u - j]; seq[slen - 1u - j] = tmp;
                    }
                    if (slen >= 2u) ngram_pool_add(&pool, seq, slen);
                }
            }

            /* Walk longest exact greedy match in tree */
            int32_t win_node = 0;
            uint32_t gen_before = gen_count;
            res->gen_tokens[gen_count++] = tree.tokens[0];
            int32_t next_tok = preds[0];

            while (gen_count < n_gen) {
                int32_t child = -1;
                for (uint32_t c = 1u; c < tree.n_nodes; ++c) {
                    if (tree.parents[c] == win_node && tree.tokens[c] == next_tok) {
                        child = (int32_t)c;
                        break;
                    }
                }
                if (child < 0) break;
                win_node = child;
                res->gen_tokens[gen_count++] = tree.tokens[win_node];
                next_tok = preds[win_node];
            }

            int committed = asi_graph_vm_commit_tree_path(vm, tree.parents, tree.n_nodes, pos, win_node);
            if (committed < 0) {
                free(logits);
                return -1;
            }
            pos += (uint32_t)committed;
            prev_committed = res->gen_tokens[gen_count - 1u];
            cur_tok = next_tok;

            /* Ingest newly committed tokens into n-gram pool */
            uint32_t ingest_start = (gen_before > P3_NGRAM_LEN) ? (gen_before - P3_NGRAM_LEN) : 0u;
            ngram_pool_ingest_seq(&pool, res->gen_tokens + ingest_start, gen_count - ingest_start);

            /* Update Jacobi fallback chain */
            jacobi[0] = cur_tok;
            for (uint32_t i = 1u; i < W; ++i) {
                jacobi[i] = preds[win_node];
            }
        }
    }

    res->gen_s = now_s() - tg0;
    res->accepted_tok_s = (res->gen_s > 0.0) ? ((double)n_gen / res->gen_s) : 0.0;
    res->eff_tok_per_sweep = (res->n_sweeps > 0u) ? ((double)n_gen / (double)res->n_sweeps) : 0.0;
    res->dedup_ratio = (res->total_unique_nodes > 0u)
        ? ((double)res->total_raw_tokens / (double)res->total_unique_nodes) : 1.0;

    res->cold_pct = asi_planner_measure_cold_pagecache(planner);
    AsiPlannerStats pstats;
    asi_planner_get_stats(planner, &pstats);

    uint64_t pass_total_bytes = pstats.quartz_total_bytes - pstats_before.quartz_total_bytes;
    uint64_t pass_pinned_bytes = pstats.quartz_pinned_hit_bytes - pstats_before.quartz_pinned_hit_bytes;
    uint64_t pass_ring_bytes = pstats.quartz_ring_hit_bytes - pstats_before.quartz_ring_hit_bytes;
    uint64_t pass_ssd_bytes = pstats.ssd_bytes_read - pstats_before.ssd_bytes_read;
    uint64_t pass_ssd_ns = pstats.ssd_read_ns - pstats_before.ssd_read_ns;

    res->quartz_byte_hit_pct = (pass_total_bytes > 0)
        ? (100.0 * (double)pass_pinned_bytes / (double)pass_total_bytes) : 0.0;
    res->ring_byte_hit_pct = (pass_total_bytes > 0)
        ? (100.0 * (double)pass_ring_bytes / (double)pass_total_bytes) : 0.0;
    res->ssd_mb = (double)pass_ssd_bytes / (1024.0 * 1024.0);
    res->ssd_mb_s = (pass_ssd_ns > 0)
        ? (((double)pass_ssd_bytes / (1024.0 * 1024.0)) / ((double)pass_ssd_ns * 1e-9)) : 0.0;
    res->vmhwm_mb = peak_rss_mb();
    res->majflt = major_faults();

    if (ref_tokens) {
        for (uint32_t i = 0; i < n_gen; ++i) {
            if (res->gen_tokens[i] != ref_tokens[i]) res->parity_mismatch++;
        }
    }

    free(logits);
    return 0;
}

static const char *DOMAIN_NAMES[3] = { "prose", "code", "json" };
static const char *DOMAIN_PROMPTS[3] = {
    "Write a short technical summary explaining how solid-state drives use parallel flash channels and internal wear leveling to sustain high sequential read throughput over time:\n\nSolid-state drives",
    "```python\ndef binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n",
    "{\n  \"service\": \"asi-inference-engine\",\n  \"version\": \"2.7.0\",\n  \"status\": \"ok\",\n  \"metrics\": {\n    \"throughput_tok_s\": 12.4,\n    \"cache_hit_pct\": 89.2,\n    \"active_nodes\": 8\n  },\n  \"endpoints\": [\n    {\"path\": \"/v1/generate\", \"method\": \"POST\"},\n    {\"path\": \"/v1/health\", \"method\": \""
};

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *model_path = NULL;
    uint64_t ram_budget_mb = 192u;
    uint32_t n_threads = 2u;
    uint32_t max_ctx = 512u;
    uint32_t k_sweet = 16u;
    uint32_t n_gen = 64u;
    int domain_sel = -1; /* -1 = all 3 */
    int method_sel = 0;  /* 0 = all 3 */
    int skip_m2 = 0;
    int cold_start = 0;
    int print_output = 0;
    const char *custom_prompt = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--ram-budget-mb") == 0 && i + 1 < argc) ram_budget_mb = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-sweet") == 0 && i + 1 < argc) k_sweet = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-tokens") == 0 && i + 1 < argc) n_gen = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) custom_prompt = argv[++i];
        else if (strcmp(argv[i], "--skip-m2") == 0) skip_m2 = 1;
        else if (strcmp(argv[i], "--domain") == 0 && i + 1 < argc) {
            const char *d = argv[++i];
            if (strcmp(d, "prose") == 0) domain_sel = 0;
            else if (strcmp(d, "code") == 0) domain_sel = 1;
            else if (strcmp(d, "json") == 0) domain_sel = 2;
        }
        else if (strcmp(argv[i], "--method") == 0 && i + 1 < argc) method_sel = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cold-start") == 0) cold_start = 1;
        else if (strcmp(argv[i], "--print-output") == 0) print_output = 1;
    }

    if (!model_path || k_sweet == 0 || k_sweet > P3_MAX_K || n_gen == 0 || n_gen > P3_MAX_GEN) {
        fprintf(stderr, "Usage: %s --model <file.asi> [--ram-budget-mb M] [--threads 2] [--k-sweet K] [--n-tokens N] [--domain prose|code|json] [--method 0|1|2|3] [--cold-start] [--print-output]\n", argv[0]);
        return 1;
    }

    if (cold_start) drop_page_cache(model_path);

    char err[256] = {0};
    AsiPlanner *planner = asi_planner_create_ex(model_path, ram_budget_mb, max_ctx, k_sweet, n_threads, 0, err, sizeof(err));
    if (!planner) {
        fprintf(stderr, "Planner init failed: %s\n", err[0] ? err : "unknown");
        return 1;
    }

    const AsiV2Cartridge *cart = asi_planner_cartridge(planner);
    const AsiV2SectionEntry *tsec = asi_v2_find_section(cart, ASI_SEC_TOKENIZER);
    if (!tsec) {
        fprintf(stderr, "Tokenizer section missing in cartridge\n");
        asi_planner_free(planner);
        return 1;
    }
    LilaAsiTokenizer *tok = lila_asi_tok_create_from_json((const char *)(cart->base + tsec->offset), (size_t)tsec->size);
    if (!tok) {
        fprintf(stderr, "Failed to create tokenizer\n");
        asi_planner_free(planner);
        return 1;
    }

    int d_start = custom_prompt ? 0 : ((domain_sel < 0) ? 0 : domain_sel);
    int d_end   = custom_prompt ? 0 : ((domain_sel < 0) ? 2 : domain_sel);

    uint32_t total_mismatch = 0;
    for (int d = d_start; d <= d_end; ++d) {
        const char *p_str = custom_prompt ? custom_prompt : DOMAIN_PROMPTS[d];
        const char *d_name = custom_prompt ? "custom" : DOMAIN_NAMES[d];
        int32_t prompt_ids[P3_MAX_PROMPT];
        int32_t np = lila_asi_tok_encode(tok, p_str, strlen(p_str),
                                         LILA_ASI_TOK_ENCODE_RAW, prompt_ids, P3_MAX_PROMPT);
        if (np <= 0) {
            fprintf(stderr, "Tokenize failed for domain %s\n", d_name);
            lila_asi_tok_free(tok);
            asi_planner_free(planner);
            return 1;
        }
        printf("\n=== DOMAIN=%s prompt_tokens=%d n_gen=%u k_sweet=%u ===\n",
               d_name, np, n_gen, k_sweet);

        MethodResult r1, r2, r3;
        int32_t *ref_ptr = NULL;

        if (method_sel == 0 || method_sel == 1) {
            if (run_method(planner, prompt_ids, (uint32_t)np, n_gen, 1u, 1u, k_sweet, NULL, model_path, cold_start, &r1) != 0) {
                fprintf(stderr, "Method 1 failed\n");
                return 1;
            }
            ref_ptr = r1.gen_tokens;
            printf("P3_RESULT domain=%s method=1_B1_baseline k=1 n_gen=%u sweeps=%u "
                   "gen_s=%.4f prefill_s=%.4f acc_tok_s=%.4f eff_tok_sweep=%.4f dedup_ratio=%.4f "
                   "quartz_hit=%.4f%% ring_hit=%.4f%% ssd_mb=%.2f ssd_mb_s=%.1f "
                   "vmhwm_mb=%.1f majflt=%ld cold_pct=%.2f%% parity_mismatch=%u\n",
                   d_name, n_gen, r1.n_sweeps, r1.gen_s, r1.prefill_s,
                   r1.accepted_tok_s, r1.eff_tok_per_sweep, r1.dedup_ratio,
                   r1.quartz_byte_hit_pct, r1.ring_byte_hit_pct, r1.ssd_mb, r1.ssd_mb_s,
                   r1.vmhwm_mb, r1.majflt, r1.cold_pct, r1.parity_mismatch);
            if (print_output) {
                char out_txt[4096];
                int32_t nbytes = lila_asi_tok_decode(tok, r1.gen_tokens, n_gen, out_txt, sizeof(out_txt) - 1);
                out_txt[nbytes >= 0 ? nbytes : 0] = '\0';
                printf("OUTPUT_M1[%s]: %s\n", d_name, out_txt);
            }
        }

        if ((method_sel == 0 && !skip_m2) || method_sel == 2) {
            if (run_method(planner, prompt_ids, (uint32_t)np, n_gen, 2u, k_sweet, k_sweet, ref_ptr, model_path, cold_start, &r2) != 0) {
                fprintf(stderr, "Method 2 failed\n");
                return 1;
            }
            total_mismatch += r2.parity_mismatch;
            double speedup = (method_sel == 0 && r1.accepted_tok_s > 0.0) ? (r2.accepted_tok_s / r1.accepted_tok_s) : 0.0;
            printf("P3_RESULT domain=%s method=2_Jacobi_W8 k=%u n_gen=%u sweeps=%u "
                   "gen_s=%.4f prefill_s=%.4f acc_tok_s=%.4f speedup=%.3fx eff_tok_sweep=%.4f dedup_ratio=%.4f "
                   "quartz_hit=%.4f%% ring_hit=%.4f%% ssd_mb=%.2f ssd_mb_s=%.1f "
                   "vmhwm_mb=%.1f majflt=%ld cold_pct=%.2f%% parity_mismatch=%u\n",
                   d_name, r2.k_sweet, n_gen, r2.n_sweeps, r2.gen_s, r2.prefill_s,
                   r2.accepted_tok_s, speedup, r2.eff_tok_per_sweep, r2.dedup_ratio,
                   r2.quartz_byte_hit_pct, r2.ring_byte_hit_pct, r2.ssd_mb, r2.ssd_mb_s,
                   r2.vmhwm_mb, r2.majflt, r2.cold_pct, r2.parity_mismatch);
        }

        if (method_sel == 0 || method_sel == 3) {
            if (run_method(planner, prompt_ids, (uint32_t)np, n_gen, 3u, k_sweet, k_sweet, ref_ptr, model_path, cold_start, &r3) != 0) {
                fprintf(stderr, "Method 3 failed\n");
                return 1;
            }
            total_mismatch += r3.parity_mismatch;
            double speedup = (method_sel == 0 && r1.accepted_tok_s > 0.0) ? (r3.accepted_tok_s / r1.accepted_tok_s) : 0.0;
            printf("P3_RESULT domain=%s method=3_SetTree k=%u n_gen=%u sweeps=%u "
                   "gen_s=%.4f prefill_s=%.4f acc_tok_s=%.4f speedup=%.3fx eff_tok_sweep=%.4f dedup_ratio=%.4f "
                   "raw_toks=%llu uniq_nodes=%llu "
                   "quartz_hit=%.4f%% ring_hit=%.4f%% ssd_mb=%.2f ssd_mb_s=%.1f "
                   "vmhwm_mb=%.1f majflt=%ld cold_pct=%.2f%% parity_mismatch=%u\n",
                   d_name, r3.k_sweet, n_gen, r3.n_sweeps, r3.gen_s, r3.prefill_s,
                   r3.accepted_tok_s, speedup, r3.eff_tok_per_sweep, r3.dedup_ratio,
                   (unsigned long long)r3.total_raw_tokens, (unsigned long long)r3.total_unique_nodes,
                   r3.quartz_byte_hit_pct, r3.ring_byte_hit_pct, r3.ssd_mb, r3.ssd_mb_s,
                   r3.vmhwm_mb, r3.majflt, r3.cold_pct, r3.parity_mismatch);
            if (print_output) {
                char out_txt[4096];
                int32_t nbytes = lila_asi_tok_decode(tok, r3.gen_tokens, n_gen, out_txt, sizeof(out_txt) - 1);
                out_txt[nbytes >= 0 ? nbytes : 0] = '\0';
                printf("OUTPUT_M3[%s]: %s\n", d_name, out_txt);
            }
        }
    }

    lila_asi_tok_free(tok);
    asi_planner_free(planner);
    return (total_mismatch == 0) ? 0 : 2;
}
