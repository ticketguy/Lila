#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "asi_control.h"
#include "asi_telemetry.h"
#include "lila_asi.h"
#include "asi_state_centric.h"
#include "asi_planner.h"
#include "asi_graph_vm.h"
#include "asi_platform.h"

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CTRL_MAX_ROOTS 16u

struct AsiControlEngine {
    char               allowed_roots[CTRL_MAX_ROOTS][PATH_MAX];
    uint32_t           n_roots;
    uint32_t           default_max_ctx;
    uint32_t           default_n_threads;

    AsiTelBus         *tel_bus;
    LilaAsiModel      *model;
    LilaAsiTokenizer  *tok;
    LilaAsiSession    *sess;
    AsiV2ModelConfig   cfg;
    char               model_path[PATH_MAX];

    float             *logits;
    uint32_t           pos;
    uint64_t           rng_state;

    AsiPlanner        *planner;

    _Atomic int        cancel_flag;
    _Atomic int        shutdown_flag;
};

/* Minimal safe JSON field extractors (no arbitrary eval/exec) */
static const char *skip_ws(const char *p)
{
    while (p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *find_json_key(const char *json, const char *key)
{
    if (!json || !key) return NULL;
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        const char *after = skip_ws(p + strlen(pat));
        if (*after == ':') return skip_ws(after + 1);
        p += strlen(pat);
    }
    return NULL;
}

static int json_get_str(const char *json, const char *key, char *out, size_t cap)
{
    if (!out || cap == 0u) return -1;
    out[0] = '\0';
    const char *v = find_json_key(json, key);
    if (!v || *v != '"') return -1;
    v++;
    size_t i = 0u;
    while (*v && *v != '"' && i + 1u < cap) {
        if (*v == '\\' && v[1]) {
            v++;
            if (*v == 'n') out[i++] = '\n';
            else if (*v == 'r') out[i++] = '\r';
            else if (*v == 't') out[i++] = '\t';
            else out[i++] = *v;
        } else {
            out[i++] = *v;
        }
        v++;
    }
    out[i] = '\0';
    return (*v == '"') ? 0 : -1;
}

static int json_get_i64(const char *json, const char *key, int64_t *out)
{
    const char *v = find_json_key(json, key);
    if (!v) return -1;
    if (*v != '-' && !isdigit((unsigned char)*v)) return -1;
    char *end = NULL;
    long long val = strtoll(v, &end, 10);
    if (end == v) return -1;
    *out = (int64_t)val;
    return 0;
}

static int json_get_f64(const char *json, const char *key, double *out)
{
    const char *v = find_json_key(json, key);
    if (!v) return -1;
    if (*v != '-' && *v != '+' && !isdigit((unsigned char)*v)) return -1;
    char *end = NULL;
    double val = strtod(v, &end);
    if (end == v || !isfinite(val)) return -1;
    *out = val;
    return 0;
}

static void json_escape_append(char *dst, size_t cap, size_t *pos, const char *s)
{
    if (*pos + 2u >= cap) return;
    dst[(*pos)++] = '"';
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p && *pos + 8u < cap; ++p) {
            unsigned char c = *p;
            if (c == '"' || c == '\\') {
                dst[(*pos)++] = '\\'; dst[(*pos)++] = (char)c;
            } else if (c == '\n') {
                dst[(*pos)++] = '\\'; dst[(*pos)++] = 'n';
            } else if (c == '\r') {
                dst[(*pos)++] = '\\'; dst[(*pos)++] = 'r';
            } else if (c == '\t') {
                dst[(*pos)++] = '\\'; dst[(*pos)++] = 't';
            } else if (c < 0x20u) {
                int n = snprintf(dst + *pos, cap - *pos, "\\u%04x", (unsigned)c);
                if (n > 0) *pos += (size_t)n;
            } else {
                dst[(*pos)++] = (char)c;
            }
        }
    }
    if (*pos < cap) dst[(*pos)++] = '"';
    if (*pos < cap) dst[*pos] = '\0';
}

static int ctrl_err(char *resp, size_t cap, const char *id, const char *code, const char *msg)
{
    size_t pos = 0u;
    int n = snprintf(resp, cap, "{\"ok\":false,\"id\":");
    pos = (n > 0) ? (size_t)n : 0u;
    json_escape_append(resp, cap, &pos, id ? id : "");
    n = snprintf(resp + pos, (pos < cap) ? cap - pos : 0u, ",\"error\":");
    if (n > 0) pos += (size_t)n;
    json_escape_append(resp, cap, &pos, code);
    n = snprintf(resp + pos, (pos < cap) ? cap - pos : 0u, ",\"message\":");
    if (n > 0) pos += (size_t)n;
    json_escape_append(resp, cap, &pos, msg);
    snprintf(resp + pos, (pos < cap) ? cap - pos : 0u, "}\n");
    return -1;
}

static int validate_model_path(const AsiControlEngine *eng, const char *in_path, char *resolved_out)
{
    if (!in_path || !in_path[0]) return -1;
    if (strstr(in_path, "..") != NULL) return -1;
    size_t len = strlen(in_path);
    if (len < 4u || strcmp(in_path + len - 4u, ".asi") != 0) return -1;

    char canon[PATH_MAX];
    if (!realpath(in_path, canon)) return -1;
    if (eng->n_roots == 0u) {
        snprintf(resolved_out, PATH_MAX, "%s", canon);
        return 0;
    }
    for (uint32_t i = 0; i < eng->n_roots; ++i) {
        size_t rlen = strlen(eng->allowed_roots[i]);
        if (strncmp(canon, eng->allowed_roots[i], rlen) == 0 &&
            (canon[rlen] == '/' || canon[rlen] == '\0')) {
            snprintf(resolved_out, PATH_MAX, "%s", canon);
            return 0;
        }
    }
    return -1;
}

static void ctrl_unload_model_internal(AsiControlEngine *eng)
{
    if (eng->sess) {
        lila_asi_session_free(eng->sess);
        eng->sess = NULL;
    }
    if (eng->tok) {
        lila_asi_tok_free(eng->tok);
        eng->tok = NULL;
    }
    if (eng->model) {
        lila_asi_close(eng->model);
        eng->model = NULL;
    }
    free(eng->logits);
    eng->logits = NULL;
    eng->pos = 0u;
    eng->model_path[0] = '\0';
}

AsiControlEngine *asi_ctrl_create(const AsiControlConfig *cfg)
{
    AsiControlEngine *eng = (AsiControlEngine *)calloc(1, sizeof(AsiControlEngine));
    if (!eng) return NULL;
    eng->default_max_ctx = (cfg && cfg->default_max_ctx >= 32u) ? cfg->default_max_ctx : 2048u;
    eng->default_n_threads = (cfg && cfg->default_n_threads >= 1u) ? cfg->default_n_threads : 2u;
    eng->rng_state = 42ULL;
    atomic_init(&eng->cancel_flag, 0);
    atomic_init(&eng->shutdown_flag, 0);

    if (cfg && cfg->allowed_model_roots && cfg->n_model_roots > 0u) {
        uint32_t n = (cfg->n_model_roots < CTRL_MAX_ROOTS) ? cfg->n_model_roots : CTRL_MAX_ROOTS;
        for (uint32_t i = 0; i < n; ++i) {
            if (!cfg->allowed_model_roots[i]) continue;
            char canon[PATH_MAX];
            if (realpath(cfg->allowed_model_roots[i], canon)) {
                snprintf(eng->allowed_roots[eng->n_roots++], PATH_MAX, "%s", canon);
            }
        }
    }
    return eng;
}

void asi_ctrl_destroy(AsiControlEngine *eng)
{
    if (!eng) return;
    if (eng->planner) {
        asi_planner_free(eng->planner);
        eng->planner = NULL;
    }
    ctrl_unload_model_internal(eng);
    free(eng);
}

void asi_ctrl_set_telemetry_bus(AsiControlEngine *eng, AsiTelBus *bus)
{
    if (!eng) return;
    eng->tel_bus = bus;
    if (eng->sess) lila_asi_session_set_telemetry(eng->sess, bus);
    if (eng->planner) asi_planner_set_telemetry(eng->planner, bus, 100u);
}

void asi_ctrl_request_cancel(AsiControlEngine *eng)
{
    if (eng) atomic_store_explicit(&eng->cancel_flag, 1, memory_order_relaxed);
}

int asi_ctrl_should_shutdown(const AsiControlEngine *eng)
{
    return eng ? atomic_load_explicit(&((AsiControlEngine *)eng)->shutdown_flag, memory_order_relaxed) : 0;
}

static void emit_sample_event(AsiControlEngine *eng, int32_t token_id, int32_t step_idx,
                              float temp, uint32_t top_k, float top_p, const AsiSampleStats *ss)
{
    if (!asi_tel_wants(eng->tel_bus, ASI_TEL_CAT_SAMPLE) || !ss) return;
    AsiTelEvent sev;
    memset(&sev, 0, sizeof(sev));
    sev.session_id = 1u;
    sev.token_idx = step_idx;
    sev.layer_idx = -1;
    sev.event_type = ASI_TEL_EVT_SAMPLE_STEP;
    sev.category = ASI_TEL_CAT_SAMPLE;
    sev.level = ASI_TEL_LIGHT;
    sev.provenance = ASI_SIG_MEASURED;
    sev.data.sample.token_id = token_id;
    sev.data.sample.temperature = temp;
    sev.data.sample.top_k = top_k;
    sev.data.sample.top_p = top_p;
    sev.data.sample.top1_logit = ss->top1_logit;
    sev.data.sample.top2_logit = ss->top2_logit;
    sev.data.sample.margin = ss->margin;
    sev.data.sample.top1_logprob = ss->top1_logprob;
    sev.data.sample.entropy_nats = ss->entropy;
    sev.data.sample.n_finite = ss->n_finite;
    if (eng->tok) {
        lila_asi_tok_decode(eng->tok, &token_id, 1u,
                            sev.data.sample.token_text, sizeof(sev.data.sample.token_text));
    }
    asi_tel_emit(eng->tel_bus, &sev);
}

static void emit_memory_event(AsiControlEngine *eng)
{
    if (!asi_tel_wants(eng->tel_bus, ASI_TEL_CAT_MEMORY)) return;
    AsiTelEvent mev;
    memset(&mev, 0, sizeof(mev));
    mev.session_id = 1u;
    mev.token_idx = -1;
    mev.layer_idx = -1;
    mev.event_type = ASI_TEL_EVT_MEMORY_SAMPLE;
    mev.category = ASI_TEL_CAT_MEMORY;
    mev.level = ASI_TEL_LIGHT;
    mev.provenance = ASI_SIG_MEASURED;
    asi_tel_sample_os_memory(&mev.data.memory);
    asi_tel_emit(eng->tel_bus, &mev);
}

static void find_default_model_in_roots(const AsiControlEngine *eng, const char *filename, char *out, size_t cap)
{
    out[0] = '\0';
    for (uint32_t i = 0; i < eng->n_roots; ++i) {
        char cand[PATH_MAX];
        snprintf(cand, sizeof(cand), "%s/%s", eng->allowed_roots[i], filename);
        FILE *f = fopen(cand, "rb");
        if (f) {
            fclose(f);
            snprintf(out, cap, "%s", cand);
            return;
        }
    }
    snprintf(out, cap, "%s", filename);
}

static int asi_ctrl_exec_json_inner(AsiControlEngine *eng, const char *req_json, char *resp_buf, size_t resp_cap)
{
    if (!eng || !req_json || !resp_buf || resp_cap < 128u) return -1;

    char id[64] = "";
    char cmd[64] = "";
    if (json_get_str(req_json, "request_id", id, sizeof(id)) != 0) {
        json_get_str(req_json, "id", id, sizeof(id));
    }
    if (json_get_str(req_json, "cmd", cmd, sizeof(cmd)) != 0 || !cmd[0]) {
        return ctrl_err(resp_buf, resp_cap, id, "invalid_request", "missing string field 'cmd'");
    }

    if (strcmp(cmd, "ping") == 0) {
        snprintf(resp_buf, resp_cap,
                 "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"ping\",\"abi_version\":%u,\"tel_abi_version\":%u}\n",
                 id, ASI_CONTROL_ABI_VERSION, ASI_TELEMETRY_ABI_VERSION);
        return 0;
    }

    if (strcmp(cmd, "get_capabilities") == 0) {
        AsiTelCapabilities caps;
        asi_tel_query_capabilities(&caps);
        snprintf(resp_buf, resp_cap,
                 "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"get_capabilities\","
                 "\"n_cpus\":%u,\"mem_total_bytes\":%llu,\"mem_avail_bytes\":%llu,"
                 "\"perf_event_paranoid\":%d,\"hw_pmu_available\":%u,"
                 "\"has_avx2\":%u,\"has_fma\":%u,\"has_f16c\":%u}\n",
                 id, caps.n_cpus_online,
                 (unsigned long long)caps.host_mem_total_bytes,
                 (unsigned long long)caps.host_mem_avail_bytes,
                 caps.perf_event_paranoid, caps.hw_pmu_available,
                 caps.has_avx2, caps.has_fma, caps.has_f16c);
        return 0;
    }

    if (strcmp(cmd, "load_model") == 0) {
        char raw_path[PATH_MAX], canon[PATH_MAX], err[256] = {0};
        if (json_get_str(req_json, "path", raw_path, sizeof(raw_path)) != 0)
            return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "missing 'path'");
        if (validate_model_path(eng, raw_path, canon) != 0)
            return ctrl_err(resp_buf, resp_cap, id, "forbidden_path", "path rejected by model-root policy");

        ctrl_unload_model_internal(eng);
        eng->model = lila_asi_open(canon, err, sizeof(err));
        if (!eng->model)
            return ctrl_err(resp_buf, resp_cap, id, "load_failed", err[0] ? err : "lila_asi_open failed");
        lila_asi_model_info(eng->model, &eng->cfg);
        eng->tok = lila_asi_tok_create(eng->model);
        eng->logits = (float *)malloc((size_t)eng->cfg.vocab_size * sizeof(float));
        snprintf(eng->model_path, sizeof(eng->model_path), "%s", canon);
        snprintf(resp_buf, resp_cap,
                 "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"load_model\",\"n_layers\":%u,"
                 "\"hidden_size\":%u,\"vocab_size\":%u,\"arch_id\":%u}\n",
                 id, eng->cfg.n_layers, eng->cfg.hidden_size, eng->cfg.vocab_size, eng->cfg.arch_id);
        return 0;
    }

    if (strcmp(cmd, "unload_model") == 0) {
        ctrl_unload_model_internal(eng);
        snprintf(resp_buf, resp_cap, "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"unload_model\"}\n", id);
        return 0;
    }

    if (strcmp(cmd, "inspect_tensors") == 0) {
        if (!eng->model) return ctrl_err(resp_buf, resp_cap, id, "no_model", "no model loaded");
        int64_t offset = 0, limit = 32;
        json_get_i64(req_json, "offset", &offset);
        json_get_i64(req_json, "limit", &limit);
        if (offset < 0 || limit < 1 || limit > 64)
            return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "offset>=0 and 1<=limit<=64 required");

        uint32_t total = 0u;
        lila_asi_model_inspect_tensors(eng->model, NULL, 0u, &total);
        AsiTelTensorInfo *all = (AsiTelTensorInfo *)calloc(total ? total : 1u, sizeof(AsiTelTensorInfo));
        lila_asi_model_inspect_tensors(eng->model, all, total, &total);

        size_t pos = 0u;
        int n = snprintf(resp_buf, resp_cap,
                         "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"inspect_tensors\",\"total\":%u,\"tensors\":[",
                         id, total);
        pos = (n > 0) ? (size_t)n : 0u;
        uint32_t end = (uint32_t)offset + (uint32_t)limit;
        if (end > total) end = total;
        int first = 1;
        for (uint32_t i = (uint32_t)offset; i < end && pos + 256u < resp_cap; ++i) {
            n = snprintf(resp_buf + pos, resp_cap - pos,
                         "%s{\"idx\":%u,\"name\":\"%s\",\"quant\":%u,\"layout\":%u,"
                         "\"shape\":[%llu,%llu],\"bytes\":%llu}",
                         first ? "" : ",", all[i].index, all[i].name, all[i].quant_type,
                         all[i].layout_flags, (unsigned long long)all[i].shape[0],
                         (unsigned long long)all[i].shape[1], (unsigned long long)all[i].data_size);
            if (n > 0) pos += (size_t)n;
            first = 0;
        }
        snprintf(resp_buf + pos, (pos < resp_cap) ? resp_cap - pos : 0u, "]}\n");
        free(all);
        return 0;
    }

    if (strcmp(cmd, "inspect_kernels") == 0) {
        if (!eng->sess) return ctrl_err(resp_buf, resp_cap, id, "no_session", "no active session");
        AsiTelKernelInfo ki;
        lila_asi_session_inspect_kernels(eng->sess, &ki);
        snprintf(resp_buf, resp_cap,
                 "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"inspect_kernels\",\"arch\":\"%s\","
                 "\"lmhead_mode\":\"%s\",\"lmhead_k\":%u,\"n_threads\":%u,\"avx2_fma_f16c\":%u,"
                 "\"blis_prefill\":%u,\"chunkwy\":%u,\"speculative\":%u,\"ffn_sparse_keep\":%.3f}\n",
                 id, ki.arch_name, ki.lmhead_mode, ki.lmhead_k, ki.n_threads, ki.avx2_fma_f16c,
                 ki.blis_prefill, ki.chunkwy_enabled, ki.speculative, ki.ffn_sparse_keep);
        return 0;
    }

    if (strcmp(cmd, "create_session") == 0) {
        if (!eng->model) return ctrl_err(resp_buf, resp_cap, id, "no_model", "load_model first");
        int64_t max_ctx = eng->default_max_ctx, n_threads = eng->default_n_threads;
        json_get_i64(req_json, "max_ctx", &max_ctx);
        json_get_i64(req_json, "n_threads", &n_threads);
        if (max_ctx < 32 || max_ctx > 32768 || n_threads < 1 || n_threads > 64)
            return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "max_ctx [32..32768], n_threads [1..64]");
        if (eng->sess) {
            lila_asi_session_free(eng->sess);
            eng->sess = NULL;
        }
        char err[256] = {0};
        eng->sess = lila_asi_session_create(eng->model, (uint32_t)max_ctx, (uint32_t)n_threads, err, sizeof(err));
        if (!eng->sess)
            return ctrl_err(resp_buf, resp_cap, id, "session_failed", err[0] ? err : "create failed");
        eng->pos = 0u;
        if (eng->tel_bus) lila_asi_session_set_telemetry(eng->sess, eng->tel_bus);
        snprintf(resp_buf, resp_cap,
                 "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"create_session\",\"max_ctx\":%lld,\"n_threads\":%lld}\n",
                 id, (long long)max_ctx, (long long)n_threads);
        return 0;
    }

    if (strcmp(cmd, "reset_session") == 0) {
        if (!eng->sess) return ctrl_err(resp_buf, resp_cap, id, "no_session", "no active session");
        lila_asi_session_reset(eng->sess);
        eng->pos = 0u;
        snprintf(resp_buf, resp_cap, "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"reset_session\"}\n", id);
        return 0;
    }

    if (strcmp(cmd, "destroy_session") == 0) {
        if (eng->sess) {
            lila_asi_session_free(eng->sess);
            eng->sess = NULL;
        }
        eng->pos = 0u;
        snprintf(resp_buf, resp_cap, "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"destroy_session\"}\n", id);
        return 0;
    }

    if (strcmp(cmd, "configure_telemetry") == 0) {
        if (!eng->tel_bus) return ctrl_err(resp_buf, resp_cap, id, "no_bus", "telemetry bus not attached");
        char lvl_s[32] = "";
        int64_t lvl_i = -1, mask_i = 0;
        AsiTelLevel lvl = (AsiTelLevel)eng->tel_bus->level;
        if (json_get_str(req_json, "level", lvl_s, sizeof(lvl_s)) == 0) {
            if (strcmp(lvl_s, "OFF") == 0) lvl = ASI_TEL_OFF;
            else if (strcmp(lvl_s, "LIGHT") == 0) lvl = ASI_TEL_LIGHT;
            else if (strcmp(lvl_s, "DETAILED") == 0) lvl = ASI_TEL_DETAILED;
            else if (strcmp(lvl_s, "DIAGNOSTIC") == 0) lvl = ASI_TEL_DIAGNOSTIC;
            else return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "unknown telemetry level");
        } else if (json_get_i64(req_json, "level", &lvl_i) == 0) {
            if (lvl_i < 0 || lvl_i > 3)
                return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "level must be 0..3");
            lvl = (AsiTelLevel)lvl_i;
        }
        uint64_t mask = (json_get_i64(req_json, "mask", &mask_i) == 0 && mask_i >= 0)
            ? (uint64_t)mask_i : asi_tel_default_mask_for_level(lvl);
        asi_tel_bus_configure(eng->tel_bus, lvl, mask);
        snprintf(resp_buf, resp_cap,
                 "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"configure_telemetry\",\"level\":\"%s\",\"mask\":%llu}\n",
                 id, asi_tel_level_name((uint32_t)lvl), (unsigned long long)eng->tel_bus->mask);
        return 0;
    }

    if (strcmp(cmd, "configure_runtime") == 0) {
        char mode[32] = "";
        int64_t spec = -1, draft_len = -1;
        if (json_get_str(req_json, "mode", mode, sizeof(mode)) == 0) {
            if (strcmp(mode, "fast") != 0 && strcmp(mode, "balanced") != 0 && strcmp(mode, "exact") != 0)
                return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "mode must be fast|balanced|exact");
            setenv("LILA_ASI_MODE", mode, 1);
        }
        if (json_get_i64(req_json, "speculative", &spec) == 0) {
            if (spec != 0 && spec != 1)
                return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "speculative must be 0|1");
            setenv("LILA_ASI_SPECULATIVE", spec ? "1" : "0", 1);
        }
        if (json_get_i64(req_json, "spec_draft_len", &draft_len) == 0) {
            if (draft_len < 1 || draft_len > 3)
                return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "spec_draft_len must be 1..3");
            char buf[8];
            snprintf(buf, sizeof(buf), "%lld", (long long)draft_len);
            setenv("LILA_ASI_SPEC_DRAFT_LEN", buf, 1);
        }
        snprintf(resp_buf, resp_cap,
                 "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"configure_runtime\",\"note\":\"applies to next create_session\"}\n",
                 id);
        return 0;
    }

    if (strcmp(cmd, "tokenize") == 0) {
        if (!eng->tok) return ctrl_err(resp_buf, resp_cap, id, "no_model", "no model/tokenizer loaded");
        char text[2048];
        if (json_get_str(req_json, "text", text, sizeof(text)) != 0)
            return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "missing 'text'");
        int32_t ids[512];
        int32_t nt = lila_asi_tok_encode(eng->tok, text, strlen(text), LILA_ASI_TOK_ENCODE_SPECIALS, ids, 512);
        size_t pos = 0u;
        int n = snprintf(resp_buf, resp_cap, "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"tokenize\",\"n_tokens\":%d,\"ids\":[", id, nt);
        pos = (n > 0) ? (size_t)n : 0u;
        for (int i = 0; i < nt && pos + 16u < resp_cap; ++i) {
            n = snprintf(resp_buf + pos, resp_cap - pos, "%s%d", (i ? "," : ""), ids[i]);
            if (n > 0) pos += (size_t)n;
        }
        snprintf(resp_buf + pos, (pos < resp_cap) ? resp_cap - pos : 0u, "]}\n");
        return 0;
    }

    if (strcmp(cmd, "generate") == 0) {
        if (!eng->sess || !eng->tok || !eng->logits)
            return ctrl_err(resp_buf, resp_cap, id, "no_session", "load_model and create_session first");
        char prompt[2048];
        if (json_get_str(req_json, "prompt", prompt, sizeof(prompt)) != 0)
            return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "missing 'prompt'");
        int64_t max_tokens = 32, top_k = 40, seed = 42;
        double temp = 0.0, top_p = 0.95;
        json_get_i64(req_json, "max_tokens", &max_tokens);
        json_get_i64(req_json, "top_k", &top_k);
        json_get_i64(req_json, "seed", &seed);
        json_get_f64(req_json, "temperature", &temp);
        json_get_f64(req_json, "top_p", &top_p);
        if (max_tokens < 1 || max_tokens > 4096 || temp < 0.0 || temp > 5.0 ||
            top_k < 0 || top_p <= 0.0 || top_p > 1.0)
            return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "generation parameter out of range");

        atomic_store_explicit(&eng->cancel_flag, 0, memory_order_relaxed);
        eng->rng_state = (uint64_t)(seed ? seed : 42);

        int32_t p_ids[512];
        int32_t np = lila_asi_tok_encode(eng->tok, prompt, strlen(prompt),
                                         LILA_ASI_TOK_ENCODE_SPECIALS, p_ids, 512);
        if (np <= 0) return ctrl_err(resp_buf, resp_cap, id, "tokenize_failed", "empty prompt tokens");

        uint64_t t_start = asi_monotonic_ns();
        if (lila_asi_eval_batch(eng->sess, p_ids, (uint32_t)np, eng->pos, eng->logits) != 0)
            return ctrl_err(resp_buf, resp_cap, id, "eval_failed", "prefill failed");
        eng->pos += (uint32_t)np;
        uint64_t ttft_ns = asi_monotonic_ns() - t_start;

        char out_text[4096] = {0};
        size_t out_len = 0u;
        int32_t eos_id = lila_asi_tok_eos_id(eng->tok);
        uint32_t gen_n = 0u;
        int cancelled = 0;

        for (int64_t step = 0; step < max_tokens; ++step) {
            if (atomic_load_explicit(&eng->cancel_flag, memory_order_relaxed)) {
                cancelled = 1;
                break;
            }
            AsiSampleStats ss;
            int32_t tok_id = lila_asi_sample_ex(eng->logits, eng->cfg.vocab_size,
                                                (float)temp, (uint32_t)top_k, (float)top_p,
                                                &eng->rng_state, &ss);
            emit_sample_event(eng, tok_id, (int32_t)step, (float)temp, (uint32_t)top_k, (float)top_p, &ss);
            gen_n++;
            char piece[64] = {0};
            int32_t plen = lila_asi_tok_decode(eng->tok, &tok_id, 1u, piece, sizeof(piece));
            if (plen > 0 && out_len + (size_t)plen + 1u < sizeof(out_text)) {
                memcpy(out_text + out_len, piece, (size_t)plen);
                out_len += (size_t)plen;
                out_text[out_len] = '\0';
            }
            if (tok_id == eos_id || step + 1 >= max_tokens) break;
            if (lila_asi_eval_token(eng->sess, tok_id, eng->pos++, eng->logits) != 0) break;
        }
        emit_memory_event(eng);
        uint64_t total_ns = asi_monotonic_ns() - t_start;

        size_t pos = 0u;
        int n = snprintf(resp_buf, resp_cap,
                         "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"generate\",\"prompt_tokens\":%d,"
                         "\"generated_tokens\":%u,\"cancelled\":%d,\"ttft_ms\":%.3f,"
                         "\"total_ms\":%.3f,\"text\":",
                         id, np, gen_n, cancelled, (double)ttft_ns * 1e-6, (double)total_ns * 1e-6);
        pos = (n > 0) ? (size_t)n : 0u;
        json_escape_append(resp_buf, resp_cap, &pos, out_text);
        snprintf(resp_buf + pos, (pos < resp_cap) ? resp_cap - pos : 0u, "}\n");
        return 0;
    }

    if (strcmp(cmd, "cancel") == 0) {
        asi_ctrl_request_cancel(eng);
        snprintf(resp_buf, resp_cap, "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"cancel\"}\n", id);
        return 0;
    }

    if (strcmp(cmd, "anchor_fork") == 0) {
        if (!eng->sess) return ctrl_err(resp_buf, resp_cap, id, "no_session", "no active session");
        char label[32] = "cp";
        json_get_str(req_json, "label", label, sizeof(label));
        uint32_t cp_id = 0u;
        if (lila_asi_cp_fork(eng->sess, eng->pos, eng->rng_state, label, &cp_id) != 0)
            return ctrl_err(resp_buf, resp_cap, id, "anchor_failed", "cp_fork failed");
        snprintf(resp_buf, resp_cap,
                 "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"anchor_fork\",\"cp_id\":%u,\"n_tokens\":%u}\n",
                 id, cp_id, eng->pos);
        return 0;
    }

    if (strcmp(cmd, "anchor_restore") == 0) {
        if (!eng->sess) return ctrl_err(resp_buf, resp_cap, id, "no_session", "no active session");
        int64_t cp_id = 0;
        if (json_get_i64(req_json, "cp_id", &cp_id) != 0 || cp_id <= 0)
            return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "positive cp_id required");
        uint32_t nt = 0u;
        uint64_t rng = 0ULL;
        if (lila_asi_cp_restore(eng->sess, (uint32_t)cp_id, &nt, &rng) != 0)
            return ctrl_err(resp_buf, resp_cap, id, "anchor_failed", "cp_restore failed");
        eng->pos = nt;
        eng->rng_state = rng;
        snprintf(resp_buf, resp_cap,
                 "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"anchor_restore\",\"cp_id\":%lld,\"n_tokens\":%u}\n",
                 id, (long long)cp_id, nt);
        return 0;
    }

    if (strcmp(cmd, "anchor_commit") == 0) {
        if (!eng->sess) return ctrl_err(resp_buf, resp_cap, id, "no_session", "no active session");
        int64_t cp_id = 0;
        if (json_get_i64(req_json, "cp_id", &cp_id) != 0 || cp_id <= 0)
            return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "positive cp_id required");
        if (lila_asi_cp_commit(eng->sess, (uint32_t)cp_id) != 0)
            return ctrl_err(resp_buf, resp_cap, id, "anchor_failed", "cp_commit failed");
        snprintf(resp_buf, resp_cap, "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"anchor_commit\",\"cp_id\":%lld}\n", id, (long long)cp_id);
        return 0;
    }

    if (strcmp(cmd, "anchor_abandon") == 0) {
        if (!eng->sess) return ctrl_err(resp_buf, resp_cap, id, "no_session", "no active session");
        int64_t cp_id = 0;
        if (json_get_i64(req_json, "cp_id", &cp_id) != 0 || cp_id <= 0)
            return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "positive cp_id required");
        if (lila_asi_cp_abandon(eng->sess, (uint32_t)cp_id) != 0)
            return ctrl_err(resp_buf, resp_cap, id, "anchor_failed", "cp_abandon failed");
        snprintf(resp_buf, resp_cap, "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"anchor_abandon\",\"cp_id\":%lld}\n", id, (long long)cp_id);
        return 0;
    }

    if (strcmp(cmd, "anchor_stats") == 0) {
        if (!eng->sess) return ctrl_err(resp_buf, resp_cap, id, "no_session", "no active session");
        AsiCowStats cow;
        AsiBranchProvenance prov;
        memset(&cow, 0, sizeof(cow));
        memset(&prov, 0, sizeof(prov));
        lila_asi_cp_cow_stats(eng->sess, &cow);
        lila_asi_session_get_provenance(eng->sess, &prov);
        snprintf(resp_buf, resp_cap,
                 "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"anchor_stats\","
                 "\"live_slots\":%u,\"max_slots\":%u,\"physical_kv_pages\":%u,"
                 "\"logical_kv_pages\":%u,\"shared_kv_pages\":%u,"
                 "\"cow_reuses\":%llu,\"cow_allocs\":%llu,\"branch_id\":%u,\"branch_status\":%u}\n",
                 id, cow.live_slots, cow.max_slots, cow.physical_kv_pages,
                 cow.logical_kv_pages, cow.shared_kv_pages,
                 (unsigned long long)cow.cow_reuses, (unsigned long long)cow.cow_allocs,
                 prov.branch_id, prov.status);
        return 0;
    }

    if (strcmp(cmd, "load_vm_planner") == 0) {
        char raw_path[PATH_MAX], canon[PATH_MAX], err[256] = {0};
        if (json_get_str(req_json, "path", raw_path, sizeof(raw_path)) != 0)
            return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "missing 'path'");
        if (validate_model_path(eng, raw_path, canon) != 0)
            return ctrl_err(resp_buf, resp_cap, id, "forbidden_path", "path rejected by model-root policy");
        int64_t ram_mb = 0, max_ctx = 256, n_threads = 2, mmap_stream = 0;
        json_get_i64(req_json, "ram_budget_mb", &ram_mb);
        json_get_i64(req_json, "max_ctx", &max_ctx);
        json_get_i64(req_json, "n_threads", &n_threads);
        json_get_i64(req_json, "mmap_stream", &mmap_stream);
        if (ram_mb < 0 || ram_mb > 131072 || max_ctx < 16 || max_ctx > 32768 || n_threads < 1 || n_threads > 64)
            return ctrl_err(resp_buf, resp_cap, id, "invalid_args", "planner args out of range");

        if (eng->planner) {
            asi_planner_free(eng->planner);
            eng->planner = NULL;
        }
        eng->planner = asi_planner_create_ex(canon, (uint64_t)ram_mb, (uint32_t)max_ctx, 0u,
                                             (uint32_t)n_threads, (int)mmap_stream, err, sizeof(err));
        if (!eng->planner)
            return ctrl_err(resp_buf, resp_cap, id, "planner_failed", err[0] ? err : "planner init failed");
        if (eng->tel_bus) asi_planner_set_telemetry(eng->planner, eng->tel_bus, 100u);
        AsiPlannerStats ps;
        asi_planner_get_stats(eng->planner, &ps);
        snprintf(resp_buf, resp_cap,
                 "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"load_vm_planner\",\"mode\":%d,"
                 "\"quartz_pinned_bytes\":%llu,\"wafer_ring_bytes\":%llu,\"o_direct_active\":%u}\n",
                 id, (int)ps.mode, (unsigned long long)ps.quartz_pinned_bytes,
                 (unsigned long long)ps.wafer_ring_bytes, ps.o_direct_active);
        return 0;
    }

    if (strcmp(cmd, "planner_stats") == 0) {
        if (!eng->planner) return ctrl_err(resp_buf, resp_cap, id, "no_planner", "no VM planner loaded");
        int64_t mincore = 0;
        json_get_i64(req_json, "measure_mincore", &mincore);
        if (mincore) asi_planner_measure_cold_pagecache(eng->planner);
        AsiPlannerStats ps;
        asi_planner_get_stats(eng->planner, &ps);
        snprintf(resp_buf, resp_cap,
                 "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"planner_stats\",\"mode\":%d,"
                 "\"ssd_bytes_read\":%llu,\"wafer_reads\":%llu,\"quartz_hits\":%llu,"
                 "\"cold_pagecache_pct\":%.2f}\n",
                 id, (int)ps.mode, (unsigned long long)ps.ssd_bytes_read,
                 (unsigned long long)ps.wafer_reads, (unsigned long long)ps.quartz_hits,
                 ps.cold_pagecache_pct);
        return 0;
    }

    if (strcmp(cmd, "unload_vm_planner") == 0) {
        if (eng->planner) {
            asi_planner_free(eng->planner);
            eng->planner = NULL;
        }
        snprintf(resp_buf, resp_cap, "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"unload_vm_planner\"}\n", id);
        return 0;
    }

    if (strcmp(cmd, "shutdown") == 0) {
        atomic_store_explicit(&eng->shutdown_flag, 1, memory_order_relaxed);
        snprintf(resp_buf, resp_cap, "{\"ok\":true,\"id\":\"%s\",\"cmd\":\"shutdown\"}\n", id);
        return 0;
    }

    return ctrl_err(resp_buf, resp_cap, id, "unknown_command", cmd);
}

int asi_ctrl_exec_json(AsiControlEngine *eng, const char *req_json, char *resp_buf, size_t resp_cap)
{
    if (!eng || !req_json || !resp_buf || resp_cap < 256u) return -1;

    char req_id[64] = "";
    char cmd[64] = "";
    int is_outerflow = (json_get_str(req_json, "request_id", req_id, sizeof(req_id)) == 0 && req_id[0] != '\0');
    json_get_str(req_json, "cmd", cmd, sizeof(cmd));

    if (strcmp(cmd, "handshake") == 0) {
        char m08[PATH_MAX], m27[PATH_MAX];
        find_default_model_in_roots(eng, "qwen35_08b_v27_vm.asi", m08, sizeof(m08));
        find_default_model_in_roots(eng, "qwen38_27b_v27_r4.asi", m27, sizeof(m27));
        AsiTelCapabilities caps;
        asi_tel_query_capabilities(&caps);
        int n = asi_tel_build_outerflow_handshake(&caps, m08, m27, resp_buf, resp_cap);
        if (n < 0) return -1;
        if (is_outerflow && (size_t)n + 256u < resp_cap) {
            snprintf(resp_buf + n, resp_cap - (size_t)n,
                     "{\"type\":\"control_response\",\"schema\":\"outerflow.ctrl.v1\","
                     "\"request_id\":\"%s\",\"ok\":true,"
                     "\"result\":{\"engine\":\"ASI v2.7\",\"model_loaded\":%d,\"session_active\":%d}}\n",
                     req_id, eng->model ? 1 : 0, eng->sess ? 1 : 0);
        }
        return 0;
    }

    if (!is_outerflow) {
        return asi_ctrl_exec_json_inner(eng, req_json, resp_buf, resp_cap);
    }

    char *inner = (char *)malloc(resp_cap);
    if (!inner) return -1;
    int rc = asi_ctrl_exec_json_inner(eng, req_json, inner, resp_cap);
    size_t ilen = strlen(inner);
    while (ilen > 0u && (inner[ilen - 1u] == '\n' || inner[ilen - 1u] == '\r')) inner[--ilen] = '\0';

    if (rc == 0) {
        snprintf(resp_buf, resp_cap,
                 "{\"type\":\"control_response\",\"schema\":\"outerflow.ctrl.v1\","
                 "\"request_id\":\"%s\",\"ok\":true,\"result\":%s}\n",
                 req_id, inner);
    } else {
        char err_code[64] = "error";
        json_get_str(inner, "error", err_code, sizeof(err_code));
        snprintf(resp_buf, resp_cap,
                 "{\"type\":\"control_response\",\"schema\":\"outerflow.ctrl.v1\","
                 "\"request_id\":\"%s\",\"ok\":false,\"error\":\"%s\",\"result\":%s}\n",
                 req_id, err_code, inner);
    }
    free(inner);
    return rc;
}
