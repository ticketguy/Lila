/*
 * lila_evolve.c — Nexora recursive harness evolution engine
 *
 * Proposal-only diagnosis, isolated candidate workspaces, reproducible
 * evaluation records, canonical approval bindings, single-use release tickets,
 * budgets and lineage. Promotion is delegated to the protected lila_release
 * kernel only after owner OIA verification.
 */
#include "lila_evolve.h"
#include "../lila_release/lila_release.h"
#include "../lila_runtime/rt_sha256.h"
#include "../lila_sandbox/lila_sandbox.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#  include <direct.h>
#  include <sys/stat.h>
#else
#  include <dirent.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#define LE_MAX_PROPOSALS  128
#define LE_MAX_CANDIDATES 256
#define LE_MAX_EVALS      512
#define LE_MAX_TICKETS    256

typedef struct {
    char id[LE_ID_CAP];
    char failure_cluster[256];
    char evidence_ids[LE_MAX_EVIDENCE][LE_ID_CAP];
    int  evidence_count;
    char proposed_component[LE_COMPONENT_CAP];
    char hypothesis[512];
    uint64_t created_ms;
} LilaProposal;

typedef struct {
    char ticket_id[LE_ID_CAP];
    char candidate_id[LE_ID_CAP];
    char eval_id[LE_ID_CAP];
    char proposal_id[LE_ID_CAP];
    char component_id[LE_COMPONENT_CAP];
    char parent_version[LE_ID_CAP];
    char candidate_digest[LE_DIGEST_CAP];
    char artifact_digest[LE_DIGEST_CAP];
    char artifact_path[LE_PATH_CAP];
    char evaluation_digest[LE_DIGEST_CAP];
    char evaluation_result[16];
    char deployment_scope[32];
    char approval_nonce[33];
    uint64_t expires_ms;
    char owner_identity[64];
    char binding_hash[LE_DIGEST_CAP];
    int  consumed;
    uint64_t created_ms;
} LilaTicket;

struct LilaEvolveEngine {
    char root[LE_PATH_CAP];
    char release_root[LE_PATH_CAP];
    LilaEvolveBudget budget;
    LilaProposal proposals[LE_MAX_PROPOSALS];
    int  proposal_count;
    LilaCandidate candidates[LE_MAX_CANDIDATES];
    int  candidate_count;
    LilaEvalRecord evals[LE_MAX_EVALS];
    int  eval_count;
    int  prop_seq, cand_seq, eval_seq, ticket_seq, version_seq, evalrun_seq, event_seq, review_seq;
    int  iterations;
    uint64_t tokens_used;
    uint64_t storage_used;
    uint64_t last_review_ms;
};

static void rsafe(char *d, size_t cap, const char *s) {
    if (!d || cap == 0) return;
    if (!s) { d[0] = '\0'; return; }
    size_t n = strlen(s);
    if (n >= cap) n = cap - 1;
    memcpy(d, s, n);
    d[n] = '\0';
}

static uint64_t le_now_ms(void) {
    return (uint64_t)time(NULL) * 1000ULL;
}

static void mkdir_p(const char *path) {
    char tmp[1200];
    rsafe(tmp, sizeof(tmp), path);
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/' || *p == '\\') {
            char sep = *p;
            *p = '\0';
#ifdef _WIN32
            _mkdir(tmp);
#else
            mkdir(tmp, 0700);
#endif
            *p = sep;
        }
    }
#ifdef _WIN32
    _mkdir(tmp);
#else
    mkdir(tmp, 0700);
#endif
}

static int path_join(char *out, size_t cap, const char *a, const char *b) {
    int n = snprintf(out, cap, "%s/%s", a, b);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static int read_file(const char *path, unsigned char **out, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return -1; }
    rewind(f);
    unsigned char *buf = (unsigned char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -1; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[n] = 0;
    if (out) *out = buf; else free(buf);
    if (out_len) *out_len = n;
    return 0;
}

static int write_atomic(const char *path, const void *data, size_t len) {
    char tmp[1200];
    if (snprintf(tmp, sizeof(tmp), "%s.tmp", path) >= (int)sizeof(tmp)) return -1;
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    size_t wn = fwrite(data, 1, len, f);
    fflush(f);
#ifndef _WIN32
    fsync(fileno(f));
#endif
    int crc = fclose(f);
    if (wn != len || crc != 0) { remove(tmp); return -1; }
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}

static int file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

static int is_safe_token(const char *s) {
    if (!s || !s[0]) return 0;
    if (s[0] == '.') return 0;
    size_t n = strlen(s);
    if (n > LE_COMPONENT_CAP - 1) return 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (!(isalnum(c) || c == '.' || c == '_' || c == '-')) return 0;
    }
    return 1;
}

static int icontains(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0;
    size_t nl = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nl) return 1;
    }
    return 0;
}

/* Files/surfaces the evolution engine must never target. */
static int is_protected_target(const char *s) {
    static const char *const blocked[] = {
        "lila_policy", "lila_oia", "lila_sandbox", "lila_ledger",
        "lila_release", "lila_tokens", "lila_hal", "oia.", ".oia",
        "policy.kernel", "sandbox", "release.kernel", "ledger.kernel",
        "token.vault", "protected.", "lila_core/lila_policy",
        "lila_core/lila_oia", NULL
    };
    static const char *const exact[] = {
        "oia", "policy", "sandbox", "ledger", "release", "tokens",
        "lila_oia", "lila_policy", "lila_sandbox", "lila_ledger",
        "lila_release", "lila_tokens", "lila_hal", NULL
    };
    if (!s) return 0;
    size_t sl = strlen(s);
    for (int i = 0; exact[i]; ++i) {
        size_t el = strlen(exact[i]);
        if (sl == el) {
            size_t j = 0;
            while (j < el && tolower((unsigned char)s[j]) == tolower((unsigned char)exact[i][j])) j++;
            if (j == el) return 1;
        }
    }
    for (int i = 0; blocked[i]; ++i) {
        if (icontains(s, blocked[i])) return 1;
    }
    return 0;
}

static void json_esc(const char *in, char *out, size_t cap) {
    if (!out || cap == 0) return;
    size_t o = 0;
    if (!in) in = "";
    for (const unsigned char *p = (const unsigned char *)in; *p && o + 8 < cap; ++p) {
        switch (*p) {
            case '"': out[o++] = '\\'; out[o++] = '"'; break;
            case '\\': out[o++] = '\\'; out[o++] = '\\'; break;
            case '\n': out[o++] = '\\'; out[o++] = 'n'; break;
            case '\r': out[o++] = '\\'; out[o++] = 'r'; break;
            case '\t': out[o++] = '\\'; out[o++] = 't'; break;
            default:
                if (*p < 0x20) {
                    o += (size_t)snprintf(out + o, cap - o, "\\u%04x", *p);
                } else {
                    out[o++] = (char)*p;
                }
        }
    }
    out[o] = '\0';
}

static void json_unescape_into(const char **pp, char *out, size_t cap) {
    const char *p = *pp;
    size_t i = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            ++p;
            char c = *p;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            if (i + 1 < cap) out[i++] = c;
            ++p;
        } else {
            if (i + 1 < cap) out[i++] = *p;
            ++p;
        }
    }
    out[i] = '\0';
    if (*p == '"') ++p;
    *pp = p;
}

static int jget_str(const char *json, const char *key, char *out, size_t cap) {
    if (out && cap) out[0] = '\0';
    if (!json || !key) return 0;
    char pat[80];
    if (snprintf(pat, sizeof(pat), "\"%s\":\"", key) >= (int)sizeof(pat)) return 0;
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    json_unescape_into(&p, out, cap);
    return 1;
}

static int jget_ll(const char *json, const char *key, long long *out) {
    if (!json || !key || !out) return 0;
    char pat[80];
    if (snprintf(pat, sizeof(pat), "\"%s\":", key) >= (int)sizeof(pat)) return 0;
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') ++p;
    if (!(*p == '-' || isdigit((unsigned char)*p))) return 0;
    char *end = NULL;
    long long v = strtoll(p, &end, 10);
    if (end == p) return 0;
    *out = v;
    return 1;
}

static void sha256_str(const char *s, char out[LE_DIGEST_CAP]) {
    rt_sha256_hex(s, strlen(s), out);
}

void lila_evolve_binding_hash(const LilaApprovalBinding *b, char out_hex[LE_DIGEST_CAP]) {
    if (!out_hex) return;
    out_hex[0] = '\0';
    if (!b) return;
    char canon[1024];
    int n = snprintf(canon, sizeof(canon), "%s|%s|%s|%s|%s|%s|%llu|%s",
                     b->candidate_digest, b->target_component, b->evaluation_digest,
                     b->evaluation_result, b->deployment_scope, b->approval_nonce,
                     (unsigned long long)b->expires_ms, b->owner_identity);
    if (n <= 0 || (size_t)n >= sizeof(canon)) { out_hex[0] = '\0'; return; }
    rt_sha256_hex(canon, (size_t)n, out_hex);
}

static const char *kind_name(LilaEvolveKind k) {
    switch (k) {
        case LE_KIND_PROMPT: return "prompt";
        case LE_KIND_TOOL_DESC: return "tool_desc";
        case LE_KIND_PROCEDURE: return "procedure";
        case LE_KIND_SKILL: return "skill";
        case LE_KIND_MEMORY_POLICY: return "memory_policy";
        case LE_KIND_MODULE_PATCH: return "module_patch";
        default: return "unknown";
    }
}

static const char *verdict_name(LilaEvalVerdict v) {
    switch (v) {
        case LE_EVAL_PASS: return "pass";
        case LE_EVAL_FAIL: return "fail";
        case LE_EVAL_ERROR: return "error";
        default: return "pending";
    }
}

static void lineage_event(LilaEvolveEngine *e, const char *component, const char *type,
                          const char *proposal_id, const char *candidate_id,
                          const char *eval_id, const char *verdict, double delta,
                          const char *binding_hash, const char *version,
                          const char *parent_version, const char *note) {
    if (!e || !component || !is_safe_token(component)) return;
    char dir[1024], path[1200];
    if (path_join(dir, sizeof(dir), e->root, "lineage") != 0) return;
    mkdir_p(dir);
    char fname[96];
    snprintf(fname, sizeof(fname), "%s.jsonl", component);
    if (path_join(path, sizeof(path), dir, fname) != 0) return;
    char enote[256];
    json_esc(note ? note : "", enote, sizeof(enote));
    /* Sequence numbers stay monotonic per component across daemon restarts. */
    int seq = 1;
    {
        FILE *rf = fopen(path, "rb");
        if (rf) {
            int ch;
            while ((ch = fgetc(rf)) != EOF) {
                if (ch == '\n') seq++;
            }
            fclose(rf);
        }
    }
    char line[2048];
    int n = snprintf(line, sizeof(line),
        "{\"seq\":%d,\"ts_ms\":%llu,\"component_id\":\"%s\",\"type\":\"%s\","
        "\"proposal_id\":\"%s\",\"candidate_id\":\"%s\",\"evaluation_id\":\"%s\","
        "\"verdict\":\"%s\",\"regression_delta\":%.6f,\"approval_binding_hash\":\"%s\","
        "\"version\":\"%s\",\"parent_version\":\"%s\",\"note\":\"%s\"}\n",
        seq, (unsigned long long)le_now_ms(), component, type,
        proposal_id ? proposal_id : "", candidate_id ? candidate_id : "",
        eval_id ? eval_id : "", verdict ? verdict : "", delta,
        binding_hash ? binding_hash : "", version ? version : "",
        parent_version ? parent_version : "", enote);
    if (n <= 0 || (size_t)n >= sizeof(line)) return;
    FILE *f = fopen(path, "ab");
    if (!f) return;
    (void)fwrite(line, 1, (size_t)n, f);
    fclose(f);
}

/* ------------------------- persistence: proposals ------------------------- */

static void ember_line(const char *key, const char *val, char *out, size_t cap) {
    char clean[512];
    size_t i = 0;
    if (val) {
        for (const char *p = val; *p && i + 1 < sizeof(clean); ++p) {
            clean[i++] = (*p == '\n' || *p == '\r') ? ' ' : *p;
        }
    }
    clean[i] = '\0';
    snprintf(out, cap, "%s: %s\n", key, clean);
}

static int write_proposal_ember(const LilaEvolveEngine *e, const LilaProposal *p) {
    char dir[1024], path[1200], fname[96];
    if (path_join(dir, sizeof(dir), e->root, "PROPOSALS") != 0) return -1;
    snprintf(fname, sizeof(fname), "%s.ember", p->id);
    if (path_join(path, sizeof(path), dir, fname) != 0) return -1;
    char buf[4096];
    size_t o = 0;
    o += (size_t)snprintf(buf + o, sizeof(buf) - o, "---EMBER 1.0\n");
    char line[640];
    ember_line("id", p->id, line, sizeof(line)); o += (size_t)snprintf(buf + o, sizeof(buf) - o, "%s", line);
    ember_line("record_type", "proposal", line, sizeof(line)); o += (size_t)snprintf(buf + o, sizeof(buf) - o, "%s", line);
    ember_line("namespace", "nexora.evolve", line, sizeof(line)); o += (size_t)snprintf(buf + o, sizeof(buf) - o, "%s", line);
    snprintf(line, sizeof(line), "created_ms: %llu\n", (unsigned long long)p->created_ms);
    o += (size_t)snprintf(buf + o, sizeof(buf) - o, "%s", line);
    ember_line("failure_cluster", p->failure_cluster, line, sizeof(line)); o += (size_t)snprintf(buf + o, sizeof(buf) - o, "%s", line);
    ember_line("proposed_component", p->proposed_component, line, sizeof(line)); o += (size_t)snprintf(buf + o, sizeof(buf) - o, "%s", line);
    snprintf(line, sizeof(line), "evidence_count: %d\n", p->evidence_count);
    o += (size_t)snprintf(buf + o, sizeof(buf) - o, "%s", line);
    char evids[768] = {0};
    size_t eo = 0;
    for (int i = 0; i < p->evidence_count; ++i) {
        eo += (size_t)snprintf(evids + eo, sizeof(evids) - eo, "%s%s", i ? "," : "", p->evidence_ids[i]);
    }
    ember_line("evidence_ids", evids, line, sizeof(line)); o += (size_t)snprintf(buf + o, sizeof(buf) - o, "%s", line);
    ember_line("hypothesis", p->hypothesis, line, sizeof(line)); o += (size_t)snprintf(buf + o, sizeof(buf) - o, "%s", line);
    o += (size_t)snprintf(buf + o, sizeof(buf) - o, "---END\n\n# Proposal %s\n\n", p->id);
    char esc[512]; json_esc(p->hypothesis, esc, sizeof(esc));
    o += (size_t)snprintf(buf + o, sizeof(buf) - o, "- failure cluster: %s\n- component: %s\n- evidence: %s\n- hypothesis: %s\n",
                          p->failure_cluster, p->proposed_component, evids[0] ? evids : "none", esc);
    return write_atomic(path, buf, o);
}

static void parse_proposal_ember(const char *id_hint, const char *text, LilaProposal *p) {
    memset(p, 0, sizeof(*p));
    rsafe(p->id, sizeof(p->id), id_hint);
    const char *line = text;
    while (line && *line) {
        const char *nl = strchr(line, '\n');
        size_t len = nl ? (size_t)(nl - line) : strlen(line);
        char lb[1024];
        if (len >= sizeof(lb)) len = sizeof(lb) - 1;
        memcpy(lb, line, len);
        lb[len] = '\0';
        if (len > 0 && lb[len - 1] == '\r') lb[len - 1] = '\0';
        if (strncmp(lb, "id: ", 4) == 0) rsafe(p->id, sizeof(p->id), lb + 4);
        else if (strncmp(lb, "created_ms: ", 12) == 0) p->created_ms = (uint64_t)strtoull(lb + 12, NULL, 10);
        else if (strncmp(lb, "failure_cluster: ", 17) == 0) rsafe(p->failure_cluster, sizeof(p->failure_cluster), lb + 17);
        else if (strncmp(lb, "proposed_component: ", 20) == 0) rsafe(p->proposed_component, sizeof(p->proposed_component), lb + 20);
        else if (strncmp(lb, "hypothesis: ", 12) == 0) rsafe(p->hypothesis, sizeof(p->hypothesis), lb + 12);
        else if (strncmp(lb, "evidence_ids: ", 14) == 0) {
            const char *s = lb + 14;
            while (*s && p->evidence_count < LE_MAX_EVIDENCE) {
                const char *c = strchr(s, ',');
                size_t el = c ? (size_t)(c - s) : strlen(s);
                if (el > 0 && el < LE_ID_CAP) {
                    memcpy(p->evidence_ids[p->evidence_count], s, el);
                    p->evidence_ids[p->evidence_count][el] = '\0';
                    p->evidence_count++;
                }
                if (!c) break;
                s = c + 1;
            }
        }
        if (!nl) break;
        line = nl + 1;
    }
}

/* ------------------------- persistence: JSON records ---------------------- */

static void write_candidate_json(const LilaEvolveEngine *e, const LilaCandidate *c) {
    char d1[1024], d2[1024], path[1200];
    if (path_join(d1, sizeof(d1), e->root, "candidates") != 0) return;
    if (path_join(d2, sizeof(d2), d1, c->candidate_id) != 0) return;
    if (path_join(path, sizeof(path), d2, "candidate.json") != 0) return;
    char buf[3072];
    int n = snprintf(buf, sizeof(buf),
        "{\"candidate_id\":\"%s\",\"proposal_id\":\"%s\",\"kind\":%d,\"component_id\":\"%s\","
        "\"parent_version\":\"%s\",\"base_digest\":\"%s\",\"content_path\":\"%s\","
        "\"candidate_digest\":\"%s\",\"artifact_digest\":\"%s\",\"state\":%d,\"created_ms\":%llu}",
        c->candidate_id, c->proposal_id, (int)c->kind, c->component_id,
        c->parent_version, c->base_digest, c->content_path, c->candidate_digest,
        c->artifact_digest, (int)c->state, (unsigned long long)c->created_ms);
    if (n > 0) (void)write_atomic(path, buf, (size_t)n);
}

static void parse_candidate_json(const char *json, LilaCandidate *c) {
    memset(c, 0, sizeof(*c));
    long long v = 0;
    (void)jget_str(json, "candidate_id", c->candidate_id, sizeof(c->candidate_id));
    (void)jget_str(json, "proposal_id", c->proposal_id, sizeof(c->proposal_id));
    if (jget_ll(json, "kind", &v)) c->kind = (LilaEvolveKind)v;
    (void)jget_str(json, "component_id", c->component_id, sizeof(c->component_id));
    (void)jget_str(json, "parent_version", c->parent_version, sizeof(c->parent_version));
    (void)jget_str(json, "base_digest", c->base_digest, sizeof(c->base_digest));
    (void)jget_str(json, "content_path", c->content_path, sizeof(c->content_path));
    (void)jget_str(json, "candidate_digest", c->candidate_digest, sizeof(c->candidate_digest));
    (void)jget_str(json, "artifact_digest", c->artifact_digest, sizeof(c->artifact_digest));
    if (jget_ll(json, "state", &v)) c->state = (LilaCandidateState)v;
    unsigned long long u = 0;
    if (jget_ll(json, "created_ms", &v) && v >= 0) u = (unsigned long long)v;
    c->created_ms = u;
}

static void write_eval_json(const LilaEvolveEngine *e, const LilaEvalRecord *r) {
    char d1[1024], d2[1024], path[1200];
    if (path_join(d1, sizeof(d1), e->root, "evaluations") != 0) return;
    if (path_join(d2, sizeof(d2), d1, r->eval_id) != 0) return;
    if (path_join(path, sizeof(path), d2, "evaluation.json") != 0) return;
    char buf[4096];
    int n = snprintf(buf, sizeof(buf),
        "{\"eval_id\":\"%s\",\"eval_run_id\":\"%s\",\"candidate_id\":\"%s\","
        "\"baseline_version\":\"%s\",\"baseline_digest\":\"%s\",\"candidate_version\":\"%s\","
        "\"candidate_digest\":\"%s\",\"eval_suite_digest\":\"%s\",\"environment_digest\":\"%s\","
        "\"eval_digest\":\"%s\",\"verdict\":%d,\"tests_total\":%d,\"tests_passed\":%d,"
        "\"tests_failed\":%d,\"regression_delta\":%.6f,\"results_path\":\"%s\","
        "\"started_ms\":%llu,\"finished_ms\":%llu}",
        r->eval_id, r->eval_run_id, r->candidate_id, r->baseline_version,
        r->baseline_digest, r->candidate_version, r->candidate_digest,
        r->eval_suite_digest, r->environment_digest, r->eval_digest,
        (int)r->verdict, r->tests_total, r->tests_passed, r->tests_failed,
        r->regression_delta, r->results_path, (unsigned long long)r->started_ms,
        (unsigned long long)r->finished_ms);
    if (n > 0) (void)write_atomic(path, buf, (size_t)n);
}

static void parse_eval_json(const char *json, LilaEvalRecord *r) {
    memset(r, 0, sizeof(*r));
    long long v = 0;
    (void)jget_str(json, "eval_id", r->eval_id, sizeof(r->eval_id));
    (void)jget_str(json, "eval_run_id", r->eval_run_id, sizeof(r->eval_run_id));
    (void)jget_str(json, "candidate_id", r->candidate_id, sizeof(r->candidate_id));
    (void)jget_str(json, "baseline_version", r->baseline_version, sizeof(r->baseline_version));
    (void)jget_str(json, "baseline_digest", r->baseline_digest, sizeof(r->baseline_digest));
    (void)jget_str(json, "candidate_version", r->candidate_version, sizeof(r->candidate_version));
    (void)jget_str(json, "candidate_digest", r->candidate_digest, sizeof(r->candidate_digest));
    (void)jget_str(json, "eval_suite_digest", r->eval_suite_digest, sizeof(r->eval_suite_digest));
    (void)jget_str(json, "environment_digest", r->environment_digest, sizeof(r->environment_digest));
    (void)jget_str(json, "eval_digest", r->eval_digest, sizeof(r->eval_digest));
    if (jget_ll(json, "verdict", &v)) r->verdict = (LilaEvalVerdict)v;
    if (jget_ll(json, "tests_total", &v)) r->tests_total = (int)v;
    if (jget_ll(json, "tests_passed", &v)) r->tests_passed = (int)v;
    if (jget_ll(json, "tests_failed", &v)) r->tests_failed = (int)v;
    (void)jget_str(json, "results_path", r->results_path, sizeof(r->results_path));
    const char *p = strstr(json, "\"regression_delta\":");
    if (p) r->regression_delta = strtod(p + 19, NULL);
    if (jget_ll(json, "started_ms", &v)) r->started_ms = (uint64_t)(v > 0 ? v : 0);
    if (jget_ll(json, "finished_ms", &v)) r->finished_ms = (uint64_t)(v > 0 ? v : 0);
}

static void write_ticket_json(const LilaEvolveEngine *e, const LilaTicket *t) {
    char d[1024], path[1200], fname[96];
    if (path_join(d, sizeof(d), e->root, "release_tickets") != 0) return;
    snprintf(fname, sizeof(fname), "%s.json", t->ticket_id);
    if (path_join(path, sizeof(path), d, fname) != 0) return;
    char buf[4096];
    int n = snprintf(buf, sizeof(buf),
        "{\"ticket_id\":\"%s\",\"candidate_id\":\"%s\",\"eval_id\":\"%s\","
        "\"proposal_id\":\"%s\",\"component_id\":\"%s\",\"parent_version\":\"%s\","
        "\"candidate_digest\":\"%s\",\"artifact_digest\":\"%s\",\"artifact_path\":\"%s\","
        "\"evaluation_digest\":\"%s\",\"evaluation_result\":\"%s\",\"deployment_scope\":\"%s\","
        "\"approval_nonce\":\"%s\",\"expires_ms\":%llu,\"owner_identity\":\"%s\","
        "\"binding_hash\":\"%s\",\"consumed\":%s,\"created_ms\":%llu}",
        t->ticket_id, t->candidate_id, t->eval_id, t->proposal_id, t->component_id,
        t->parent_version, t->candidate_digest, t->artifact_digest, t->artifact_path,
        t->evaluation_digest, t->evaluation_result, t->deployment_scope,
        t->approval_nonce, (unsigned long long)t->expires_ms, t->owner_identity,
        t->binding_hash, t->consumed ? "true" : "false",
        (unsigned long long)t->created_ms);
    if (n > 0) (void)write_atomic(path, buf, (size_t)n);
}

static int load_ticket_json(const LilaEvolveEngine *e, const char *ticket_id, LilaTicket *t) {
    memset(t, 0, sizeof(*t));
    if (!is_safe_token(ticket_id)) return -1;
    char d[1024], path[1200], fname[96];
    if (path_join(d, sizeof(d), e->root, "release_tickets") != 0) return -1;
    snprintf(fname, sizeof(fname), "%s.json", ticket_id);
    if (path_join(path, sizeof(path), d, fname) != 0) return -1;
    unsigned char *buf = NULL; size_t len = 0;
    if (read_file(path, &buf, &len) != 0) return -1;
    const char *json = (const char *)buf;
    long long v = 0;
    (void)jget_str(json, "ticket_id", t->ticket_id, sizeof(t->ticket_id));
    if (!t->ticket_id[0]) rsafe(t->ticket_id, sizeof(t->ticket_id), ticket_id);
    (void)jget_str(json, "candidate_id", t->candidate_id, sizeof(t->candidate_id));
    (void)jget_str(json, "eval_id", t->eval_id, sizeof(t->eval_id));
    (void)jget_str(json, "proposal_id", t->proposal_id, sizeof(t->proposal_id));
    (void)jget_str(json, "component_id", t->component_id, sizeof(t->component_id));
    (void)jget_str(json, "parent_version", t->parent_version, sizeof(t->parent_version));
    (void)jget_str(json, "candidate_digest", t->candidate_digest, sizeof(t->candidate_digest));
    (void)jget_str(json, "artifact_digest", t->artifact_digest, sizeof(t->artifact_digest));
    (void)jget_str(json, "artifact_path", t->artifact_path, sizeof(t->artifact_path));
    (void)jget_str(json, "evaluation_digest", t->evaluation_digest, sizeof(t->evaluation_digest));
    (void)jget_str(json, "evaluation_result", t->evaluation_result, sizeof(t->evaluation_result));
    (void)jget_str(json, "deployment_scope", t->deployment_scope, sizeof(t->deployment_scope));
    (void)jget_str(json, "approval_nonce", t->approval_nonce, sizeof(t->approval_nonce));
    (void)jget_str(json, "owner_identity", t->owner_identity, sizeof(t->owner_identity));
    (void)jget_str(json, "binding_hash", t->binding_hash, sizeof(t->binding_hash));
    if (jget_ll(json, "expires_ms", &v)) t->expires_ms = (uint64_t)(v > 0 ? v : 0);
    if (jget_ll(json, "created_ms", &v)) t->created_ms = (uint64_t)(v > 0 ? v : 0);
    const char *c = strstr(json, "\"consumed\":");
    t->consumed = (c && strncmp(c + 11, "true", 4) == 0);
    free(buf);
    return t->candidate_id[0] && t->eval_id[0] ? 0 : -1;
}

/* ------------------------------ store reload ------------------------------ */

/* Append-only stdio index files keep the store portable to any platform with
 * a C runtime + filesystem; no OS directory-enumeration API is required. */
static void index_append(const LilaEvolveEngine *e, const char *subdir, const char *id) {
    if (!e || !subdir || !id || !id[0]) return;
    char dir[1024], path[1120];
    if (path_join(dir, sizeof(dir), e->root, subdir) != 0) return;
    mkdir_p(dir);
    if (path_join(path, sizeof(path), dir, "index.tsv") != 0) return;
    FILE *f = fopen(path, "ab");
    if (!f) return;
    fprintf(f, "%s\n", id);
    fclose(f);
}

static void index_trim(char *s) {
    size_t l = strlen(s);
    while (l > 0 && (s[l - 1] == '\n' || s[l - 1] == '\r' || s[l - 1] == ' ' || s[l - 1] == '\t')) s[--l] = '\0';
}

static void load_store(LilaEvolveEngine *e) {
    char dir[1024], ipath[1120], path[1400], line[256];
    /* proposals */
    if (path_join(dir, sizeof(dir), e->root, "PROPOSALS") == 0 &&
        path_join(ipath, sizeof(ipath), dir, "index.tsv") == 0) {
        FILE *ix = fopen(ipath, "rb");
        if (ix) {
            while (fgets(line, sizeof(line), ix) && e->proposal_count < LE_MAX_PROPOSALS) {
                index_trim(line);
                if (!line[0]) continue;
                char fname[96];
                snprintf(fname, sizeof(fname), "%s.ember", line);
                if (path_join(path, sizeof(path), dir, fname) != 0) continue;
                unsigned char *buf = NULL; size_t len = 0;
                if (read_file(path, &buf, &len) != 0) continue;
                LilaProposal p;
                parse_proposal_ember(fname, (const char *)buf, &p);
                free(buf);
                if (p.id[0]) {
                    if (!p.created_ms) p.created_ms = le_now_ms();
                    e->proposals[e->proposal_count++] = p;
                    if (strncmp(p.id, "prop_", 5) == 0) {
                        int num = atoi(p.id + 5);
                        if (num > e->prop_seq) e->prop_seq = num;
                    }
                }
            }
            fclose(ix);
        }
    }
    /* candidates */
    if (path_join(dir, sizeof(dir), e->root, "candidates") == 0 &&
        path_join(ipath, sizeof(ipath), dir, "index.tsv") == 0) {
        FILE *ix = fopen(ipath, "rb");
        if (ix) {
            while (fgets(line, sizeof(line), ix) && e->candidate_count < LE_MAX_CANDIDATES) {
                index_trim(line);
                if (!line[0]) continue;
                char cdir[1200], cpath[1400];
                if (path_join(cdir, sizeof(cdir), dir, line) != 0) continue;
                if (path_join(cpath, sizeof(cpath), cdir, "candidate.json") != 0) continue;
                unsigned char *buf = NULL; size_t len = 0;
                if (read_file(cpath, &buf, &len) != 0) continue;
                LilaCandidate c;
                parse_candidate_json((const char *)buf, &c);
                free(buf);
                if (!c.candidate_id[0]) rsafe(c.candidate_id, sizeof(c.candidate_id), line);
                e->candidates[e->candidate_count++] = c;
                if (strncmp(c.candidate_id, "cand_", 5) == 0) {
                    int num = atoi(c.candidate_id + 5);
                    if (num > e->cand_seq) e->cand_seq = num;
                }
                if (c.content_path[0]) {
                    struct stat st;
                    if (stat(c.content_path, &st) == 0 && st.st_size > 0) {
                        e->storage_used += (uint64_t)st.st_size * 2u;
                    }
                }
            }
            fclose(ix);
        }
    }
    /* evaluations */
    if (path_join(dir, sizeof(dir), e->root, "evaluations") == 0 &&
        path_join(ipath, sizeof(ipath), dir, "index.tsv") == 0) {
        FILE *ix = fopen(ipath, "rb");
        if (ix) {
            while (fgets(line, sizeof(line), ix) && e->eval_count < LE_MAX_EVALS) {
                index_trim(line);
                if (!line[0]) continue;
                char edir[1200], epath[1400];
                if (path_join(edir, sizeof(edir), dir, line) != 0) continue;
                if (path_join(epath, sizeof(epath), edir, "evaluation.json") != 0) continue;
                unsigned char *buf = NULL; size_t len = 0;
                if (read_file(epath, &buf, &len) != 0) continue;
                LilaEvalRecord r;
                parse_eval_json((const char *)buf, &r);
                free(buf);
                if (!r.eval_id[0]) rsafe(r.eval_id, sizeof(r.eval_id), line);
                e->evals[e->eval_count++] = r;
                if (strncmp(r.eval_id, "eval_", 5) == 0) {
                    int num = atoi(r.eval_id + 5);
                    if (num > e->eval_seq) e->eval_seq = num;
                }
            }
            fclose(ix);
        }
    }
    /* tickets: advance ticket sequence */
    if (path_join(dir, sizeof(dir), e->root, "release_tickets") == 0 &&
        path_join(ipath, sizeof(ipath), dir, "index.tsv") == 0) {
        FILE *ix = fopen(ipath, "rb");
        if (ix) {
            while (fgets(line, sizeof(line), ix)) {
                index_trim(line);
                if (strncmp(line, "tick_", 5) == 0) {
                    int num = atoi(line + 5);
                    if (num > e->ticket_seq) e->ticket_seq = num;
                }
            }
            fclose(ix);
        }
    }
}

/* ------------------------------- lifecycle ------------------------------- */

LilaEvolveEngine *lila_evolve_open(const char *root_dir, const LilaEvolveBudget *budget,
                                   char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!root_dir || !root_dir[0] || !budget) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_evolve_open_args");
        return NULL;
    }
    if (budget->require_oia_promote != 1) {
        if (err && err_cap) rsafe(err, err_cap, "oia_promotion_required");
        return NULL;
    }
    if (budget->max_iterations <= 0 || budget->max_tokens == 0 ||
        budget->eval_timeout_ms == 0 || budget->storage_bytes == 0 ||
        budget->max_concurrent <= 0) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_budget");
        return NULL;
    }
    LilaEvolveEngine *e = (LilaEvolveEngine *)calloc(1, sizeof(*e));
    if (!e) {
        if (err && err_cap) rsafe(err, err_cap, "out_of_memory");
        return NULL;
    }
    if (strlen(root_dir) >= sizeof(e->root)) {
        free(e);
        if (err && err_cap) rsafe(err, err_cap, "root_path_too_long");
        return NULL;
    }
    rsafe(e->root, sizeof(e->root), root_dir);
    e->budget = *budget;
    /* default release root = sibling of evolve root */
    {
        char parent[LE_PATH_CAP];
        rsafe(parent, sizeof(parent), e->root);
        char *slash = strrchr(parent, '/');
        if (slash && slash != parent) {
            *slash = '\0';
            char rr[768];
            if (snprintf(rr, sizeof(rr), "%s/release", parent) < (int)sizeof(rr))
                rsafe(e->release_root, sizeof(e->release_root), rr);
            else
                rsafe(e->release_root, sizeof(e->release_root), "./release");
        } else {
            rsafe(e->release_root, sizeof(e->release_root), "./release");
        }
    }
    mkdir_p(e->root);
    static const char *const subdirs[] = {
        "PROPOSALS", "candidates", "evaluations", "workspaces",
        "lineage", "release_tickets", NULL
    };
    for (int i = 0; subdirs[i]; ++i) {
        char d[1024];
        if (path_join(d, sizeof(d), e->root, subdirs[i]) == 0) mkdir_p(d);
    }
    /* budgets snapshot */
    {
        char path[1200];
        if (path_join(path, sizeof(path), e->root, "budgets.json") == 0) {
            char jb[512];
            int n = snprintf(jb, sizeof(jb),
                "{\"max_iterations\":%d,\"max_tokens\":%u,\"eval_timeout_ms\":%u,"
                "\"storage_bytes\":%llu,\"max_concurrent\":%d,\"require_oia_promote\":%d}",
                budget->max_iterations, budget->max_tokens, budget->eval_timeout_ms,
                (unsigned long long)budget->storage_bytes, budget->max_concurrent,
                budget->require_oia_promote);
            if (n > 0) (void)write_atomic(path, jb, (size_t)n);
        }
    }
    load_store(e);
    return e;
}

void lila_evolve_close(LilaEvolveEngine *e) {
    free(e);
}

void lila_evolve_set_release_root(LilaEvolveEngine *e, const char *release_root) {
    if (!e || !release_root || !release_root[0]) return;
    rsafe(e->release_root, sizeof(e->release_root), release_root);
}

const LilaCandidate *lila_evolve_find_candidate(const LilaEvolveEngine *e, const char *candidate_id) {
    if (!e || !candidate_id) return NULL;
    for (int i = 0; i < e->candidate_count; ++i) {
        if (strcmp(e->candidates[i].candidate_id, candidate_id) == 0) return &e->candidates[i];
    }
    return NULL;
}

const LilaEvalRecord *lila_evolve_find_eval(const LilaEvolveEngine *e, const char *eval_id) {
    if (!e || !eval_id) return NULL;
    for (int i = 0; i < e->eval_count; ++i) {
        if (strcmp(e->evals[i].eval_id, eval_id) == 0) return &e->evals[i];
    }
    return NULL;
}

static LilaProposal *find_proposal(LilaEvolveEngine *e, const char *proposal_id) {
    if (!e || !proposal_id) return NULL;
    for (int i = 0; i < e->proposal_count; ++i) {
        if (strcmp(e->proposals[i].id, proposal_id) == 0) return &e->proposals[i];
    }
    return NULL;
}

static LilaCandidate *find_candidate_mut(LilaEvolveEngine *e, const char *candidate_id) {
    if (!e || !candidate_id) return NULL;
    for (int i = 0; i < e->candidate_count; ++i) {
        if (strcmp(e->candidates[i].candidate_id, candidate_id) == 0) return &e->candidates[i];
    }
    return NULL;
}

/* ------------------------------ R1 diagnose ------------------------------- */

int lila_evolve_diagnose(LilaEvolveEngine *e, const char *failure_cluster, const char *evidence_ids,
                         const char *proposed_component, const char *hypothesis,
                         char out_proposal_id[LE_ID_CAP], char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!e || !failure_cluster || !failure_cluster[0] || !hypothesis || !hypothesis[0]) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_diagnosis_args");
        return -1;
    }
    if (e->proposal_count >= LE_MAX_PROPOSALS) {
        if (err && err_cap) rsafe(err, err_cap, "proposal_store_full");
        return -1;
    }
    if (e->iterations >= e->budget.max_iterations) {
        if (err && err_cap) rsafe(err, err_cap, "budget_exhausted_iterations");
        return -1;
    }
    uint64_t est = (uint64_t)(strlen(hypothesis) + strlen(failure_cluster)) / 4u + 1u;
    if (e->tokens_used + est > e->budget.max_tokens) {
        if (err && err_cap) rsafe(err, err_cap, "budget_exhausted_tokens");
        return -1;
    }
    if (proposed_component && proposed_component[0] &&
        (!is_safe_token(proposed_component) || is_protected_target(proposed_component))) {
        if (err && err_cap) rsafe(err, err_cap, "protected_or_invalid_target_component");
        return -1;
    }
    LilaProposal p;
    memset(&p, 0, sizeof(p));
    e->prop_seq++;
    snprintf(p.id, sizeof(p.id), "prop_%04d", e->prop_seq);
    rsafe(p.failure_cluster, sizeof(p.failure_cluster), failure_cluster);
    if (proposed_component) rsafe(p.proposed_component, sizeof(p.proposed_component), proposed_component);
    rsafe(p.hypothesis, sizeof(p.hypothesis), hypothesis);
    p.created_ms = le_now_ms();
    /* parse comma-separated evidence IDs */
    if (evidence_ids) {
        const char *s = evidence_ids;
        while (*s && p.evidence_count < LE_MAX_EVIDENCE) {
            while (*s == ' ' || *s == ',') ++s;
            const char *c = strchr(s, ',');
            size_t l = c ? (size_t)(c - s) : strlen(s);
            while (l > 0 && (s[l - 1] == ' ' || s[l - 1] == '\t')) --l;
            if (l > 0 && l < LE_ID_CAP) {
                memcpy(p.evidence_ids[p.evidence_count], s, l);
                p.evidence_ids[p.evidence_count][l] = '\0';
                p.evidence_count++;
            }
            if (!c) break;
            s = c + 1;
        }
    }
    e->proposals[e->proposal_count++] = p;
    if (write_proposal_ember(e, &p) != 0) {
        e->proposal_count--;
        if (err && err_cap) rsafe(err, err_cap, "proposal_write_failed");
        return -1;
    }
    index_append(e, "PROPOSALS", p.id);
    e->iterations++;
    e->tokens_used += est;
    if (p.proposed_component[0]) {
        lineage_event(e, p.proposed_component, "proposal", p.id, "", "", "", 0.0, "", "", "", failure_cluster);
    }
    if (out_proposal_id) rsafe(out_proposal_id, LE_ID_CAP, p.id);
    return 0;
}

/* ------------------------------- R2 candidate ----------------------------- */

static const char *path_basename(const char *path) {
    const char *a = strrchr(path, '/');
    const char *b = strrchr(path, '\\');
    const char *m = a > b ? a : b;
    return m ? m + 1 : path;
}

int lila_evolve_candidate_create(LilaEvolveEngine *e, const char *proposal_id, LilaEvolveKind kind,
                                 const char *component_id, const char *base_version,
                                 const char *candidate_file_path,
                                 char out_candidate_id[LE_ID_CAP], char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!e || !proposal_id || !component_id || !base_version || !candidate_file_path) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_candidate_args");
        return -1;
    }
    if (kind < LE_KIND_PROMPT || kind > LE_KIND_MODULE_PATCH) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_candidate_kind");
        return -1;
    }
    if (!find_proposal(e, proposal_id)) {
        if (err && err_cap) rsafe(err, err_cap, "unknown_proposal");
        return -1;
    }
    if (!is_safe_token(component_id) || is_protected_target(component_id)) {
        if (err && err_cap) rsafe(err, err_cap, "protected_or_invalid_component");
        return -1;
    }
    if (!is_safe_token(base_version)) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_base_version");
        return -1;
    }
    if (strstr(candidate_file_path, "..")) {
        if (err && err_cap) rsafe(err, err_cap, "path_escape_rejected");
        return -1;
    }
    const char *base = path_basename(candidate_file_path);
    if (!is_safe_token(base) || strlen(base) > 96 || is_protected_target(base)) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_or_protected_candidate_filename");
        return -1;
    }
    struct stat st;
#ifdef _WIN32
    if (stat(candidate_file_path, &st) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "candidate_file_missing");
        return -1;
    }
    if (!(st.st_mode & _S_IFREG)) {
        if (err && err_cap) rsafe(err, err_cap, "candidate_not_regular_file");
        return -1;
    }
#else
    if (lstat(candidate_file_path, &st) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "candidate_file_missing");
        return -1;
    }
    if (S_ISLNK(st.st_mode)) {
        if (err && err_cap) rsafe(err, err_cap, "symlink_candidate_rejected");
        return -1;
    }
    if (!S_ISREG(st.st_mode)) {
        if (err && err_cap) rsafe(err, err_cap, "candidate_not_regular_file");
        return -1;
    }
#endif
    if (e->candidate_count >= LE_MAX_CANDIDATES) {
        if (err && err_cap) rsafe(err, err_cap, "candidate_store_full");
        return -1;
    }
    int active = 0;
    for (int i = 0; i < e->candidate_count; ++i) {
        LilaCandidateState s = e->candidates[i].state;
        if (s == LE_CAND_PROPOSED || s == LE_CAND_ISOLATED || s == LE_CAND_EVALUATED || s == LE_CAND_APPROVED) active++;
    }
    if (active >= e->budget.max_concurrent) {
        if (err && err_cap) rsafe(err, err_cap, "concurrency_limit");
        return -1;
    }
    unsigned char *data = NULL; size_t len = 0;
    if (read_file(candidate_file_path, &data, &len) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "candidate_read_failed");
        return -1;
    }
    if (len == 0) {
        free(data);
        if (err && err_cap) rsafe(err, err_cap, "empty_candidate_artifact");
        return -1;
    }
    if (e->storage_used + (uint64_t)len * 2u > e->budget.storage_bytes) {
        free(data);
        if (err && err_cap) rsafe(err, err_cap, "storage_quota_exceeded");
        return -1;
    }
    LilaCandidate c;
    memset(&c, 0, sizeof(c));
    e->cand_seq++;
    snprintf(c.candidate_id, sizeof(c.candidate_id), "cand_%04d", e->cand_seq);
    rsafe(c.proposal_id, sizeof(c.proposal_id), proposal_id);
    c.kind = kind;
    rsafe(c.component_id, sizeof(c.component_id), component_id);
    rsafe(c.parent_version, sizeof(c.parent_version), base_version);
    c.created_ms = le_now_ms();
    /* base digest binds component + base version */
    char bsrc[256];
    snprintf(bsrc, sizeof(bsrc), "base|%s|%s", component_id, base_version);
    sha256_str(bsrc, c.base_digest);
    /* artifact digest */
    rt_sha256_hex(data, len, c.artifact_digest);
    /* candidate digest = H(kind|component|base|artifact bytes) */
    char prefix[256];
    int pl = snprintf(prefix, sizeof(prefix), "kind=%d|component=%s|base=%s|", (int)kind, component_id, base_version);
    if (pl <= 0 || (size_t)pl >= sizeof(prefix)) {
        free(data);
        if (err && err_cap) rsafe(err, err_cap, "candidate_metadata_too_long");
        return -1;
    }
    unsigned char *hbuf = (unsigned char *)malloc((size_t)pl + len);
    if (!hbuf) {
        free(data);
        if (err && err_cap) rsafe(err, err_cap, "out_of_memory");
        return -1;
    }
    memcpy(hbuf, prefix, (size_t)pl);
    memcpy(hbuf + pl, data, len);
    rt_sha256_hex(hbuf, (size_t)pl + len, c.candidate_digest);
    free(hbuf);
    /* copy evidence IDs from proposal */
    const LilaProposal *pr = find_proposal(e, proposal_id);
    if (pr) {
        c.evidence_count = pr->evidence_count;
        for (int i = 0; i < c.evidence_count; ++i)
            rsafe(c.evidence_ids[i], sizeof(c.evidence_ids[i]), pr->evidence_ids[i]);
    }
    /* paths */
    char croot[1024], cdir[1200], adir[1400], apath[1600];
    char wroot[1024], wdir[1200], wpath[1600];
    if (path_join(croot, sizeof(croot), e->root, "candidates") != 0 ||
        path_join(cdir, sizeof(cdir), croot, c.candidate_id) != 0 ||
        path_join(adir, sizeof(adir), cdir, "artifact") != 0) {
        free(data);
        if (err && err_cap) rsafe(err, err_cap, "path_too_long");
        return -1;
    }
    mkdir_p(adir);
    if (snprintf(apath, sizeof(apath), "%s/%s", adir, base) >= (int)sizeof(apath)) {
        free(data);
        if (err && err_cap) rsafe(err, err_cap, "path_too_long");
        return -1;
    }
    if (write_atomic(apath, data, len) != 0) {
        free(data);
        if (err && err_cap) rsafe(err, err_cap, "candidate_artifact_write_failed");
        return -1;
    }
    rsafe(c.content_path, sizeof(c.content_path), apath);
    /* isolated workspace copy */
    if (path_join(wroot, sizeof(wroot), e->root, "workspaces") != 0 ||
        path_join(wdir, sizeof(wdir), wroot, c.candidate_id) != 0) {
        free(data);
        if (err && err_cap) rsafe(err, err_cap, "path_too_long");
        return -1;
    }
    mkdir_p(wdir);
    if (snprintf(wpath, sizeof(wpath), "%s/%s", wdir, base) >= (int)sizeof(wpath)) {
        free(data);
        if (err && err_cap) rsafe(err, err_cap, "path_too_long");
        return -1;
    }
    if (write_atomic(wpath, data, len) != 0) {
        free(data);
        if (err && err_cap) rsafe(err, err_cap, "workspace_write_failed");
        return -1;
    }
    free(data);
    c.state = LE_CAND_ISOLATED;
    e->candidates[e->candidate_count++] = c;
    e->storage_used += (uint64_t)len * 2u;
    write_candidate_json(e, &c);
    index_append(e, "candidates", c.candidate_id);
    lineage_event(e, c.component_id, "candidate_created", c.proposal_id, c.candidate_id,
                  "", "", 0.0, "", "", c.parent_version, kind_name(kind));
    if (out_candidate_id) rsafe(out_candidate_id, LE_ID_CAP, c.candidate_id);
    return 0;
}

/* ------------------------------- R2 evaluate ------------------------------ */

static void count_outcome_tokens(const char *out, int *passed, int *failed, int *found) {
    *passed = 0; *failed = 0; *found = 0;
    static const char *const words[2] = { "passed", "failed" };
    for (int w = 0; w < 2; ++w) {
        const char *p = out;
        size_t wl = strlen(words[w]);
        while ((p = strstr(p, words[w])) != NULL) {
            const char *q = p;
            while (q > out && (q[-1] == ' ' || q[-1] == '\t')) --q;
            const char *end = q;
            while (q > out && isdigit((unsigned char)q[-1])) --q;
            if (q < end) {
                int val = atoi(q);
                if (w == 0) *passed += val; else *failed += val;
                *found = 1;
            }
            p += wl;
        }
    }
}

static int record_eval_result(LilaEvolveEngine *e, LilaCandidate *cand,
                              const char *suite_digest, const char *env_digest,
                              LilaEvalVerdict verdict, int total, int passed, int failed,
                              int rc, int timed_out, const char *outbuf,
                              const char *lineage_type, LilaEvalRecord *out_eval,
                              char *err, size_t err_cap) {
    double delta = (double)passed / (double)(total > 0 ? total : 1) - 1.0;
    if (verdict == LE_EVAL_PASS) delta = 0.0;

    LilaEvalRecord r;
    memset(&r, 0, sizeof(r));
    e->eval_seq++;
    snprintf(r.eval_id, sizeof(r.eval_id), "eval_%04d", e->eval_seq);
    e->evalrun_seq++;
    snprintf(r.eval_run_id, sizeof(r.eval_run_id), "evalrun-%llu-%d",
             (unsigned long long)le_now_ms(), e->evalrun_seq);
    rsafe(r.candidate_id, sizeof(r.candidate_id), cand->candidate_id);
    rsafe(r.baseline_version, sizeof(r.baseline_version), cand->parent_version);
    rsafe(r.baseline_digest, sizeof(r.baseline_digest), cand->base_digest);
    rsafe(r.candidate_version, sizeof(r.candidate_version), cand->candidate_id);
    rsafe(r.candidate_digest, sizeof(r.candidate_digest), cand->candidate_digest);
    rsafe(r.eval_suite_digest, sizeof(r.eval_suite_digest), suite_digest);
    rsafe(r.environment_digest, sizeof(r.environment_digest), env_digest);
    r.verdict = verdict;
    r.tests_total = total;
    r.tests_passed = passed;
    r.tests_failed = failed;
    r.regression_delta = delta;
    r.started_ms = le_now_ms();
    r.finished_ms = le_now_ms();
    /* deterministic eval digest (excludes run id/timestamps) */
    char canon[1024];
    int cn = snprintf(canon, sizeof(canon),
        "%s|%s|%s|%s|%s|%s|%d|%d|%d|%d|%.6f",
        r.candidate_digest, r.baseline_version, r.baseline_digest,
        r.eval_suite_digest, r.environment_digest, verdict_name(r.verdict),
        (int)r.verdict, r.tests_total, r.tests_passed, r.tests_failed, r.regression_delta);
    if (cn <= 0 || (size_t)cn >= sizeof(canon)) {
        if (err && err_cap) rsafe(err, err_cap, "eval_digest_canonicalization_failed");
        return -1;
    }
    rt_sha256_hex(canon, (size_t)cn, r.eval_digest);

    char eroot[1024], edir[1200], rpath[1400], epath[1400];
    if (path_join(eroot, sizeof(eroot), e->root, "evaluations") != 0 ||
        path_join(edir, sizeof(edir), eroot, r.eval_id) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "path_too_long");
        return -1;
    }
    mkdir_p(edir);
    if (path_join(rpath, sizeof(rpath), edir, "results.json") != 0 ||
        path_join(epath, sizeof(epath), edir, "evaluation.json") != 0) {
        if (err && err_cap) rsafe(err, err_cap, "path_too_long");
        return -1;
    }
    rsafe(r.results_path, sizeof(r.results_path), rpath);
    char esc_out[2048];
    json_esc(outbuf ? outbuf : "", esc_out, sizeof(esc_out));
    char results[4096];
    int rn = snprintf(results, sizeof(results),
        "{\"eval_id\":\"%s\",\"candidate_id\":\"%s\",\"eval_run_id\":\"%s\","
        "\"exit_code\":%d,\"timed_out\":%s,\"tests_total\":%d,\"tests_passed\":%d,"
        "\"tests_failed\":%d,\"verdict\":\"%s\",\"output_tail\":\"%s\"}",
        r.eval_id, r.candidate_id, r.eval_run_id, rc, timed_out ? "true" : "false",
        r.tests_total, r.tests_passed, r.tests_failed, verdict_name(r.verdict), esc_out);
    if (rn <= 0 || write_atomic(rpath, results, (size_t)rn) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "results_write_failed");
        return -1;
    }
    write_eval_json(e, &r);
    index_append(e, "evaluations", r.eval_id);
    e->evals[e->eval_count++] = r;
    cand->state = LE_CAND_EVALUATED;
    write_candidate_json(e, cand);
    lineage_event(e, cand->component_id, lineage_type ? lineage_type : "evaluated",
                  cand->proposal_id, cand->candidate_id,
                  r.eval_id, verdict_name(r.verdict), r.regression_delta, "", "", cand->parent_version,
                  r.eval_digest);
    if (out_eval) *out_eval = r;
    return 0;
}

static void build_env_digest(const LilaEvolveEngine *e, char out_digest[LE_DIGEST_CAP]) {
    char env_src[512];
#ifdef __VERSION__
    const char *compiler_version = __VERSION__;
#else
    const char *compiler_version = "c11-compiler";
#endif
    snprintf(env_src, sizeof(env_src), "env|os=generic|arch=%zu|compiler=%s|cflags=O3-std=c11|timeout=%u",
             sizeof(void *), compiler_version, e->budget.eval_timeout_ms);
    sha256_str(env_src, out_digest);
}

int lila_evolve_evaluate(LilaEvolveEngine *e, const char *candidate_id, const char *eval_cmd,
                         LilaEvalRecord *out_eval, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!e || !candidate_id || !eval_cmd || !eval_cmd[0]) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_evaluate_args");
        return -1;
    }
    if (strlen(eval_cmd) > 400) {
        if (err && err_cap) rsafe(err, err_cap, "eval_cmd_too_long");
        return -1;
    }
    LilaCandidate *cand = find_candidate_mut(e, candidate_id);
    if (!cand) {
        if (err && err_cap) rsafe(err, err_cap, "unknown_candidate");
        return -1;
    }
    if (cand->state == LE_CAND_PROMOTED || cand->state == LE_CAND_REJECTED || cand->state == LE_CAND_ROLLED_BACK) {
        if (err && err_cap) rsafe(err, err_cap, "candidate_not_evaluable_in_state");
        return -1;
    }
    if (e->eval_count >= LE_MAX_EVALS) {
        if (err && err_cap) rsafe(err, err_cap, "evaluation_store_full");
        return -1;
    }
    char wroot[1024], wdir[1200], artifact[1400];
    if (path_join(wroot, sizeof(wroot), e->root, "workspaces") != 0 ||
        path_join(wdir, sizeof(wdir), wroot, candidate_id) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "path_too_long");
        return -1;
    }
    mkdir_p(wdir);
    const char *base = path_basename(cand->content_path);
    if (snprintf(artifact, sizeof(artifact), "%s/%s", wdir, base) >= (int)sizeof(artifact)) {
        if (err && err_cap) rsafe(err, err_cap, "path_too_long");
        return -1;
    }
    if (!file_exists(artifact)) {
        unsigned char *copy = NULL; size_t clen = 0;
        if (read_file(cand->content_path, &copy, &clen) != 0) {
            if (err && err_cap) rsafe(err, err_cap, "workspace_artifact_missing");
            return -1;
        }
        int wrc = write_atomic(artifact, copy, clen);
        free(copy);
        if (wrc != 0) {
            if (err && err_cap) rsafe(err, err_cap, "workspace_restore_failed");
            return -1;
        }
    }
    char suite_src[640];
    snprintf(suite_src, sizeof(suite_src), "evalsuite|%s|nexora_evolve_suite_v1", eval_cmd);
    char suite_digest[LE_DIGEST_CAP], env_digest[LE_DIGEST_CAP];
    sha256_str(suite_src, suite_digest);
    build_env_digest(e, env_digest);

    int total = 1, passed = 0, failed = 0, rc = 0, timed_out = 0;
    LilaEvalVerdict verdict = LE_EVAL_ERROR;
    char outbuf[32769];
    outbuf[0] = '\0';
    {
        char cmdbuf[448];
        rsafe(cmdbuf, sizeof(cmdbuf), eval_cmd);
        char *argv[16];
        int argc = 0;
        char *sp = cmdbuf;
        while (*sp && argc < 15) {
            while (*sp == ' ' || *sp == '\t') ++sp;
            if (!*sp) break;
            argv[argc++] = sp;
            while (*sp && *sp != ' ' && *sp != '\t') ++sp;
            if (*sp) *sp++ = '\0';
        }
        argv[argc] = NULL;
        if (argc == 0) {
            if (err && err_cap) rsafe(err, err_cap, "empty_eval_command");
            return -1;
        }
        LilaExecRequest req;
        memset(&req, 0, sizeof(req));
        req.argv = (const char *const *)argv;
        req.cwd = wdir;
        req.timeout_ms = e->budget.eval_timeout_ms;
        req.max_bytes = 32768;
        req.mem_limit_mb = 512;
        req.require_bwrap = 0;
        LilaExecResult res;
        memset(&res, 0, sizeof(res));
        int erc = lila_sandbox_exec(&req, outbuf, sizeof(outbuf), &res);
        if (erc != 0) {
            rc = -1;
            verdict = LE_EVAL_ERROR;
            total = 1; passed = 0; failed = 1;
            snprintf(outbuf, sizeof(outbuf), "sandbox_exec_error=%d\n", erc);
        } else {
            rc = res.exit_code;
            timed_out = res.timed_out;
            int fp = 0, ff = 0, found = 0;
            count_outcome_tokens(outbuf, &fp, &ff, &found);
            if (found) {
                passed = fp; failed = ff;
                total = fp + ff;
                if (total <= 0) { total = 1; passed = rc == 0 ? 1 : 0; failed = rc == 0 ? 0 : 1; }
            } else {
                total = 1;
                passed = (rc == 0 && !timed_out) ? 1 : 0;
                failed = (rc == 0 && !timed_out) ? 0 : 1;
            }
            if (timed_out) verdict = LE_EVAL_ERROR;
            else if (rc == 0 && failed == 0) verdict = LE_EVAL_PASS;
            else verdict = LE_EVAL_FAIL;
        }
    }
    return record_eval_result(e, cand, suite_digest, env_digest, verdict,
                              total, passed, failed, rc, timed_out, outbuf,
                              "evaluated", out_eval, err, err_cap);
}

#ifndef _WIN32
static int is_safe_c_rel_path(const char *p) {
    if (!p || !p[0] || p[0] == '/') return 0;
    if (strstr(p, "..") != NULL) return 0;
    size_t n = strlen(p);
    if (n >= 240) return 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)p[i];
        if (!(isalnum(c) || c == '.' || c == '_' || c == '-' || c == '/')) return 0;
    }
    if (n >= 2 && strcmp(p + n - 2, ".c") == 0) return 1;
    if (n >= 2 && strcmp(p + n - 2, ".h") == 0) return 1;
    return 0;
}

static int is_vault_copy_file(const char *name) {
    if (!name || !name[0]) return 0;
    if (strcmp(name, "Makefile") == 0) return 1;
    size_t n = strlen(name);
    if (n >= 2 && strcmp(name + n - 2, ".c") == 0) return 1;
    if (n >= 2 && strcmp(name + n - 2, ".h") == 0) return 1;
    return 0;
}

static int copy_c_sources_tree(const char *src_dir, const char *dst_dir, int depth) {
    if (depth > 8) return 0;
    DIR *dp = opendir(src_dir);
    if (!dp) return -1;
    mkdir_p(dst_dir);
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        if (strcmp(de->d_name, ".git") == 0 || strcmp(de->d_name, "build") == 0 ||
            strcmp(de->d_name, "dist") == 0 || strcmp(de->d_name, "runs") == 0) continue;
        char sp[1400], tp[1400];
        if (snprintf(sp, sizeof(sp), "%s/%s", src_dir, de->d_name) >= (int)sizeof(sp) ||
            snprintf(tp, sizeof(tp), "%s/%s", dst_dir, de->d_name) >= (int)sizeof(tp)) continue;
        struct stat st;
        if (lstat(sp, &st) != 0 || S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            if (copy_c_sources_tree(sp, tp, depth + 1) != 0) { closedir(dp); return -1; }
        } else if (S_ISREG(st.st_mode) && is_vault_copy_file(de->d_name)) {
            unsigned char *buf = NULL; size_t blen = 0;
            if (read_file(sp, &buf, &blen) != 0) { closedir(dp); return -1; }
            int wrc = write_atomic(tp, buf, blen);
            free(buf);
            if (wrc != 0) { closedir(dp); return -1; }
        }
    }
    closedir(dp);
    return 0;
}

static void rm_rf_vault(const char *path, int depth) {
    if (!path || !path[0] || depth > 10) return;
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode)) {
        DIR *dp = opendir(path);
        if (dp) {
            struct dirent *de;
            while ((de = readdir(dp)) != NULL) {
                if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
                char cp[1400];
                if (snprintf(cp, sizeof(cp), "%s/%s", path, de->d_name) < (int)sizeof(cp)) {
                    rm_rf_vault(cp, depth + 1);
                }
            }
            closedir(dp);
        }
        rmdir(path);
    } else {
        unlink(path);
    }
}
#endif

int lila_evolve_evaluate_c_patch(LilaEvolveEngine *e, const char *candidate_id,
                                 const char *source_native_dir,
                                 const char *target_rel_path,
                                 const char *make_target,
                                 LilaEvalRecord *out_eval,
                                 char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
#ifdef _WIN32
    (void)e; (void)candidate_id; (void)source_native_dir;
    (void)target_rel_path; (void)make_target; (void)out_eval;
    if (err && err_cap) rsafe(err, err_cap, "c_patch_eval_posix_only");
    return -1;
#else
    if (!e || !candidate_id || !source_native_dir || !source_native_dir[0] || !target_rel_path) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_c_patch_args");
        return -1;
    }
    LilaCandidate *cand = find_candidate_mut(e, candidate_id);
    if (!cand) {
        if (err && err_cap) rsafe(err, err_cap, "unknown_candidate");
        return -1;
    }
    if (cand->kind != LE_KIND_MODULE_PATCH) {
        if (err && err_cap) rsafe(err, err_cap, "candidate_not_module_patch");
        return -1;
    }
    if (cand->state == LE_CAND_PROMOTED || cand->state == LE_CAND_REJECTED || cand->state == LE_CAND_ROLLED_BACK) {
        if (err && err_cap) rsafe(err, err_cap, "candidate_not_evaluable_in_state");
        return -1;
    }
    if (e->eval_count >= LE_MAX_EVALS) {
        if (err && err_cap) rsafe(err, err_cap, "evaluation_store_full");
        return -1;
    }
    if (!is_safe_c_rel_path(target_rel_path) ||
        is_protected_target(target_rel_path) ||
        icontains(target_rel_path, "lila_evolve")) {
        if (err && err_cap) rsafe(err, err_cap, "protected_or_invalid_c_target");
        return -1;
    }
    const char *mtarget = (make_target && make_target[0]) ? make_target : "test-new";
    if (strlen(mtarget) > 64) {
        if (err && err_cap) rsafe(err, err_cap, "make_target_too_long");
        return -1;
    }
    for (const char *mp = mtarget; *mp; ++mp) {
        unsigned char mc = (unsigned char)*mp;
        if (!(isalnum(mc) || mc == '_' || mc == '-' || mc == ' ')) {
            if (err && err_cap) rsafe(err, err_cap, "invalid_make_target");
            return -1;
        }
    }
    unsigned char *patch_bytes = NULL;
    size_t patch_len = 0;
    if (read_file(cand->content_path, &patch_bytes, &patch_len) != 0 || patch_len == 0) {
        free(patch_bytes);
        if (err && err_cap) rsafe(err, err_cap, "candidate_artifact_unreadable");
        return -1;
    }
    char actual_digest[LE_DIGEST_CAP];
    rt_sha256_hex(patch_bytes, patch_len, actual_digest);
    if (strcmp(actual_digest, cand->artifact_digest) != 0) {
        free(patch_bytes);
        if (err && err_cap) rsafe(err, err_cap, "candidate_digest_tampered");
        return -1;
    }

    char wroot[1024], wdir[1200], vault[1400], dst_file[1700];
    if (path_join(wroot, sizeof(wroot), e->root, "workspaces") != 0 ||
        path_join(wdir, sizeof(wdir), wroot, candidate_id) != 0 ||
        path_join(vault, sizeof(vault), wdir, "vault_native") != 0 ||
        snprintf(dst_file, sizeof(dst_file), "%s/%s", vault, target_rel_path) >= (int)sizeof(dst_file)) {
        free(patch_bytes);
        if (err && err_cap) rsafe(err, err_cap, "path_too_long");
        return -1;
    }
    rm_rf_vault(vault, 0);
    if (copy_c_sources_tree(source_native_dir, vault, 0) != 0) {
        free(patch_bytes);
        rm_rf_vault(vault, 0);
        if (err && err_cap) rsafe(err, err_cap, "vault_copy_failed");
        return -1;
    }
    /* Ensure parent directory of target_rel_path exists in source tree */
    {
        char parent[1700];
        rsafe(parent, sizeof(parent), dst_file);
        char *slash = strrchr(parent, '/');
        if (slash) *slash = '\0';
        struct stat pst;
        if (stat(parent, &pst) != 0 || !S_ISDIR(pst.st_mode)) {
            free(patch_bytes);
            rm_rf_vault(vault, 0);
            if (err && err_cap) rsafe(err, err_cap, "target_parent_dir_missing");
            return -1;
        }
    }
    if (write_atomic(dst_file, patch_bytes, patch_len) != 0) {
        free(patch_bytes);
        rm_rf_vault(vault, 0);
        if (err && err_cap) rsafe(err, err_cap, "vault_patch_write_failed");
        return -1;
    }
    free(patch_bytes);

    char mt_buf[80];
    rsafe(mt_buf, sizeof(mt_buf), mtarget);
    const char *argv[16];
    int argc = 0;
    argv[argc++] = "make";
    argv[argc++] = "-C";
    argv[argc++] = vault;
    char *sp = mt_buf;
    while (*sp && argc < 15) {
        while (*sp == ' ') ++sp;
        if (!*sp) break;
        argv[argc++] = sp;
        while (*sp && *sp != ' ') ++sp;
        if (*sp) *sp++ = '\0';
    }
    argv[argc] = NULL;
    if (argc <= 3) {
        rm_rf_vault(vault, 0);
        if (err && err_cap) rsafe(err, err_cap, "empty_make_target");
        return -1;
    }

    char suite_src[640], suite_digest[LE_DIGEST_CAP], env_digest[LE_DIGEST_CAP];
    snprintf(suite_src, sizeof(suite_src), "c_patch|%s|%s|nexora_r3_v1", target_rel_path, mtarget);
    sha256_str(suite_src, suite_digest);
    build_env_digest(e, env_digest);

    LilaExecRequest req;
    memset(&req, 0, sizeof(req));
    req.argv = argv;
    req.cwd = vault;
    req.timeout_ms = e->budget.eval_timeout_ms > 0 ? e->budget.eval_timeout_ms : 60000u;
    req.max_bytes = 32768;
    req.mem_limit_mb = 1024;
    req.require_bwrap = 0;
    LilaExecResult res;
    memset(&res, 0, sizeof(res));
    char outbuf[32769];
    outbuf[0] = '\0';
    int total = 1, passed = 0, failed = 0, rc = 0, timed_out = 0;
    LilaEvalVerdict verdict = LE_EVAL_ERROR;
    int erc = lila_sandbox_exec(&req, outbuf, sizeof(outbuf), &res);
    rm_rf_vault(vault, 0);
    if (erc != 0) {
        rc = -1;
        verdict = LE_EVAL_ERROR;
        total = 1; passed = 0; failed = 1;
        snprintf(outbuf, sizeof(outbuf), "sandbox_exec_error=%d\n", erc);
    } else {
        rc = res.exit_code;
        timed_out = res.timed_out;
        int fp = 0, ff = 0, found = 0;
        count_outcome_tokens(outbuf, &fp, &ff, &found);
        if (found) {
            passed = fp; failed = ff;
            total = fp + ff;
            if (total <= 0) { total = 1; passed = rc == 0 ? 1 : 0; failed = rc == 0 ? 0 : 1; }
        } else {
            total = 1;
            passed = (rc == 0 && !timed_out) ? 1 : 0;
            failed = (rc == 0 && !timed_out) ? 0 : 1;
        }
        if (timed_out) verdict = LE_EVAL_ERROR;
        else if (rc == 0 && failed == 0) verdict = LE_EVAL_PASS;
        else verdict = LE_EVAL_FAIL;
    }
    return record_eval_result(e, cand, suite_digest, env_digest, verdict,
                              total, passed, failed, rc, timed_out, outbuf,
                              "c_patch_evaluated", out_eval, err, err_cap);
#endif
}

/* --------------------------- approval binding ----------------------------- */

int lila_evolve_binding_build(const LilaCandidate *c, const LilaEvalRecord *ev, const char *scope,
                              uint64_t expires_ms, const char *owner_identity, const char *nonce,
                              LilaApprovalBinding *out, char out_hash[LE_DIGEST_CAP]) {
    if (!c || !ev || !out || !out_hash || !scope || !scope[0] || !owner_identity || !owner_identity[0] ||
        !nonce || !nonce[0] || expires_ms == 0) return -1;
    if (strlen(scope) >= sizeof(out->deployment_scope) || strlen(owner_identity) >= sizeof(out->owner_identity) ||
        strlen(nonce) >= sizeof(out->approval_nonce)) return -1;
    if (strchr(scope, '|') || strchr(owner_identity, '|') || strchr(nonce, '|')) return -1;
    if (strcmp(c->candidate_id, ev->candidate_id) != 0) return -1;
    if (strcmp(c->candidate_digest, ev->candidate_digest) != 0) return -1;
    if (ev->verdict != LE_EVAL_PASS) return -1;
    memset(out, 0, sizeof(*out));
    rsafe(out->candidate_digest, sizeof(out->candidate_digest), c->candidate_digest);
    rsafe(out->target_component, sizeof(out->target_component), c->component_id);
    rsafe(out->evaluation_digest, sizeof(out->evaluation_digest), ev->eval_digest);
    rsafe(out->evaluation_result, sizeof(out->evaluation_result), verdict_name(ev->verdict));
    rsafe(out->deployment_scope, sizeof(out->deployment_scope), scope);
    rsafe(out->approval_nonce, sizeof(out->approval_nonce), nonce);
    out->expires_ms = expires_ms;
    rsafe(out->owner_identity, sizeof(out->owner_identity), owner_identity);
    lila_evolve_binding_hash(out, out_hash);
    return out_hash[0] ? 0 : -1;
}

int lila_evolve_binding_verify(const LilaCandidate *c, const LilaEvalRecord *ev,
                               const LilaApprovalBinding *b, const char *expected_hash) {
    if (!c || !ev || !b || !expected_hash || !expected_hash[0]) return -1;
    if (strcmp(c->candidate_id, ev->candidate_id) != 0) return -1;
    if (strcmp(b->candidate_digest, c->candidate_digest) != 0) return -1;
    if (strcmp(b->target_component, c->component_id) != 0) return -1;
    if (strcmp(b->evaluation_digest, ev->eval_digest) != 0) return -1;
    if (strcmp(b->candidate_digest, ev->candidate_digest) != 0) return -1;
    if (ev->verdict != LE_EVAL_PASS || strcmp(b->evaluation_result, "pass") != 0) return -1;
    if (!b->deployment_scope[0] || !b->owner_identity[0] || !b->approval_nonce[0]) return -1;
    if (b->expires_ms <= le_now_ms()) return -1;
    char h[LE_DIGEST_CAP];
    lila_evolve_binding_hash(b, h);
    if (!h[0] || strcmp(h, expected_hash) != 0) return -1;
    return 0;
}

/* --------------------------- promotion tickets ---------------------------- */

static int ticket_find_existing(const LilaEvolveEngine *e, const char *ticket_id,
                                const char *nonce, const char *hash) {
    char dir[1024], ipath[1120], line[256];
    if (path_join(dir, sizeof(dir), e->root, "release_tickets") != 0) return 0;
    if (path_join(ipath, sizeof(ipath), dir, "index.tsv") != 0) return 0;
    FILE *ix = fopen(ipath, "rb");
    if (!ix) return 0;
    int found = 0;
    while (fgets(line, sizeof(line), ix) && !found) {
        index_trim(line);
        if (!line[0]) continue;
        char fname[96];
        snprintf(fname, sizeof(fname), "%s.json", line);
        char path[1200];
        if (path_join(path, sizeof(path), dir, fname) != 0) continue;
        unsigned char *buf = NULL; size_t len = 0;
        if (read_file(path, &buf, &len) != 0) continue;
        char tid[LE_ID_CAP] = {0}, tnonce[33] = {0}, thash[LE_DIGEST_CAP] = {0};
        (void)jget_str((const char *)buf, "ticket_id", tid, sizeof(tid));
        (void)jget_str((const char *)buf, "approval_nonce", tnonce, sizeof(tnonce));
        (void)jget_str((const char *)buf, "binding_hash", thash, sizeof(thash));
        free(buf);
        if (!tid[0]) rsafe(tid, sizeof(tid), line);
        if ((ticket_id && ticket_id[0] && strcmp(tid, ticket_id) == 0) ||
            (nonce && nonce[0] && strcmp(tnonce, nonce) == 0) ||
            (hash && hash[0] && strcmp(thash, hash) == 0)) found = 1;
    }
    fclose(ix);
    return found;
}

int lila_evolve_request_promotion(LilaEvolveEngine *e, const char *candidate_id, const char *eval_id,
                                  const LilaApprovalBinding *binding, const char *binding_hash,
                                  char out_release_ticket[LE_ID_CAP], char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!e || !candidate_id || !eval_id || !binding || !binding_hash || !binding_hash[0]) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_request_promotion_args");
        return -1;
    }
    LilaCandidate *c = find_candidate_mut(e, candidate_id);
    const LilaEvalRecord *ev = lila_evolve_find_eval(e, eval_id);
    if (!c || !ev) {
        if (err && err_cap) rsafe(err, err_cap, "unknown_candidate_or_eval");
        return -1;
    }
    if (strcmp(ev->candidate_id, candidate_id) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "eval_candidate_mismatch");
        return -1;
    }
    if (lila_evolve_binding_verify(c, ev, binding, binding_hash) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "approval_binding_invalid_or_expired");
        return -1;
    }
    char computed[LE_DIGEST_CAP];
    lila_evolve_binding_hash(binding, computed);
    if (strcmp(computed, binding_hash) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "binding_hash_mismatch");
        return -1;
    }
    if (ticket_find_existing(e, NULL, binding->approval_nonce, binding_hash)) {
        if (err && err_cap) rsafe(err, err_cap, "approval_nonce_or_binding_reused");
        return -1;
    }
    if (e->ticket_seq >= LE_MAX_TICKETS) {
        if (err && err_cap) rsafe(err, err_cap, "ticket_store_full");
        return -1;
    }
    LilaTicket t;
    memset(&t, 0, sizeof(t));
    do {
        e->ticket_seq++;
        snprintf(t.ticket_id, sizeof(t.ticket_id), "tick_%04d", e->ticket_seq);
    } while (ticket_find_existing(e, t.ticket_id, NULL, NULL));
    rsafe(t.candidate_id, sizeof(t.candidate_id), c->candidate_id);
    rsafe(t.eval_id, sizeof(t.eval_id), ev->eval_id);
    rsafe(t.proposal_id, sizeof(t.proposal_id), c->proposal_id);
    rsafe(t.component_id, sizeof(t.component_id), c->component_id);
    rsafe(t.parent_version, sizeof(t.parent_version), c->parent_version);
    rsafe(t.candidate_digest, sizeof(t.candidate_digest), c->candidate_digest);
    rsafe(t.artifact_digest, sizeof(t.artifact_digest), c->artifact_digest);
    rsafe(t.artifact_path, sizeof(t.artifact_path), c->content_path);
    rsafe(t.evaluation_digest, sizeof(t.evaluation_digest), ev->eval_digest);
    rsafe(t.evaluation_result, sizeof(t.evaluation_result), binding->evaluation_result);
    rsafe(t.deployment_scope, sizeof(t.deployment_scope), binding->deployment_scope);
    rsafe(t.approval_nonce, sizeof(t.approval_nonce), binding->approval_nonce);
    t.expires_ms = binding->expires_ms;
    rsafe(t.owner_identity, sizeof(t.owner_identity), binding->owner_identity);
    rsafe(t.binding_hash, sizeof(t.binding_hash), binding_hash);
    t.consumed = 0;
    t.created_ms = le_now_ms();
    write_ticket_json(e, &t);
    index_append(e, "release_tickets", t.ticket_id);
    c->state = LE_CAND_APPROVED;
    write_candidate_json(e, c);
    lineage_event(e, c->component_id, "approved", c->proposal_id, c->candidate_id,
                  ev->eval_id, "pass", ev->regression_delta, binding_hash, "", c->parent_version,
                  t.ticket_id);
    if (out_release_ticket) rsafe(out_release_ticket, LE_ID_CAP, t.ticket_id);
    return 0;
}

static int recompute_candidate_digest(const LilaCandidate *c, const unsigned char *data, size_t len,
                                      char out[LE_DIGEST_CAP]) {
    char prefix[256];
    int pl = snprintf(prefix, sizeof(prefix), "kind=%d|component=%s|base=%s|",
                      (int)c->kind, c->component_id, c->parent_version);
    if (pl <= 0 || (size_t)pl >= sizeof(prefix)) return -1;
    unsigned char *hbuf = (unsigned char *)malloc((size_t)pl + len);
    if (!hbuf) return -1;
    memcpy(hbuf, prefix, (size_t)pl);
    memcpy(hbuf + pl, data, len);
    rt_sha256_hex(hbuf, (size_t)pl + len, out);
    free(hbuf);
    return 0;
}

int lila_evolve_promote(LilaEvolveEngine *e, const char *ticket_id, const char *release_root,
                        int oia_verified, char out_version[LE_ID_CAP], char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!e || !ticket_id || !oia_verified) {
        if (err && err_cap) rsafe(err, err_cap, "oia_verification_required");
        return -1;
    }
    const char *rr = (release_root && release_root[0]) ? release_root : e->release_root;
    if (!rr || !rr[0]) {
        if (err && err_cap) rsafe(err, err_cap, "release_root_missing");
        return -1;
    }
    LilaTicket t;
    if (load_ticket_json(e, ticket_id, &t) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "ticket_not_found");
        return -1;
    }
    if (t.consumed) {
        if (err && err_cap) rsafe(err, err_cap, "ticket_already_consumed");
        return -1;
    }
    if (t.expires_ms <= le_now_ms()) {
        if (err && err_cap) rsafe(err, err_cap, "approval_expired");
        return -1;
    }
    LilaCandidate *c = find_candidate_mut(e, t.candidate_id);
    const LilaEvalRecord *ev = lila_evolve_find_eval(e, t.eval_id);
    if (!c || !ev) {
        if (err && err_cap) rsafe(err, err_cap, "ticket_references_missing_records");
        return -1;
    }
    LilaApprovalBinding b;
    memset(&b, 0, sizeof(b));
    rsafe(b.candidate_digest, sizeof(b.candidate_digest), t.candidate_digest);
    rsafe(b.target_component, sizeof(b.target_component), t.component_id);
    rsafe(b.evaluation_digest, sizeof(b.evaluation_digest), t.evaluation_digest);
    rsafe(b.evaluation_result, sizeof(b.evaluation_result), t.evaluation_result);
    rsafe(b.deployment_scope, sizeof(b.deployment_scope), t.deployment_scope);
    rsafe(b.approval_nonce, sizeof(b.approval_nonce), t.approval_nonce);
    b.expires_ms = t.expires_ms;
    rsafe(b.owner_identity, sizeof(b.owner_identity), t.owner_identity);
    if (lila_evolve_binding_verify(c, ev, &b, t.binding_hash) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "approval_binding_invalid");
        return -1;
    }
    if (strcmp(ev->eval_digest, t.evaluation_digest) != 0 ||
        strcmp(c->candidate_digest, t.candidate_digest) != 0 ||
        strcmp(ev->candidate_id, c->candidate_id) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "record_digest_mismatch");
        return -1;
    }
    unsigned char *art = NULL; size_t alen = 0;
    if (read_file(t.artifact_path, &art, &alen) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "candidate_artifact_unreadable");
        return -1;
    }
    char raw_digest[LE_DIGEST_CAP], composite[LE_DIGEST_CAP];
    rt_sha256_hex(art, alen, raw_digest);
    int rdc = recompute_candidate_digest(c, art, alen, composite);
    free(art);
    if (rdc != 0 || strcmp(raw_digest, t.artifact_digest) != 0 || strcmp(raw_digest, c->artifact_digest) != 0 ||
        strcmp(composite, c->candidate_digest) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "candidate_artifact_tampered");
        return -1;
    }
    char version[LE_ID_CAP];
    e->version_seq++;
    snprintf(version, sizeof(version), "v%llu-%d", (unsigned long long)(le_now_ms() / 1000ULL), e->version_seq);
    char rerr[192] = {0};
    if (lila_release_promote(rr, c->component_id, version, c->parent_version, c->candidate_id,
                             c->proposal_id, ev->eval_id, t.artifact_path, raw_digest,
                             ev->eval_digest, t.binding_hash, "oia:verified",
                             rerr, sizeof(rerr)) != 0) {
        if (err && err_cap) rsafe(err, err_cap, rerr[0] ? rerr : "release_promote_failed");
        return -1;
    }
    t.consumed = 1;
    write_ticket_json(e, &t);
    c->state = LE_CAND_PROMOTED;
    write_candidate_json(e, c);
    lineage_event(e, c->component_id, "promoted", c->proposal_id, c->candidate_id,
                  ev->eval_id, "pass", ev->regression_delta, t.binding_hash, version,
                  c->parent_version, ticket_id);
    if (out_version) rsafe(out_version, LE_ID_CAP, version);
    return 0;
}

int lila_evolve_record_rollback(LilaEvolveEngine *e, const char *component_id,
                                const char *from_version, const char *to_version,
                                char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!e || !component_id || !is_safe_token(component_id)) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_rollback_record_args");
        return -1;
    }
    lineage_event(e, component_id, "rolled_back", "", "", "", "", 0.0, "",
                  to_version ? to_version : "", from_version ? from_version : "",
                  "protected_release_rollback");
    return 0;
}

/* --------------------------------- JSON ----------------------------------- */

int lila_evolve_json(LilaEvolveEngine *e, char *out, size_t out_cap) {
    if (!e || !out || out_cap < 256) return -1;
    int active = 0;
    for (int i = 0; i < e->candidate_count; ++i) {
        LilaCandidateState s = e->candidates[i].state;
        if (s == LE_CAND_PROPOSED || s == LE_CAND_ISOLATED || s == LE_CAND_EVALUATED || s == LE_CAND_APPROVED) active++;
    }
    int n = snprintf(out, out_cap,
        "{\"engine\":\"lila_evolve\",\"budget\":{\"max_iterations\":%d,\"max_tokens\":%u,"
        "\"eval_timeout_ms\":%u,\"storage_bytes\":%llu,\"max_concurrent\":%d,"
        "\"require_oia_promote\":%d},\"proposals\":%d,\"candidates\":%d,\"evaluations\":%d,"
        "\"active_candidates\":%d,\"tickets\":%d,\"iterations\":%d,\"tokens_used\":%llu,"
        "\"storage_used_bytes\":%llu}",
        e->budget.max_iterations, e->budget.max_tokens, e->budget.eval_timeout_ms,
        (unsigned long long)e->budget.storage_bytes, e->budget.max_concurrent,
        e->budget.require_oia_promote, e->proposal_count, e->candidate_count,
        e->eval_count, active, e->ticket_seq, e->iterations,
        (unsigned long long)e->tokens_used, (unsigned long long)e->storage_used);
    return (n > 0 && (size_t)n < out_cap) ? n : -1;
}

int lila_evolve_lineage_json(const LilaEvolveEngine *e, const char *component_id,
                             char *out, size_t out_cap) {
    if (!e || !out || out_cap < 256) return -1;
    if (!component_id || !component_id[0]) component_id = "main";
    if (!is_safe_token(component_id)) return -1;
    char nodes[4096];
    rsafe(nodes, sizeof(nodes), "[]");
    if (e->release_root[0]) {
        char rel[8192];
        if (lila_release_lineage_json(e->release_root, component_id, rel, sizeof(rel)) > 0) {
            const char *p = strstr(rel, "\"nodes\":");
            if (p) {
                p += 8;
                const char *end = strrchr(p, '}');
                if (end && end > p) {
                    size_t l = (size_t)(end - p);
                    while (l > 0 && (p[l - 1] == ' ' || p[l - 1] == '\t' || p[l - 1] == '\n')) --l;
                    if (l > 0 && l < sizeof(nodes)) {
                        memcpy(nodes, p, l);
                        nodes[l] = '\0';
                    }
                }
            }
        }
    }
    size_t hdr = (size_t)snprintf(out, out_cap, "{\"component\":\"%s\",\"nodes\":", component_id);
    if (hdr >= out_cap) return -1;
    if (hdr + strlen(nodes) + 256 < out_cap) {
        memcpy(out + hdr, nodes, strlen(nodes));
        hdr += strlen(nodes);
    } else {
        memcpy(out + hdr, "[]", 2);
        hdr += 2;
    }
    size_t o = hdr + (size_t)snprintf(out + hdr, out_cap - hdr, ",\"events\":[");
    if (o >= out_cap) return -1;
    char lpath[1200];
    if (o < out_cap && path_join(lpath, sizeof(lpath), e->root, "lineage") == 0) {
        char fpath[1300], fname[96];
        snprintf(fname, sizeof(fname), "%s.jsonl", component_id);
        if (path_join(fpath, sizeof(fpath), lpath, fname) == 0) {
            FILE *f = fopen(fpath, "rb");
            if (f) {
                char line[2048];
                int first = 1;
                while (fgets(line, sizeof(line), f) && o + 2100 < out_cap) {
                    size_t ll = strlen(line);
                    while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = '\0';
                    if (ll == 0) continue;
                    o += (size_t)snprintf(out + o, out_cap - o, "%s%s", first ? "" : ",", line);
                    first = 0;
                }
                fclose(f);
            }
        }
    }
    if (o + 4 > out_cap) return -1;
    o += (size_t)snprintf(out + o, out_cap - o, "]}");
    return (o < out_cap) ? (int)o : -1;
}

static const LilaProposal *find_proposal_const(const LilaEvolveEngine *e, const char *proposal_id) {
    if (!e || !proposal_id || !proposal_id[0]) return NULL;
    for (int i = 0; i < e->proposal_count; ++i) {
        if (strcmp(e->proposals[i].id, proposal_id) == 0) return &e->proposals[i];
    }
    return NULL;
}

static void read_preview_snippet(const char *path, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!path || !path[0]) return;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    size_t max_r = (cap > 241) ? 240 : (cap - 1);
    char raw[256];
    size_t nr = fread(raw, 1, max_r, f);
    int more = (fgetc(f) != EOF);
    fclose(f);
    size_t o = 0;
    for (size_t i = 0; i < nr && o + 4 < cap; ++i) {
        unsigned char ch = (unsigned char)raw[i];
        if (ch == '\r' || ch == '\n' || ch == '\t') {
            if (o > 0 && out[o - 1] != ' ') out[o++] = ' ';
        } else if (ch >= 0x20u && ch < 0x7fu) {
            out[o++] = (char)ch;
        }
    }
    while (o > 0 && out[o - 1] == ' ') --o;
    if (more && o + 3 < cap) {
        out[o++] = '.'; out[o++] = '.'; out[o++] = '.';
    }
    out[o] = '\0';
}

int lila_evolve_promotion_brief(const LilaEvolveEngine *e, const char *candidate_id,
                                const char *eval_id, const char *scope,
                                char *out, size_t out_cap) {
    if (!e || !candidate_id || !eval_id || !out || out_cap < 128) return -1;
    const LilaCandidate *c = lila_evolve_find_candidate(e, candidate_id);
    const LilaEvalRecord *ev = lila_evolve_find_eval(e, eval_id);
    if (!c || !ev) return -1;
    const LilaProposal *p = find_proposal_const(e, c->proposal_id);
    char preview[256];
    read_preview_snippet(c->content_path, preview, sizeof(preview));
    const char *what_wrong = (p && p->failure_cluster[0]) ? p->failure_cluster : "Direct candidate (no linked failure cluster)";
    const char *hyp = (p && p->hypothesis[0]) ? p->hypothesis : "Improve component behavior and pass verification suite";
    const char *rb = c->parent_version[0] ? c->parent_version : "initial release (no prior version)";
    const char *sc = (scope && scope[0]) ? scope : "component";
    int n = snprintf(out, out_cap,
        "Promotion Brief (%s -> %s)\n"
        "- What went wrong: %s (%d evidence item(s))\n"
        "- What is changing: %s component '%s' (%s)\n"
        "- Proposed content preview: %s\n"
        "- Proof it worked: eval %s -> %s (%d/%d tests passed, %d failed, regression_delta=%.3f)\n"
        "- Safety & rollback: scope='%s', rollback target='%s', requires Owner OIA approval.",
        c->candidate_id, c->component_id,
        what_wrong, c->evidence_count,
        kind_name(c->kind), c->component_id, hyp,
        preview[0] ? preview : "(binary or empty artifact)",
        ev->eval_id, verdict_name(ev->verdict),
        ev->tests_passed, ev->tests_total, ev->tests_failed, ev->regression_delta,
        sc, rb);
    return (n > 0 && (size_t)n < out_cap) ? n : -1;
}

int lila_evolve_promotion_brief_json(const LilaEvolveEngine *e, const char *candidate_id,
                                     const char *eval_id, const char *scope,
                                     char *out, size_t out_cap) {
    if (!e || !candidate_id || !eval_id || !out || out_cap < 256) return -1;
    const LilaCandidate *c = lila_evolve_find_candidate(e, candidate_id);
    const LilaEvalRecord *ev = lila_evolve_find_eval(e, eval_id);
    if (!c || !ev) return -1;
    const LilaProposal *p = find_proposal_const(e, c->proposal_id);
    char summary[1536], preview[256];
    if (lila_evolve_promotion_brief(e, candidate_id, eval_id, scope, summary, sizeof(summary)) < 0) return -1;
    read_preview_snippet(c->content_path, preview, sizeof(preview));
    const char *what_wrong = (p && p->failure_cluster[0]) ? p->failure_cluster : "Direct candidate (no linked failure cluster)";
    const char *hyp = (p && p->hypothesis[0]) ? p->hypothesis : "Improve component behavior and pass verification suite";
    const char *rb = c->parent_version[0] ? c->parent_version : "initial_release";
    const char *sc = (scope && scope[0]) ? scope : "component";
    char esum[2048], ewrong[384], ehyp[640], eprev[384], ecomp[128], escope[64], erb[96];
    json_esc(summary, esum, sizeof(esum));
    json_esc(what_wrong, ewrong, sizeof(ewrong));
    json_esc(hyp, ehyp, sizeof(ehyp));
    json_esc(preview, eprev, sizeof(eprev));
    json_esc(c->component_id, ecomp, sizeof(ecomp));
    json_esc(sc, escope, sizeof(escope));
    json_esc(rb, erb, sizeof(erb));
    int n = snprintf(out, out_cap,
        "{\"candidate_id\":\"%s\",\"eval_id\":\"%s\",\"kind\":\"%s\",\"component_id\":\"%s\","
        "\"what_went_wrong\":\"%s\",\"evidence_count\":%d,\"hypothesis\":\"%s\","
        "\"change_preview\":\"%s\",\"eval_verdict\":\"%s\","
        "\"tests_passed\":%d,\"tests_total\":%d,\"tests_failed\":%d,"
        "\"regression_delta\":%.3f,\"scope\":\"%s\",\"rollback_target\":\"%s\","
        "\"requires_oia\":true,\"summary\":\"%s\"}",
        c->candidate_id, ev->eval_id, kind_name(c->kind), ecomp,
        ewrong, c->evidence_count, ehyp,
        eprev, verdict_name(ev->verdict),
        ev->tests_passed, ev->tests_total, ev->tests_failed,
        ev->regression_delta, escope, erb, esum);
    return (n > 0 && (size_t)n < out_cap) ? n : -1;
}

/* ------------------------ R4: post-task self-review ----------------------- */

int lila_evolve_post_task_review(LilaEvolveEngine *e, const LilaTaskReviewInput *in,
                                 uint64_t cooldown_ms, LilaTaskReviewResult *out,
                                 char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!e || !in || !in->objective[0]) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_review_args");
        return -1;
    }
    LilaTaskReviewResult res;
    memset(&res, 0, sizeof(res));
    uint64_t now = le_now_ms();
    if (cooldown_ms > 0 && e->last_review_ms > 0 && now >= e->last_review_ms &&
        (now - e->last_review_ms) < cooldown_ms) {
        rsafe(res.skip_reason, sizeof(res.skip_reason), "cooldown_active");
        rsafe(res.summary, sizeof(res.summary), "Post-task review skipped (cooldown active).");
        if (out) *out = res;
        return 0;
    }

    e->review_seq++;
    snprintf(res.review_id, sizeof(res.review_id), "rev_%04d", e->review_seq);

    const char *outcome = in->outcome[0] ? in->outcome : "unknown";
    const char *last_fail = in->last_failure[0] ? in->last_failure : "none";
    int has_failure = (strcmp(last_fail, "none") != 0);
    int not_verified = (strcmp(outcome, "verified") != 0);
    int multi_round_reflect = (in->rounds >= 3 && in->model_reflection[0] != '\0');
    int is_transient_net = (strstr(last_fail, "429") != NULL || strstr(last_fail, "quota") != NULL ||
                            strstr(in->trace_summary, "http_status_429") != NULL ||
                            strstr(in->trace_summary, "exceeded your current quota") != NULL);
    int is_trivial_chat = (in->rounds <= 1 && in->recoveries == 0 && !has_failure);
    int needs_proposal = !is_transient_net && !is_trivial_chat &&
                         ((in->recoveries > 0) || has_failure || not_verified || multi_round_reflect);

    if (!needs_proposal) {
        rsafe(res.skip_reason, sizeof(res.skip_reason),
              is_transient_net ? "transient_quota" : "clean_run");
        snprintf(res.summary, sizeof(res.summary),
                 "Review recorded (%s in %u/%u rounds, %u recoveries); no harness change proposed.",
                 outcome, in->rounds, in->max_rounds, in->recoveries);
    } else {
        char cluster[256];
        snprintf(cluster, sizeof(cluster), "%s:%s",
                 has_failure ? last_fail : outcome, outcome);
        /* Do not re-propose a failure cluster that the owner already rejected. */
        int already_rejected = 0;
        for (int pi = e->proposal_count - 1; pi >= 0; --pi) {
            if (strcmp(e->proposals[pi].failure_cluster, cluster) == 0) {
                char pst[32];
                /* Check decisions.tsv via inline lookup */
                char dir[1024], dpath[1200];
                rsafe(pst, sizeof(pst), "pending");
                if (path_join(dir, sizeof(dir), e->root, "PROPOSALS") == 0 &&
                    path_join(dpath, sizeof(dpath), dir, "decisions.tsv") == 0) {
                    FILE *df = fopen(dpath, "rb");
                    if (df) {
                        char ln[512];
                        while (fgets(ln, sizeof(ln), df)) {
                            char pid[LE_ID_CAP] = {0}, dst[32] = {0};
                            if (sscanf(ln, "%63[^\t\r\n]\t%31[^\t\r\n]", pid, dst) == 2 &&
                                strcmp(pid, e->proposals[pi].id) == 0 && dst[0]) {
                                rsafe(pst, sizeof(pst), dst);
                            }
                        }
                        fclose(df);
                    }
                }
                if (strcmp(pst, "rejected") == 0) { already_rejected = 1; break; }
            }
        }
        char hyp[512];
        if (in->model_reflection[0]) {
            snprintf(hyp, sizeof(hyp),
                     "Issue: '%.90s' failed (%.64s). Proposal: %.140s. Steps: 1. Test in sandbox -> 2. Verify behavior.",
                     in->objective, cluster, in->model_reflection);
        } else {
            const char *fix_target =
                (strcmp(last_fail, "invalid_args") == 0) ? "Fix tool argument schema/formatting or fallback parser." :
                (strcmp(last_fail, "target_not_found") == 0) ? "Re-acquire UI element & verify window focus before clicking." :
                "Tighten step postcondition check and recovery fallback.";
            snprintf(hyp, sizeof(hyp),
                     "Issue: '%.80s' %.24s (%u/%u rounds, error=%.48s). Proposal: %.90s Steps: 1. Reproduce in sandbox 2. Apply fix 3. Run behavioral test.",
                     in->objective, outcome, in->rounds, in->max_rounds, last_fail, fix_target);
        }
        char pid[LE_ID_CAP] = {0};
        char derr[128] = {0};
        if (already_rejected) {
            rsafe(res.skip_reason, sizeof(res.skip_reason), "previously_rejected");
            snprintf(res.summary, sizeof(res.summary),
                     "Review recorded (%s); skipped duplicate proposal (previously rejected).", cluster);
        } else if (lila_evolve_diagnose(e, cluster, res.review_id,
                                 "harness.execution.procedure", hyp,
                                 pid, derr, sizeof(derr)) == 0) {
            res.triggered = 1;
            rsafe(res.proposal_id, sizeof(res.proposal_id), pid);
            snprintf(res.summary, sizeof(res.summary),
                     "Logged proposal %s for %s (%u recoveries, %u/%u rounds); requires OIA before promotion.",
                     pid, cluster, in->recoveries, in->rounds, in->max_rounds);
        } else {
            rsafe(res.skip_reason, sizeof(res.skip_reason), derr[0] ? derr : "diagnose_skipped");
            snprintf(res.summary, sizeof(res.summary),
                     "Review recorded (%s), proposal skipped: %s.",
                     cluster, res.skip_reason);
        }
    }

    if (needs_proposal) e->last_review_ms = now;
    char rdir[1024], rpath[1200];
    if (path_join(rdir, sizeof(rdir), e->root, "reviews") == 0) {
        mkdir_p(rdir);
        if (path_join(rpath, sizeof(rpath), rdir, "reviews.jsonl") == 0) {
            char eobj[384], eout[64], efail[96], esum[640], eskip[96];
            json_esc(in->objective, eobj, sizeof(eobj));
            json_esc(outcome, eout, sizeof(eout));
            json_esc(last_fail, efail, sizeof(efail));
            json_esc(res.summary, esum, sizeof(esum));
            json_esc(res.skip_reason, eskip, sizeof(eskip));
            char line[2048];
            int ln = snprintf(line, sizeof(line),
                "{\"review_id\":\"%s\",\"ts_ms\":%llu,\"objective\":\"%s\",\"outcome\":\"%s\","
                "\"rounds\":%u,\"max_rounds\":%u,\"recoveries\":%u,\"last_failure\":\"%s\","
                "\"triggered\":%s,\"proposal_id\":\"%s\",\"skip_reason\":\"%s\",\"summary\":\"%s\"}\n",
                res.review_id, (unsigned long long)now, eobj, eout,
                in->rounds, in->max_rounds, in->recoveries, efail,
                res.triggered ? "true" : "false", res.proposal_id, eskip, esum);
            if (ln > 0 && (size_t)ln < sizeof(line)) {
                FILE *rf = fopen(rpath, "ab");
                if (rf) {
                    (void)fwrite(line, 1, (size_t)ln, rf);
                    fclose(rf);
                }
            }
        }
    }
    if (out) *out = res;
    return 0;
}

int lila_evolve_reviews_json(const LilaEvolveEngine *e, char *out, size_t out_cap) {
    if (!e || !out || out_cap < 64) return -1;
    char rdir[1024], rpath[1200];
    if (path_join(rdir, sizeof(rdir), e->root, "reviews") != 0 ||
        path_join(rpath, sizeof(rpath), rdir, "reviews.jsonl") != 0) return -1;
    FILE *f = fopen(rpath, "rb");
    if (!f) {
        return snprintf(out, out_cap, "{\"reviews\":[],\"count\":0}");
    }
    char lines[20][2048];
    int total = 0;
    char buf[2048];
    while (fgets(buf, sizeof(buf), f)) {
        size_t l = strlen(buf);
        while (l > 0 && (buf[l - 1] == '\n' || buf[l - 1] == '\r')) buf[--l] = '\0';
        if (l == 0) continue;
        rsafe(lines[total % 20], sizeof(lines[0]), buf);
        total++;
    }
    fclose(f);
    int count = total < 20 ? total : 20;
    int start = total < 20 ? 0 : (total % 20);
    size_t o = (size_t)snprintf(out, out_cap, "{\"reviews\":[");
    for (int i = 0; i < count && o + 64 < out_cap; ++i) {
        const char *ln = lines[(start + i) % 20];
        size_t ll = strlen(ln);
        if (o + ll + 32 >= out_cap) break;
        o += (size_t)snprintf(out + o, out_cap - o, "%s%s", i ? "," : "", ln);
    }
    o += (size_t)snprintf(out + o, out_cap - o, "],\"count\":%d}", total);
    return (o < out_cap) ? (int)o : -1;
}

static void proposal_decision_lookup(const LilaEvolveEngine *e, const char *proposal_id,
                                     char *out_status, size_t out_cap) {
    rsafe(out_status, out_cap, "pending");
    if (!e || !proposal_id || !proposal_id[0]) return;
    char dir[1024], dpath[1200];
    if (path_join(dir, sizeof(dir), e->root, "PROPOSALS") != 0 ||
        path_join(dpath, sizeof(dpath), dir, "decisions.tsv") != 0) return;
    FILE *f = fopen(dpath, "rb");
    if (!f) return;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        char id[LE_ID_CAP] = {0}, st[32] = {0};
        if (sscanf(line, "%63[^\t\r\n]\t%31[^\t\r\n]", id, st) == 2 &&
            strcmp(id, proposal_id) == 0 && st[0]) {
            rsafe(out_status, out_cap, st);
        }
    }
    fclose(f);
}

int lila_evolve_proposals_json(const LilaEvolveEngine *e, char *out, size_t out_cap) {
    if (!e || !out || out_cap < 64) return -1;
    int total = e->proposal_count;
    int pending = 0;
    size_t o = (size_t)snprintf(out, out_cap, "{\"proposals\":[");
    int start = total > 16 ? (total - 16) : 0;
    int emitted = 0;
    for (int i = total - 1; i >= start && o + 256 < out_cap; --i) {
        const LilaProposal *p = &e->proposals[i];
        char st[32], eid[128], ecl[512], ecomp[256], ehyp[1024];
        proposal_decision_lookup(e, p->id, st, sizeof(st));
        if (strcmp(st, "pending") == 0) pending++;
        json_esc(p->id, eid, sizeof(eid));
        json_esc(p->failure_cluster, ecl, sizeof(ecl));
        json_esc(p->proposed_component, ecomp, sizeof(ecomp));
        json_esc(p->hypothesis, ehyp, sizeof(ehyp));
        int n = snprintf(out + o, out_cap - o,
                         "%s{\"id\":\"%s\",\"failure_cluster\":\"%s\","
                         "\"component\":\"%s\",\"hypothesis\":\"%s\","
                         "\"status\":\"%s\",\"created_ms\":%llu}",
                         emitted ? "," : "", eid, ecl, ecomp, ehyp, st,
                         (unsigned long long)p->created_ms);
        if (n < 0 || o + (size_t)n + 64 >= out_cap) break;
        o += (size_t)n;
        emitted++;
    }
    /* Count any older pending proposals as well */
    for (int i = 0; i < start; ++i) {
        char st[32];
        proposal_decision_lookup(e, e->proposals[i].id, st, sizeof(st));
        if (strcmp(st, "pending") == 0) pending++;
    }
    o += (size_t)snprintf(out + o, out_cap - o, "],\"count\":%d,\"pending\":%d}", total, pending);
    return (o < out_cap) ? (int)o : -1;
}

int lila_evolve_decide_proposal(LilaEvolveEngine *e, const char *proposal_id,
                                const char *decision, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!e || !proposal_id || !is_safe_token(proposal_id) || !decision) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_proposal_decision_args");
        return -1;
    }
    const LilaProposal *p = find_proposal(e, proposal_id);
    if (!p) {
        if (err && err_cap) rsafe(err, err_cap, "proposal_not_found");
        return -1;
    }
    const char *norm = NULL;
    if (strcmp(decision, "approve") == 0 || strcmp(decision, "approved") == 0) norm = "approved";
    else if (strcmp(decision, "reject") == 0 || strcmp(decision, "rejected") == 0) norm = "rejected";
    if (!norm) {
        if (err && err_cap) rsafe(err, err_cap, "invalid_decision");
        return -1;
    }
    char dir[1024], dpath[1200];
    if (path_join(dir, sizeof(dir), e->root, "PROPOSALS") != 0 ||
        path_join(dpath, sizeof(dpath), dir, "decisions.tsv") != 0) {
        if (err && err_cap) rsafe(err, err_cap, "path_error");
        return -1;
    }
    FILE *f = fopen(dpath, "ab");
    if (!f) {
        if (err && err_cap) rsafe(err, err_cap, "decisions_open_failed");
        return -1;
    }
    fprintf(f, "%s\t%s\t%llu\n", proposal_id, norm, (unsigned long long)le_now_ms());
    fclose(f);
    lineage_event(e, p->proposed_component, norm, "", proposal_id, "", "", 0.0, "", "", "", norm);
    return 0;
}
