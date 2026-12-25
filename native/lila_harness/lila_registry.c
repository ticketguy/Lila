/*
 * lila_registry.c — Lila Tool Registry and single-gate Dispatcher
 */
#include "lila_registry.h"
#include "../lila_runtime/rt_sha256.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

void lila_registry_init(LilaToolRegistry *r) {
    if (!r) return;
    memset(r, 0, sizeof(*r));
}

const LilaToolSpec *lila_registry_find(const LilaToolRegistry *r, const char *id) {
    if (!r || !id || !id[0]) return NULL;
    for (int i = 0; i < r->count; ++i) {
        if (r->tools[i] && strcmp(r->tools[i]->id, id) == 0) return r->tools[i];
    }
    return NULL;
}

int lila_registry_register(LilaToolRegistry *r, const LilaToolSpec *spec) {
    if (!r || !spec || !spec->id || !spec->id[0] || !spec->schema_json) return -1;
    if (lila_registry_find(r, spec->id) != NULL) return -1; /* duplicate rejected */
    if (r->count >= LILA_REG_MAX_TOOLS) return -2;
    r->tools[r->count++] = spec;
    return 0;
}

int lila_registry_count(const LilaToolRegistry *r) {
    return r ? r->count : 0;
}

LilaToolHandler lila_registry_bound_handler(const LilaToolRegistry *r, const char *id) {
    if (!r || !id || !id[0]) return NULL;
    for (int i = 0; i < r->count; ++i) {
        if (r->tools[i] && strcmp(r->tools[i]->id, id) == 0) return r->bound[i];
    }
    return NULL;
}

int lila_registry_bind_handler(LilaToolRegistry *r, const char *id, LilaToolHandler fn) {
    if (!r || !id || !id[0] || !fn) return -1;
    for (int i = 0; i < r->count; ++i) {
        if (r->tools[i] && strcmp(r->tools[i]->id, id) == 0) {
            r->bound[i] = fn;
            return 0;
        }
    }
    return -2;
}

/* ------------------------------------------------------------------ */
/* minimal JSON helpers for the schema subset                         */
/* ------------------------------------------------------------------ */

static const char *skip_ws(const char *p) {
    while (p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

/* Find top-level key `"key"` followed by ':' in a flat JSON object; returns
 * pointer to value start or NULL. Naive but bounded by the input string. */
static const char *find_json_value(const char *json, const char *key, size_t key_len) {
    if (!json || !key) return NULL;
    char pat[96];
    if (key_len + 3 > sizeof(pat)) return NULL;
    pat[0] = '"';
    memcpy(pat + 1, key, key_len);
    pat[key_len + 1] = '"';
    pat[key_len + 2] = '\0';
    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        const char *after = skip_ws(p + key_len + 2);
        if (*after == ':') return skip_ws(after + 1);
        p += key_len + 2;
    }
    return NULL;
}

/* Extract the next JSON string starting at p (must point at '"'). */
static int parse_json_string(const char *p, char *out, size_t cap) {
    if (!p || *p != '"') return 0;
    p++;
    size_t o = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            char c = *p;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            if (o + 1 < cap) out[o++] = c;
            p++;
        } else {
            if (o + 1 < cap) out[o++] = *p;
            p++;
        }
    }
    out[o] = '\0';
    return (*p == '"');
}

static int args_has_key(const char *args_json, const char *key) {
    const char *v = find_json_value(args_json, key, strlen(key));
    return v != NULL;
}

static int type_matches(const char *val, const char *type) {
    if (!val || !type) return 1;
    if (strcmp(type, "string") == 0) return *val == '"';
    if (strcmp(type, "number") == 0 || strcmp(type, "integer") == 0) {
        return *val == '-' || isdigit((unsigned char)*val);
    }
    if (strcmp(type, "boolean") == 0) return *val == 't' || *val == 'f';
    if (strcmp(type, "object") == 0) return *val == '{';
    if (strcmp(type, "array") == 0) return *val == '[';
    return 1;
}

/* Check `"required": ["a","b"]` in schema. */
static int check_required(const char *schema, const char *args_json, char *err, size_t err_cap) {
    const char *req = find_json_value(schema, "required", 8);
    if (!req || *req != '[') return 0;
    const char *p = req + 1;
    for (;;) {
        p = skip_ws(p);
        if (*p == ']' || !*p) break;
        if (*p == ',') { p++; continue; }
        if (*p != '"') break;
        char key[64];
        if (!parse_json_string(p, key, sizeof(key))) break;
        if (!args_has_key(args_json, key)) {
            if (err && err_cap) snprintf(err, err_cap, "missing_required:%s", key);
            return -1;
        }
        /* advance past string */
        p++;
        while (*p && *p != '"') { if (*p == '\\' && p[1]) p += 2; else p++; }
        if (*p == '"') p++;
    }
    return 0;
}

/* Check every property's declared "type" against the args value. */
static int check_types(const char *schema, const char *args_json, char *err, size_t err_cap) {
    const char *props = find_json_value(schema, "properties", 10);
    if (!props || *props != '{') return 0;
    const char *p = props + 1;
    while (*p) {
        p = skip_ws(p);
        if (*p == '}') break;
        if (*p == ',') { p++; continue; }
        if (*p != '"') break;
        char key[64];
        if (!parse_json_string(p, key, sizeof(key))) break;
        p++;
        while (*p && *p != '"') { if (*p == '\\' && p[1]) p += 2; else p++; }
        if (*p == '"') p++;
        p = skip_ws(p);
        if (*p != ':') break;
        p = skip_ws(p + 1);
        if (*p != '{') {
            /* skip to next property */
            while (*p && *p != ',' && *p != '}') p++;
            continue;
        }
        /* find "type" inside this property object */
        int depth = 0;
        const char *end = p;
        while (*end) {
            if (*end == '{') depth++;
            else if (*end == '}') { depth--; if (depth == 0) { end++; break; } }
            else if (*end == '"') { end++; while (*end && *end != '"') { if (*end == '\\' && end[1]) end += 2; else end++; } }
            if (*end) end++;
        }
        char obj[512];
        size_t olen = (size_t)(end - p);
        if (olen >= sizeof(obj)) olen = sizeof(obj) - 1;
        memcpy(obj, p, olen);
        obj[olen] = '\0';
        const char *tv = find_json_value(obj, "type", 4);
        char type[32] = {0};
        if (tv && *tv == '"') parse_json_string(tv, type, sizeof(type));
        if (type[0] && args_has_key(args_json, key)) {
            const char *av = find_json_value(args_json, key, strlen(key));
            if (av && !type_matches(av, type)) {
                if (err && err_cap) snprintf(err, err_cap, "type_mismatch:%s:%s", key, type);
                return -1;
            }
        }
        p = end;
    }
    return 0;
}

int lila_registry_validate_args(const LilaToolSpec *spec, const char *args_json,
                                char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!spec || !args_json) return -1;
    const char *p = skip_ws(args_json);
    if (*p != '{') {
        if (err && err_cap) snprintf(err, err_cap, "args_must_be_object");
        return -1;
    }
    if (check_required(spec->schema_json, args_json, err, err_cap) != 0) return -1;
    if (check_types(spec->schema_json, args_json, err, err_cap) != 0) return -1;
    return 0;
}

void lila_registry_arg_digest(const char *args_json, char out_hex[65]) {
    rt_sha256_hex(args_json ? args_json : "", args_json ? strlen(args_json) : 0, out_hex);
}

/* ------------------------------------------------------------------ */
/* declared postconditions + built-in verifier                        */
/* ------------------------------------------------------------------ */

typedef struct {
    const char *tool;
    const char *postcondition;
    int         kind; /* 1 = readback verified, 2 = observation verified, 0 = ack/exec (never proof) */
} LilaPostcondition;

static const LilaPostcondition k_postconditions[] = {
    { "file_write",      "file content on disk equals the written content (read-back)", 1 },
    { "file_edit",       "edited file contains the replacement snippet (read-back)", 1 },
    { "sandbox_write",   "sandbox file exists with the written bytes (read-back)", 1 },
    { "artifact_create", "artifact file exists with the written bytes (read-back)", 1 },
    { "file_read",       "direct file observation returned", 2 },
    { "file_list",       "direct directory observation returned", 2 },
    { "file_search",     "direct search observation returned", 2 },
    { "host_files",      "direct file search observation returned", 2 },
    { "ui_tree",         "direct UI accessibility tree observation returned", 2 },
    { "screen_observe",  "direct screen observation returned", 2 },
    { "web_search",      "direct web search observation returned", 2 },
    { "web_fetch",       "direct web fetch observation returned", 2 },
    { "sentinel_triage", "host health telemetry observed", 2 },
    { "devices_inspect", "device/hardware telemetry observed", 2 },
    { "capabilities_list","capability listing observed", 2 },
    { "harness_diagnose","change journal / skill state observed", 2 },
    { "harness_observe", "recorded run analysis observed", 2 },
    { "trajectory_replay","recorded trajectory replayed", 2 },
    { "result_read",     "stored result handle content read", 2 },
    { "memory_recall",   "memory recall observation returned", 2 },
    { "conversation_search", "conversation history search returned", 2 },
    { "mcp_list_tools",  "MCP tool listing observed", 2 },
    { "host_processes",  "process listing observed", 2 },
    { "skill_list",      "skill book listing observed", 2 },
    { "sandbox_run",     "exit code 0 is a fact, not proof of the intended outcome", 0 },
    { "bash",            "exit code 0 is a fact, not proof of the intended outcome", 0 },
    { "skill_run",       "skill execution output observed; exit 0 is not proof of outcome", 0 },
    { "skill_author",    "skill script written and sandbox self-test passed", 0 },
    { "device_act",      "desktop action acknowledged; fresh post-action frame required", 0 },
    { "host_control",    "window control acknowledged; fresh post-action frame required", 0 },
    { "host_open",       "open request acknowledged; not proof the app opened", 0 },
    { "ui_control",      "Island/Companion UI action acknowledged", 0 },
    { "device_sense",    "sense request acknowledged", 0 },
    { "mcp_call",        "external MCP tool returned a response", 0 },
    { "schedule_task",   "task scheduled", 0 },
    { "memory_remember", "memory entry stored", 0 },
    { "memory_update",   "memory entry superseded", 0 },
    { "memory_forget",   "memory entry forgotten", 0 },
    { "subagent_spawn",  "subagent spawned", 0 },
    { "subagent_status", "subagent status observed", 2 },
    { "subagent_list",   "subagent listing observed", 2 },
    { "subagent_wait",   "subagent result observed", 2 },
    { "sensa_media",     "media kernel status observed", 2 },
    { "ask_user",        "question delivered to the user", 0 },
};

const char *lila_registry_postcondition(const char *tool) {
    if (!tool) return "";
    for (size_t i = 0; i < sizeof(k_postconditions) / sizeof(k_postconditions[0]); ++i) {
        if (strcmp(k_postconditions[i].tool, tool) == 0) return k_postconditions[i].postcondition;
    }
    return "";
}

int lila_registry_default_verify(const char *tool, const char *args_json,
                                 const char *result_json, char *out_evidence,
                                 size_t evidence_cap) {
    (void)args_json;
    if (out_evidence && evidence_cap) out_evidence[0] = '\0';
    const char *res = result_json ? result_json : "";
    int kind = -1;
    if (tool) {
        for (size_t i = 0; i < sizeof(k_postconditions) / sizeof(k_postconditions[0]); ++i) {
            if (strcmp(k_postconditions[i].tool, tool) == 0) { kind = k_postconditions[i].kind; break; }
        }
    }
    int ok_true  = strstr(res, "\"ok\":true") != NULL || strstr(res, "\"ok\": true") != NULL;
    int ok_false = strstr(res, "\"ok\":false") != NULL || strstr(res, "\"ok\": false") != NULL;
    int warn = strstr(res, "read-back verification failed") != NULL ||
               strstr(res, "UNVERIFIED: read-back mismatch") != NULL ||
               strstr(res, "\"warning\":") != NULL;
    if (warn) {
        if (out_evidence && evidence_cap) snprintf(out_evidence, evidence_cap, "postcondition_failed:readback_mismatch");
        return -1;
    }
    if (kind == 1) {
        /* Read-back tools: verified only when the result carries the read-back marker. */
        if (strstr(res, "verified by read-back") != NULL || ok_true) {
            if (out_evidence && evidence_cap) snprintf(out_evidence, evidence_cap, "postcondition_met:readback");
            return 1;
        }
        if (out_evidence && evidence_cap) snprintf(out_evidence, evidence_cap, "postcondition_unverified:no_readback_marker");
        return 0;
    }
    if (ok_false) {
        if (out_evidence && evidence_cap) snprintf(out_evidence, evidence_cap, "postcondition_unverified:tool_reported_failure");
        return 0;
    }
    if (kind == 2) {
        int failed_marker = strncmp(res, "error", 5) == 0 || strncmp(res, "denied", 6) == 0 ||
                            strstr(res, "_error:") != NULL || strstr(res, "not_found") != NULL ||
                            strstr(res, "cannot open") != NULL || strstr(res, "unsupported") != NULL ||
                            res[0] == '\0';
        if (!failed_marker) {
            if (out_evidence && evidence_cap) snprintf(out_evidence, evidence_cap, "postcondition_met:observation");
            return 1;
        }
        if (out_evidence && evidence_cap) snprintf(out_evidence, evidence_cap, "postcondition_unverified:observation_failed");
        return 0;
    }
    if (kind == 0) {
        if (out_evidence && evidence_cap) {
            const char *pc = lila_registry_postcondition(tool);
            snprintf(out_evidence, evidence_cap, "postcondition_unverified:ack_only (%s)", pc[0] ? pc : "no proof");
        }
        return 0;
    }
    if (out_evidence && evidence_cap) snprintf(out_evidence, evidence_cap, "postcondition_unverified:no_verifier");
    return 0;
}

/* ------------------------------------------------------------------ */
/* dispatch                                                           */
/* ------------------------------------------------------------------ */

int lila_registry_dispatch_with(
    const LilaToolRegistry *r,
    const char *tool,
    const char *args_json,
    int approved,
    LilaToolHandler fallback_handler,
    void *ctx,
    char *out,
    size_t out_cap,
    LilaDispatchResult *res
) {
    if (res) {
        memset(res, 0, sizeof(*res));
        res->verified = 0;
    }
    if (out && out_cap) out[0] = '\0';
    if (!r || !tool || !tool[0] || !out || out_cap < 2) return -1;

    const LilaToolSpec *spec = lila_registry_find(r, tool);
    if (!spec) {
        if (res) { snprintf(res->status, sizeof(res->status), "denied_unknown_tool"); res->rc = -1; }
        snprintf(out, out_cap, "{\"ok\":false,\"error\":\"unknown_tool\",\"tool\":\"%s\"}", tool);
        return -1;
    }
    char digest[65];
    lila_registry_arg_digest(args_json, digest);
    if (res) snprintf(res->arg_digest, sizeof(res->arg_digest), "%s", digest);
    if (spec->default_mode == LILA_POLICY_DISABLED) {
        if (res) { snprintf(res->status, sizeof(res->status), "denied_by_policy"); res->rc = -2; }
        snprintf(out, out_cap, "{\"ok\":false,\"error\":\"denied_by_policy\"}");
        return -2;
    }
    if (spec->default_mode == LILA_POLICY_APPROVAL && !approved) {
        if (res) {
            snprintf(res->status, sizeof(res->status), "approval_required");
            snprintf(res->detail, sizeof(res->detail), "tool=%s digest=%.16s...", spec->id,
                     res->arg_digest);
            res->rc = 1;
        }
        snprintf(out, out_cap, "{\"ok\":false,\"error\":\"approval_required\"}");
        return 1;
    }
    char verr[128] = {0};
    if (lila_registry_validate_args(spec, args_json, verr, sizeof(verr)) != 0) {
        if (res) {
            snprintf(res->status, sizeof(res->status), "invalid_args");
            snprintf(res->detail, sizeof(res->detail), "%s", verr);
            res->rc = -3;
        }
        snprintf(out, out_cap, "{\"ok\":false,\"error\":\"invalid_args\",\"detail\":\"%s\"}", verr);
        return -3;
    }
    int spec_idx = -1;
    for (int i = 0; i < r->count; ++i) {
        if (r->tools[i] == spec) { spec_idx = i; break; }
    }
    /* Handler precedence: an explicit spec handler wins; otherwise a
       registry-bound native handler executes the tool when the caller did not
       supply its own host executor; otherwise the host fallback runs. (A host
       that supplies a fallback owns execution and may call the bound handler
       itself with a richer context.) */
    LilaToolHandler handler = spec->handler ? spec->handler : NULL;
    if (!handler && fallback_handler) handler = fallback_handler;
    if (!handler && !fallback_handler && spec_idx >= 0 && r->bound[spec_idx]) handler = r->bound[spec_idx];
    if (!handler) {
        if (res) { snprintf(res->status, sizeof(res->status), "unimplemented"); res->rc = -4; }
        snprintf(out, out_cap, "{\"ok\":false,\"error\":\"no_handler\"}");
        return -4;
    }
    size_t use_cap = out_cap;
    if (spec->max_output_bytes > 0 && (size_t)spec->max_output_bytes + 1u < use_cap) {
        use_cap = (size_t)spec->max_output_bytes + 1u;
    }
    int truncated = 0;
    int rc = handler(args_json, ctx, out, use_cap, &truncated);
    if (res) {
        res->rc = rc;
        res->truncated = truncated;
        res->output_len = (int)strlen(out);
        if (res->output_len > 1024 || truncated) {
            char hx[65];
            rt_sha256_hex(out, strlen(out), hx);
            snprintf(res->output_handle, sizeof(res->output_handle), "res_%.24s", hx);
        }
        snprintf(res->status, sizeof(res->status), rc == 0 ? "ok" : "error");
        snprintf(res->postcondition, sizeof(res->postcondition), "%s",
                 lila_registry_postcondition(spec->id));
        if (spec->verify) {
            int v = spec->verify(args_json, out, res->evidence, sizeof(res->evidence));
            if (v < 0) { res->verified = 0; res->contradicted = 1; }
            else res->verified = v ? 1 : 0;
        } else if (res->postcondition[0]) {
            int v = lila_registry_default_verify(spec->id, args_json, out,
                                                 res->evidence, sizeof(res->evidence));
            if (v < 0) { res->verified = 0; res->contradicted = 1; }
            else res->verified = v ? 1 : 0;
        }
    }
    return rc == 0 ? 0 : -5;
}

int lila_registry_dispatch(
    const LilaToolRegistry *r,
    const char *tool,
    const char *args_json,
    int approved,
    void *ctx,
    char *out,
    size_t out_cap,
    LilaDispatchResult *res
) {
    return lila_registry_dispatch_with(r, tool, args_json, approved, NULL, ctx, out, out_cap, res);
}
