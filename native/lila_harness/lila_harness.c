/*
 * lila_harness.c — Standalone Pure-C11 Lila Harness (Tools, One-Use Approvals, Traces)
 */

#include "lila_harness.h"
#include "../lila_sandbox/lila_sandbox.h"
#include "../lila_system/lila_system.h"
#include "../lila_hal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#  include <dirent.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

static int sanitize_sandbox_name(const char *raw, char *out, size_t cap) {
    if (!raw || !raw[0] || !out || cap < 8) return -1;
    if (strstr(raw, "..")) return -1;
    size_t o = 0;
    for (const char *p = raw; *p && o + 1 < cap; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c == '/' || c == '\\' || c == ':' || c < 0x20u) return -1;
        out[o++] = (char)c;
    }
    out[o] = '\0';
    return (o > 0) ? 0 : -1;
}

static void ensure_dir_tree(const char *path) {
#ifndef _WIN32
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0700);
            *p = '/';
        }
    }
    mkdir(tmp, 0700);
#else
    (void)path;
#endif
}

static void get_lila_sub_dir(const char *sub, char *out, size_t cap) {
    const char *home = getenv("HOME");
    if (!home || !home[0]) home = "/tmp";
    snprintf(out, cap, "%s/.local/share/lila/%s", home, sub);
    ensure_dir_tree(out);
}

void lila_harness_init(LilaHarness *h) {
    if (h) memset(h, 0, sizeof(*h));
}

void lila_harness_translate_path(const char *in_path, char *out_path, size_t out_cap) {
    if (!in_path || !out_path || out_cap == 0) return;
#ifndef _WIN32
    if (isalpha((unsigned char)in_path[0]) && in_path[1] == ':' &&
        (in_path[2] == '\\' || in_path[2] == '/')) {
        char drive = (char)tolower((unsigned char)in_path[0]);
        size_t o = (size_t)snprintf(out_path, out_cap, "/mnt/%c/", drive);
        for (const char *p = in_path + 3; *p && o + 1 < out_cap; ++p) {
            out_path[o++] = (*p == '\\') ? '/' : *p;
        }
        out_path[o] = '\0';
        return;
    }
#endif
    snprintf(out_path, out_cap, "%s", in_path);
}

static void record_trace(LilaHarness *h, const char *tool, const char *status,
                         int verified, int exit_code, uint64_t duration_ms) {
    if (!h) return;
    if (h->trace_count >= LILA_HARNESS_MAX_TRACES) {
        memmove(&h->traces[0], &h->traces[1], sizeof(LilaTraceEntry) * (LILA_HARNESS_MAX_TRACES - 1));
        h->trace_count = LILA_HARNESS_MAX_TRACES - 1;
    }
    LilaTraceEntry *t = &h->traces[h->trace_count++];
    memset(t, 0, sizeof(*t));
    t->seq          = ++h->trace_seq;
    t->timestamp_ms = lila_hal_now_ms();
    t->verified     = verified;
    t->exit_code    = exit_code;
    t->duration_ms  = duration_ms;
    snprintf(t->tool,   sizeof(t->tool),   "%s", tool ? tool : "");
    snprintf(t->status, sizeof(t->status), "%s", status ? status : "");
}

static int exec_tool_now(LilaHarness *h, const char *tool, const char *target_arg,
                         const char *content_arg, char *out_buf, size_t out_cap) {
    uint64_t t0 = lila_hal_now_ms();
    if (out_buf && out_cap) out_buf[0] = '\0';

    if (strcmp(tool, "sentinel_triage") == 0) {
        LilaSentinelSnapshot snap;
        lila_sentinel_collect("/", &snap);
        lila_sentinel_json(&snap, out_buf, out_cap);
        record_trace(h, tool, "ok", 1, 0, lila_hal_now_ms() - t0);
        return 0;
    }

    if (strcmp(tool, "artifact_create") == 0 || strcmp(tool, "sandbox_write") == 0) {
        char safe_name[128] = {0};
        if (sanitize_sandbox_name(target_arg, safe_name, sizeof(safe_name)) != 0) {
            snprintf(out_buf, out_cap, "invalid_sandbox_filename");
            record_trace(h, tool, "denied", 0, -1, lila_hal_now_ms() - t0);
            return -1;
        }
        int is_art = (strcmp(tool, "artifact_create") == 0);
        char dir[384], full_path[512];
        get_lila_sub_dir(is_art ? "artifacts" : "sandbox_work", dir, sizeof(dir));
        snprintf(full_path, sizeof(full_path), "%s/%s", dir, safe_name);
        FILE *f = fopen(full_path, "wb");
        if (!f) {
            snprintf(out_buf, out_cap, "%s_error: cannot write %s", tool, full_path);
            record_trace(h, tool, "error", 0, -1, lila_hal_now_ms() - t0);
            return -1;
        }
        const char *data = content_arg ? content_arg : "";
        size_t wn = fwrite(data, 1, strlen(data), f);
        fclose(f);
        if (is_art) {
            char win_path[560];
            snprintf(win_path, sizeof(win_path), "\\\\wsl.localhost\\Ubuntu-24.04%s", full_path);
            for (char *p = win_path + 26; *p; ++p) if (*p == '/') *p = '\\';
            snprintf(out_buf, out_cap,
                     "{\"ok\":true,\"name\":\"%s\",\"bytes\":%zu,\"path\":\"%s\",\"win_path\":\"%s\"}",
                     safe_name, wn, full_path, win_path);
        } else {
            snprintf(out_buf, out_cap, "{\"ok\":true,\"file\":\"%s\",\"bytes\":%zu,\"sandbox_dir\":\"%s\"}",
                     safe_name, wn, dir);
        }
        record_trace(h, tool, "ok", 1, 0, lila_hal_now_ms() - t0);
        return 0;
    }

    if (strcmp(tool, "sandbox_run") == 0) {
        if (!target_arg || !target_arg[0]) {
            record_trace(h, tool, "error", 0, -1, 0);
            return -1;
        }
        char sbox_dir[384];
        get_lila_sub_dir("sandbox_work", sbox_dir, sizeof(sbox_dir));
        char copy[512];
        snprintf(copy, sizeof(copy), "%s", target_arg);
        const char *argv[32];
        int argc = 0;
        char *p = copy;
        while (*p && argc < 31) {
            while (*p == ' ' || *p == '\t') p++;
            if (!*p) break;
            argv[argc++] = p;
            while (*p && *p != ' ' && *p != '\t') p++;
            if (*p) *p++ = '\0';
        }
        argv[argc] = NULL;
        if (argc == 0) return -1;

        LilaExecRequest req = { argv, sbox_dir, 10000u, out_cap > 1 ? (out_cap - 1) : 0, 512u, 0 };
        LilaExecResult res;
        int rc = lila_sandbox_exec(&req, out_buf, out_cap, &res);
        record_trace(h, tool, (rc == 0 && res.exit_code == 0 && !res.timed_out) ? "ok" : "error",
                     (rc == 0 && res.exit_code == 0) ? 1 : 0, res.exit_code, res.duration_ms);
        return (rc == 0 && res.exit_code == 0) ? 0 : -1;
    }

    if (strcmp(tool, "file_read") == 0) {
        if (!target_arg || !target_arg[0]) { record_trace(h, tool, "error", 0, -1, 0); return -1; }
        char path[512];
        lila_harness_translate_path(target_arg, path, sizeof(path));
        FILE *f = fopen(path, "rb");
        if (!f) {
            snprintf(out_buf, out_cap, "file_read_error: cannot open %s", path);
            record_trace(h, tool, "error", 0, -1, lila_hal_now_ms() - t0);
            return -1;
        }
        size_t cap = (out_cap > 4096) ? 4096 : (out_cap - 1);
        char *raw = (char *)malloc(cap + 1);
        if (!raw) { fclose(f); return -1; }
        size_t n = fread(raw, 1, cap, f);
        raw[n] = '\0';
        fclose(f);
        int det = 0;
        lila_sandbox_redact_secrets(raw, out_buf, out_cap, &det);
        free(raw);
        record_trace(h, tool, "ok", 1, 0, lila_hal_now_ms() - t0);
        return 0;
    }

    if (strcmp(tool, "file_list") == 0) {
#ifndef _WIN32
        char path[512];
        lila_harness_translate_path((target_arg && target_arg[0]) ? target_arg : ".", path, sizeof(path));
        DIR *dir = opendir(path);
        if (!dir) {
            snprintf(out_buf, out_cap, "file_list_error: cannot open %s", path);
            record_trace(h, tool, "error", 0, -1, lila_hal_now_ms() - t0);
            return -1;
        }
        size_t o = 0;
        int cnt = 0;
        struct dirent *ent;
        while ((ent = readdir(dir)) != NULL && cnt < 100 && o + 80 < out_cap) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            o += (size_t)snprintf(out_buf + o, out_cap - o, "%s\n", ent->d_name);
            cnt++;
        }
        closedir(dir);
        record_trace(h, tool, "ok", 1, 0, lila_hal_now_ms() - t0);
        return 0;
#else
        snprintf(out_buf, out_cap, "file_list unsupported on this target");
        return -1;
#endif
    }

    if (strcmp(tool, "file_write") == 0) {
        if (!target_arg || !target_arg[0]) return -1;
        char path[512];
        lila_harness_translate_path(target_arg, path, sizeof(path));
        FILE *f = fopen(path, "wb");
        if (!f) {
            snprintf(out_buf, out_cap, "file_write_error: cannot write %s", path);
            record_trace(h, tool, "error", 0, -1, lila_hal_now_ms() - t0);
            return -1;
        }
        const char *data = content_arg ? content_arg : "";
        size_t wn = fwrite(data, 1, strlen(data), f);
        fclose(f);
        snprintf(out_buf, out_cap, "wrote %zu bytes to %s", wn, path);
        record_trace(h, tool, "ok", 1, 0, lila_hal_now_ms() - t0);
        return 0;
    }

    if (strcmp(tool, "bash") == 0 || strcmp(tool, "run_command") == 0) {
        if (!target_arg || !target_arg[0]) return -1;
        /* Parse simple whitespace-delimited fixed argv (never spawns /bin/sh unless explicitly requested!) */
        char copy[512];
        snprintf(copy, sizeof(copy), "%s", target_arg);
        const char *argv[32];
        int argc = 0;
        char *p = copy;
        while (*p && argc < 31) {
            while (*p == ' ' || *p == '\t') p++;
            if (!*p) break;
            argv[argc++] = p;
            while (*p && *p != ' ' && *p != '\t') p++;
            if (*p) *p++ = '\0';
        }
        argv[argc] = NULL;
        if (argc == 0) return -1;

        LilaExecRequest req = { argv, NULL, 10000u, out_cap > 1 ? (out_cap - 1) : 0, 512u, 0 };
        LilaExecResult res;
        int rc = lila_sandbox_exec(&req, out_buf, out_cap, &res);
        record_trace(h, tool, (rc == 0 && res.exit_code == 0 && !res.timed_out) ? "ok" : "error",
                     (rc == 0 && res.exit_code == 0) ? 1 : 0, res.exit_code, res.duration_ms);
        return (rc == 0 && res.exit_code == 0) ? 0 : -1;
    }

    snprintf(out_buf, out_cap, "unsupported_tool: %s", tool);
    record_trace(h, tool, "error", 0, -1, 0);
    return -2;
}

static void expire_stale_approvals(LilaHarness *h, uint64_t now) {
    for (int i = 0; i < LILA_HARNESS_MAX_APPROVALS; ++i) {
        if (h->approvals[i].state == LILA_APP_PENDING && now >= h->approvals[i].expires_ms) {
            h->approvals[i].state = LILA_APP_EXPIRED;
        }
    }
}

int lila_harness_invoke(
    LilaHarness *h,
    const char *tool,
    const char *target_arg,
    const char *content_arg,
    char *out_buf,
    size_t out_cap,
    char out_invocation_id[40]
) {
    if (out_invocation_id) out_invocation_id[0] = '\0';
    if (!h || !tool || !tool[0] || !out_buf || out_cap < 32) return -1;

    LilaPolicyDecision dec = lila_policy_for(tool);
    if (dec.mode == LILA_POLICY_DISABLED) {
        snprintf(out_buf, out_cap, "denied_by_policy: %s", tool);
        record_trace(h, tool, "denied", 0, -1, 0);
        return -3;
    }

    if (dec.mode == LILA_POLICY_AUTO) {
        return exec_tool_now(h, tool, target_arg, content_arg, out_buf, out_cap);
    }

    /* High/Critical or Unknown tool -> fail-closed into one-use Owner Approval queue! */
    uint64_t now = lila_hal_now_ms();
    expire_stale_approvals(h, now);
    int slot = -1;
    for (int i = 0; i < LILA_HARNESS_MAX_APPROVALS; ++i) {
        if (h->approvals[i].state != LILA_APP_PENDING) { slot = i; break; }
    }
    if (slot < 0) return -4;

    uint8_t rnd[8] = {0};
    (void)lila_hal_random_bytes(rnd, sizeof(rnd));
    LilaPendingApproval *a = &h->approvals[slot];
    memset(a, 0, sizeof(*a));
    a->state      = LILA_APP_PENDING;
    a->created_ms = now;
    a->expires_ms = now + 60000u; /* 60 s approval TTL */
    snprintf(a->invocation_id, sizeof(a->invocation_id), "inv_%02x%02x%02x%02x%02x%02x",
             rnd[0], rnd[1], rnd[2], rnd[3], rnd[4], rnd[5]);
    snprintf(a->tool,        sizeof(a->tool),        "%s", tool);
    snprintf(a->target_arg,  sizeof(a->target_arg),  "%s", target_arg ? target_arg : "");
    snprintf(a->content_arg, sizeof(a->content_arg), "%s", content_arg ? content_arg : "");
    snprintf(a->risk,        sizeof(a->risk),        "%s", lila_risk_str(dec.risk));

    if (out_invocation_id) snprintf(out_invocation_id, 40, "%s", a->invocation_id);
    snprintf(out_buf, out_cap, "approval_required:%s", a->invocation_id);
    record_trace(h, tool, "approval_pending", 0, 0, 0);
    return 1;
}

int lila_harness_decide_approval(
    LilaHarness *h,
    LilaOiaState *oia,
    const char *invocation_id,
    const char *decision,
    const char *owner_phrase,
    char *out_exec_buf,
    size_t out_exec_cap,
    char *out_status_str,
    size_t out_status_cap
) {
    if (out_exec_buf && out_exec_cap) out_exec_buf[0] = '\0';
    if (!h || !oia || !invocation_id || !decision || !owner_phrase) return -1;

    uint64_t now = lila_hal_now_ms();
    expire_stale_approvals(h, now);

    LilaPendingApproval *a = NULL;
    for (int i = 0; i < LILA_HARNESS_MAX_APPROVALS; ++i) {
        if (strcmp(h->approvals[i].invocation_id, invocation_id) == 0) { a = &h->approvals[i]; break; }
    }
    if (!a || a->state != LILA_APP_PENDING) {
        if (out_status_str && out_status_cap) snprintf(out_status_str, out_status_cap, "not_pending");
        return -2;
    }

    /* Require real OIA owner phrase verification */
    LilaOiaStatus vst = lila_oia_verify(oia, owner_phrase, now);
    if (vst != LILA_OIA_OK) {
        if (out_status_str && out_status_cap)
            snprintf(out_status_str, out_status_cap, "%s",
                     (vst == LILA_OIA_ERR_LOCKED_OUT) ? "locked_out" : "invalid_owner_proof");
        return -3;
    }

    if (strcmp(decision, "reject") == 0) {
        a->state = LILA_APP_REJECTED;
        if (out_status_str && out_status_cap) snprintf(out_status_str, out_status_cap, "rejected");
        record_trace(h, a->tool, "rejected", 1, 0, 0);
        return 0;
    }
    if (strcmp(decision, "approve") == 0) {
        a->state = LILA_APP_APPROVED; /* strictly one-use consumed before exec! */
        if (out_status_str && out_status_cap) snprintf(out_status_str, out_status_cap, "approved");
        return exec_tool_now(h, a->tool, a->target_arg, a->content_arg, out_exec_buf, out_exec_cap);
    }
    return -1;
}

int lila_harness_approvals_json(LilaHarness *h, char *out_buf, size_t out_cap) {
    if (!h || !out_buf || out_cap < 32) return -1;
    uint64_t now = lila_hal_now_ms();
    expire_stale_approvals(h, now);
    size_t o = (size_t)snprintf(out_buf, out_cap, "{\"requests\":[");
    int first = 1;
    for (int i = 0; i < LILA_HARNESS_MAX_APPROVALS && o + 240 < out_cap; ++i) {
        const LilaPendingApproval *a = &h->approvals[i];
        if (a->state != LILA_APP_PENDING) continue;
        double rem = (double)(a->expires_ms - now) / 1000.0;
        o += (size_t)snprintf(
            out_buf + o, out_cap - o,
            "%s{\"invocation_id\":\"%s\",\"status\":\"pending\",\"capability_id\":\"%s\","
            "\"risk\":\"%s\",\"expires_in_seconds\":%.1f,\"approval_ready\":true}",
            first ? "" : ",", a->invocation_id, a->tool, a->risk, rem
        );
        first = 0;
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "]}");
    return (int)o;
}

int lila_harness_traces_json(const LilaHarness *h, char *out_buf, size_t out_cap) {
    if (!h || !out_buf || out_cap < 32) return -1;
    size_t o = (size_t)snprintf(out_buf, out_cap, "{\"traces\":[");
    for (int i = 0; i < h->trace_count && o + 160 < out_cap; ++i) {
        const LilaTraceEntry *t = &h->traces[i];
        o += (size_t)snprintf(
            out_buf + o, out_cap - o,
            "%s{\"seq\":%llu,\"tool\":\"%s\",\"status\":\"%s\",\"verified\":%s,\"exit_code\":%d,\"duration_ms\":%llu}",
            (i > 0) ? "," : "", (unsigned long long)t->seq, t->tool, t->status,
            t->verified ? "true" : "false", t->exit_code, (unsigned long long)t->duration_ms
        );
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "]}");
    return (int)o;
}
