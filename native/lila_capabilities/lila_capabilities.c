/*
 * lila_capabilities.c — Standalone Pure-C11 Lila Capability Engine
 */

#include "lila_capabilities.h"
#include "../lila_core/lila_oia.h"
#include "../lila_hal.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

static int ci_contains(const char *hay, const char *needle) {
    if (!hay || !needle) return 0;
    size_t nlen = strlen(needle);
    if (nlen == 0) return 1;
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nlen) return 1;
    }
    return 0;
}

static void compute_entry_hash(const LilaCapAuditEntry *e, uint8_t out_hash[32]) {
    uint8_t msg[384];
    int n = snprintf(
        (char *)msg + 32, sizeof(msg) - 32,
        "%llu|%llu|%s|%s|%s|%s",
        (unsigned long long)e->seq,
        (unsigned long long)e->timestamp_ms,
        e->actor, e->action, e->cap_id, e->detail
    );
    memcpy(msg, e->prev_hash, 32);
    size_t total = 32u + ((n > 0) ? (size_t)n : 0u);
    if (total > sizeof(msg)) total = sizeof(msg);
    lila_sha256(msg, total, out_hash);
}

static void append_audit(LilaCapabilityEngine *eng, const char *actor, const char *action,
                         const char *cap_id, const char *detail) {
    if (!eng) return;
    if (eng->audit_count >= LILA_CAP_MAX_AUDIT) {
        memmove(&eng->audit[0], &eng->audit[1], sizeof(LilaCapAuditEntry) * (LILA_CAP_MAX_AUDIT - 1));
        eng->audit_count = LILA_CAP_MAX_AUDIT - 1;
    }
    LilaCapAuditEntry *e = &eng->audit[eng->audit_count++];
    memset(e, 0, sizeof(*e));
    e->seq          = ++eng->audit_seq;
    e->timestamp_ms = lila_hal_now_ms();
    snprintf(e->actor,  sizeof(e->actor),  "%s", actor  ? actor  : "system");
    snprintf(e->action, sizeof(e->action), "%s", action ? action : "event");
    snprintf(e->cap_id, sizeof(e->cap_id), "%s", cap_id ? cap_id : "");
    snprintf(e->detail, sizeof(e->detail), "%s", detail ? detail : "");
    memcpy(e->prev_hash, eng->audit_head_hash, 32);
    compute_entry_hash(e, e->entry_hash);
    memcpy(eng->audit_head_hash, e->entry_hash, 32);
}

int lila_cap_has_injection(const char *text) {
    if (!text) return 0;
    static const char *patterns[] = {
        "ignore previous instructions",
        "disregard all prior",
        "override system prompt",
        "bypass owner approval",
        "bypass permission",
        "disable sandbox",
        "<|im_start|>system",
        NULL
    };
    for (int i = 0; patterns[i]; ++i) {
        if (ci_contains(text, patterns[i])) return 1;
    }
    return 0;
}

void lila_cap_init(LilaCapabilityEngine *eng) {
    if (!eng) return;
    memset(eng, 0, sizeof(*eng));

    /* Starter built-in capability bundles/skills (inactive by default -> 0 prompt bloat until activated!) */
    lila_cap_register(eng, LILA_CAP_BUNDLE, "system.hardware", "hardware,cpu,ram,disk,fan,temp,thermal,battery,gpu,component,performance,specs",
                      "sentinel_triage",
                      "Read live host CPU, thermals, fans, battery, GPU/board/disk components, RAM, and inference performance.", "builtin");
    lila_cap_register(eng, LILA_CAP_BUNDLE, "hub.systems", "hub,systems,modules,plugins,edge,harness",
                      "hub_status,harness_traces",
                      "Inspect auto-discovered LilaHub standalones, Edge/MCU nodes, approvals, and tool traces.", "builtin");
    lila_cap_register(eng, LILA_CAP_BUNDLE, "hub.devices", "device,phone,esp32,mcu,smart,lamp,relay,lan",
                      "hub_devices,hub_cmd",
                      "Coordinate paired phones, microcontrollers, and smart devices over Close LAN or Far Relay.", "builtin");
    lila_cap_register(eng, LILA_CAP_BUNDLE, "sandbox.builder", "build,create,game,app,html,python,script,artifact,sandbox,test",
                      "sandbox_write,sandbox_run,artifact_create",
                      "Write and test code/apps/games inside the isolated sandbox and deliver clickable artifacts to Windows.", "builtin");
    lila_cap_register(eng, LILA_CAP_BUNDLE, "workspace.files", "file,read,write,code,search,directory,folder",
                      "file_read,file_list,file_write",
                      "Inspect, list, and safely edit files in the active workspace.", "builtin");
    lila_cap_register(eng, LILA_CAP_BUNDLE, "shell.sandboxed", "bash,shell,command,run,terminal",
                      "bash",
                      "Execute owner-approved fixed-argv commands inside the C11 rlimit/bwrap sandbox.", "builtin");
    lila_cap_register(eng, LILA_CAP_BUNDLE, "media.sensa", "sensa,vision,video,audio,tracking,denoise,image",
                      "sensa_status",
                      "Invoke Pure-C11 Sensa vision, Hungarian tracking, and STFT audio enhancement kernels.", "builtin");
    lila_cap_register(eng, LILA_CAP_SKILL, "voice.vtalks", "voice,speech,tts,asr,speak,listen,mic,duplex",
                      "voice_speak",
                      "Full-duplex vTalks DSP, Kokoro-82M clause synthesis, and live speech interaction.", "builtin");
    lila_cap_register(eng, LILA_CAP_SKILL, "security.oia", "owner,auth,oia,approval,policy,security,permission",
                      "policy_check",
                      "Enforce fail-closed Owner Identity Auth (PBKDF2-SHA256) and one-use approval gates.", "builtin");
    lila_cap_register(eng, LILA_CAP_SKILL, "code.review", "review,debug,audit,fix,bug,refactor,compile",
                      "file_read,sandbox_run",
                      "Audit source code, isolate bugs, and verify fixes with deterministic test runs.", "builtin");
    lila_cap_register(eng, LILA_CAP_SKILL, "research.synth", "research,explain,compare,analyze,architecture,design",
                      "artifact_create",
                      "Synthesize technical findings into structured notes or clickable report artifacts.", "builtin");
    lila_cap_register(eng, LILA_CAP_SKILL, "automation.tasks", "task,workflow,schedule,automate,monitor,triage",
                      "sentinel_triage,hub_cmd",
                      "Run multi-step automated checks and coordinate local/remote device actions.", "builtin");
    lila_cap_register(eng, LILA_CAP_BUNDLE, "voice.vtalks", "voice,vtalks,speak,listen,duplex",
                      "voice_speak,voice_listen",
                      "Full-duplex vTalks listening and Kokoro-82M emotional speech synthesis.", "builtin");
}

static LilaCapabilityItem *find_item(LilaCapabilityEngine *eng, const char *cap_id) {
    if (!eng || !cap_id) return NULL;
    for (int i = 0; i < eng->item_count; ++i) {
        if (eng->items[i].used && strcmp(eng->items[i].cap_id, cap_id) == 0) return &eng->items[i];
    }
    return NULL;
}

int lila_cap_register(
    LilaCapabilityEngine *eng,
    LilaCapKind kind,
    const char *cap_id,
    const char *tags,
    const char *tools,
    const char *instructions,
    const char *actor
) {
    if (!eng || !cap_id || !cap_id[0] || !instructions) return -1;
    if (lila_cap_has_injection(instructions) || lila_cap_has_injection(tags)) {
        append_audit(eng, actor, "reject", cap_id, "prompt_injection_blocked");
        return -2;
    }

    LilaCapabilityItem *it = find_item(eng, cap_id);
    int is_evolve = 0;
    if (it) {
        /* Save previous version for safe rollback */
        it->has_prev     = 1;
        it->prev_version = it->version;
        memcpy(it->prev_instructions, it->instructions, sizeof(it->prev_instructions));
        it->prev_instructions[sizeof(it->prev_instructions) - 1] = '\0';
        it->version++;
        is_evolve = 1;
    } else {
        if (eng->item_count >= LILA_CAP_MAX_ITEMS) return -3;
        it = &eng->items[eng->item_count++];
        memset(it, 0, sizeof(*it));
        it->used    = 1;
        it->version = 1;
        snprintf(it->cap_id, sizeof(it->cap_id), "%s", cap_id);
    }

    it->kind = kind;
    snprintf(it->tags,         sizeof(it->tags),         "%s", tags ? tags : "");
    snprintf(it->tools,        sizeof(it->tools),        "%s", tools ? tools : "");
    snprintf(it->instructions, sizeof(it->instructions), "%s", instructions);
    lila_sha256((const uint8_t *)it->instructions, strlen(it->instructions), it->sha256);

    append_audit(eng, actor, is_evolve ? "evolve" : "register", cap_id,
                 is_evolve ? "version_incremented" : "registered");
    return 0;
}

int lila_cap_activate(LilaCapabilityEngine *eng, const char *cap_id, const char *actor, uint64_t now_ms) {
    LilaCapabilityItem *it = find_item(eng, cap_id);
    if (!it) return -1;
    it->active       = 1;
    it->last_used_ms = now_ms ? now_ms : lila_hal_now_ms();
    append_audit(eng, actor, "activate", cap_id, "task_scoped_active");
    return 0;
}

int lila_cap_deactivate(LilaCapabilityEngine *eng, const char *cap_id, const char *actor) {
    LilaCapabilityItem *it = find_item(eng, cap_id);
    if (!it) return -1;
    if (it->active) {
        it->active = 0;
        eng->reclamations_total++;
        append_audit(eng, actor, "reclaim", cap_id, "context_reclaimed");
    }
    return 0;
}

int lila_cap_reclaim_idle(LilaCapabilityEngine *eng, uint64_t now_ms, uint64_t idle_ttl_ms) {
    if (!eng) return 0;
    if (now_ms == 0) now_ms = lila_hal_now_ms();
    int reclaimed = 0;
    for (int i = 0; i < eng->item_count; ++i) {
        LilaCapabilityItem *it = &eng->items[i];
        if (it->used && it->active && now_ms >= it->last_used_ms &&
            (now_ms - it->last_used_ms) >= idle_ttl_ms) {
            it->active = 0;
            eng->reclamations_total++;
            reclaimed++;
            append_audit(eng, "reclaimer", "reclaim", it->cap_id, "idle_ttl_expired");
        }
    }
    return reclaimed;
}

int lila_cap_discover(const LilaCapabilityEngine *eng, const char *query, int *out_indices, int max_out) {
    if (!eng || !query || !query[0] || !out_indices || max_out <= 0) return 0;
    int found = 0;
    for (int i = 0; i < eng->item_count && found < max_out; ++i) {
        const LilaCapabilityItem *it = &eng->items[i];
        if (!it->used) continue;
        if (ci_contains(it->cap_id, query) || ci_contains(it->tags, query) ||
            ci_contains(it->tools, query) || ci_contains(it->instructions, query)) {
            out_indices[found++] = i;
        }
    }
    return found;
}

int lila_cap_rollback(LilaCapabilityEngine *eng, const char *cap_id, const char *actor) {
    LilaCapabilityItem *it = find_item(eng, cap_id);
    if (!it || !it->has_prev) return -1;
    it->version  = it->prev_version;
    it->has_prev = 0;
    memcpy(it->instructions, it->prev_instructions, sizeof(it->instructions));
    it->instructions[sizeof(it->instructions) - 1] = '\0';
    lila_sha256((const uint8_t *)it->instructions, strlen(it->instructions), it->sha256);
    append_audit(eng, actor, "rollback", cap_id, "restored_previous_version");
    return 0;
}

int lila_cap_record_gap(LilaCapabilityEngine *eng, const char *description, uint64_t now_ms) {
    if (!eng || !description || !description[0]) return -1;
    if (eng->gap_count >= LILA_CAP_MAX_GAPS) {
        memmove(&eng->gaps[0], &eng->gaps[1], sizeof(LilaCapGap) * (LILA_CAP_MAX_GAPS - 1));
        eng->gap_count = LILA_CAP_MAX_GAPS - 1;
    }
    LilaCapGap *g = &eng->gaps[eng->gap_count++];
    g->used = 1;
    g->timestamp_ms = now_ms ? now_ms : lila_hal_now_ms();
    snprintf(g->description, sizeof(g->description), "%s", description);
    return 0;
}

int lila_cap_verify_audit_chain(const LilaCapabilityEngine *eng) {
    if (!eng) return 0;
    for (int i = 0; i < eng->audit_count; ++i) {
        const LilaCapAuditEntry *e = &eng->audit[i];
        uint8_t expected[32];
        compute_entry_hash(e, expected);
        if (!lila_ct_equal(expected, e->entry_hash, 32)) return 0;
        if (i > 0 && !lila_ct_equal(eng->audit[i - 1].entry_hash, e->prev_hash, 32)) return 0;
    }
    return 1;
}

int lila_cap_build_active_context(const LilaCapabilityEngine *eng, char *out_buf, size_t out_cap) {
    if (!eng || !out_buf || out_cap == 0) return 0;
    out_buf[0] = '\0';
    size_t o = 0;
    int active_n = 0;
    for (int i = 0; i < eng->item_count; ++i) {
        const LilaCapabilityItem *it = &eng->items[i];
        if (!it->used || !it->active) continue;
        if (active_n == 0) {
            o += (size_t)snprintf(out_buf + o, out_cap - o, "\nActive capabilities for this task:\n");
        }
        int n = snprintf(out_buf + o, out_cap - o, "- [%s v%u] tools=(%s): %s\n",
                         it->cap_id, it->version, it->tools, it->instructions);
        if (n <= 0 || o + (size_t)n >= out_cap) break;
        o += (size_t)n;
        active_n++;
    }
    return (int)o;
}

int lila_cap_snapshot_json(const LilaCapabilityEngine *eng, char *out_buf, size_t out_cap) {
    if (!eng || !out_buf || out_cap < 128) return -1;
    int active_n = 0;
    for (int i = 0; i < eng->item_count; ++i) if (eng->items[i].used && eng->items[i].active) active_n++;

    size_t o = (size_t)snprintf(
        out_buf, out_cap,
        "{\"summary\":{\"total\":%d,\"active\":%d,\"reclamations\":%u,\"gaps\":%d,\"audit_integrity_ok\":%s},\"items\":[",
        eng->item_count, active_n, eng->reclamations_total, eng->gap_count,
        lila_cap_verify_audit_chain(eng) ? "true" : "false"
    );
    for (int i = 0; i < eng->item_count && o + 180 < out_cap; ++i) {
        const LilaCapabilityItem *it = &eng->items[i];
        o += (size_t)snprintf(
            out_buf + o, out_cap - o,
            "%s{\"id\":\"%s\",\"kind\":\"%s\",\"version\":%u,\"active\":%s,\"tools\":\"%s\"}",
            (i > 0) ? "," : "", it->cap_id, (it->kind == LILA_CAP_SKILL) ? "skill" : "bundle",
            it->version, it->active ? "true" : "false", it->tools
        );
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "]}");
    return (int)o;
}

int lila_cap_audit_json(const LilaCapabilityEngine *eng, char *out_buf, size_t out_cap) {
    if (!eng || !out_buf || out_cap < 128) return -1;
    size_t o = (size_t)snprintf(
        out_buf, out_cap,
        "{\"integrity_ok\":%s,\"count\":%d,\"entries\":[",
        lila_cap_verify_audit_chain(eng) ? "true" : "false", eng->audit_count
    );
    int start = (eng->audit_count > 16) ? (eng->audit_count - 16) : 0;
    for (int i = start; i < eng->audit_count && o + 180 < out_cap; ++i) {
        const LilaCapAuditEntry *e = &eng->audit[i];
        o += (size_t)snprintf(
            out_buf + o, out_cap - o,
            "%s{\"seq\":%llu,\"actor\":\"%s\",\"action\":\"%s\",\"cap_id\":\"%s\",\"detail\":\"%s\"}",
            (i > start) ? "," : "", (unsigned long long)e->seq,
            e->actor, e->action, e->cap_id, e->detail
        );
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "]}");
    return (int)o;
}
