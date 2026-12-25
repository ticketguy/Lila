/*
 * lila_catalog.c — Tool catalog: schemas, defaults, provider rendering
 */
#include "lila_catalog.h"

#include <stdio.h>
#include <string.h>

#define TGT_REQ   "\"target\""
#define BOTH_REQ  "\"target\",\"content\""
#define CONT_REQ  "\"content\""

#define SCHEMA_TARGET_ONLY(desc) \
    "{\"type\":\"object\",\"description\":\"" desc "\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}"
#define SCHEMA_TC_TGT(desc) \
    "{\"type\":\"object\",\"description\":\"" desc "\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[" TGT_REQ "]}"
#define SCHEMA_TC_BOTH(desc) \
    "{\"type\":\"object\",\"description\":\"" desc "\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[" BOTH_REQ "]}"
#define SCHEMA_TC_CONTENT(desc) \
    "{\"type\":\"object\",\"description\":\"" desc "\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[" CONT_REQ "]}"
#define SCHEMA_TC_OPT(desc) \
    "{\"type\":\"object\",\"description\":\"" desc "\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}}}"
#define SCHEMA_NONE(desc) \
    "{\"type\":\"object\",\"description\":\"" desc "\",\"properties\":{}}"
/* Typed schema: target required + optional integer offset/length. */
#define SCHEMA_READ_SLICE(desc) \
    "{\"type\":\"object\",\"description\":\"" desc "\",\"properties\":{\"target\":{\"type\":\"string\",\"description\":\"file path or handle\"},\"offset\":{\"type\":\"integer\",\"description\":\"byte offset to start reading from (default 0)\"},\"length\":{\"type\":\"integer\",\"description\":\"maximum bytes to read (default 8192, max 65536)\"},\"content\":{\"type\":\"string\",\"description\":\"optional 'offset:length' alternative\"}},\"required\":[\"target\"]}"
/* Typed schema: target directory + optional integer limit. */
#define SCHEMA_LIST_LIMIT(desc) \
    "{\"type\":\"object\",\"description\":\"" desc "\",\"properties\":{\"target\":{\"type\":\"string\",\"description\":\"directory path\"},\"limit\":{\"type\":\"integer\",\"description\":\"maximum entries (default 100, max 1000)\"}},\"required\":[\"target\"]}"

#define T(f) (f)
#define SPEC(id, schema, group, effects, risk, mode, iso, idem, timeout_ms, max_out) \
    { id, 1u, schema, group, effects, risk, mode, iso, idem, timeout_ms, max_out, NULL, NULL }

static const LilaToolSpec k_catalog[] = {
    SPEC("task_plan", SCHEMA_TC_BOTH("Declare one sequential task step before any action; target=step description, content=concrete observable expected outcome."),
         "agent", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 2000u, 0u),
    SPEC("task_verify", SCHEMA_TC_BOTH("Verify the active planned step against fresh evidence; target=one-based step number, content=PASS: evidence or FAIL: reason. Call alone."),
         "agent", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 2000u, 0u),
    SPEC("host_control", SCHEMA_TC_TGT("Control host OS windows, media, volume, brightness (target=focus_window|minimize_window|maximize_window|close_window|list_windows|volume_set|media_play_pause..., content=window title or value)."),
         "os", LILA_EFFECT_UI, LILA_RISK_MODERATE, LILA_POLICY_APPROVAL, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 4000u, 4096u),
    SPEC("host_open", SCHEMA_TARGET_ONLY("Open a host OS app ('explorer', 'notepad', 'calc'), URL, or file path on the user's machine."),
         "os", LILA_EFFECT_UI, LILA_RISK_MODERATE, LILA_POLICY_APPROVAL, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 6000u, 4096u),
    SPEC("ui_tree", SCHEMA_TARGET_ONLY("Inspect the live UI accessibility tree (target=foreground|uia|<window_title>) returning elements {id,role,name,x,y,w,h}."),
         "os", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 4000u, 16384u),
    SPEC("screen_observe", SCHEMA_TARGET_ONLY("Capture the live screen (target=full or window:<title>) so you can see the screen and verify actions."),
         "os", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 4000u, 16384u),
    SPEC("device_act", SCHEMA_TC_TGT("Perform a gated OS or paired-device input action (target=local:click|double_click|right_click|move|drag|type|key|scroll|invoke|clipboard_set|clipboard_get|batch|<device>:<action>, content=coordinates/text/sequence)."),
         "os", LILA_EFFECT_UI | LILA_EFFECT_DEVICE, LILA_RISK_HIGH, LILA_POLICY_APPROVAL, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 12000u, 4096u),
    SPEC("host_files", SCHEMA_TC_TGT("Search user folders or a custom path for files/images (target=path or query, content=optional 'attach')."),
         "os", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 8000u, 12288u),
    SPEC("web_search", SCHEMA_TARGET_ONLY("Search the live web and return top results."),
         "web", LILA_EFFECT_NET, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 10000u, 6144u),
    SPEC("web_fetch", SCHEMA_TARGET_ONLY("Fetch and extract text from an http:// or https:// URL."),
         "web", LILA_EFFECT_NET, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 10000u, 6144u),
    SPEC("ui_control", SCHEMA_TC_TGT("Control the Lila Island UI and Phone Companion (target=summon|dismiss|tuck|toast|focus_tab|mute|start_highlight|annotate|set_theme|..., content=message/tab/region/...)."),
         "ui", LILA_EFFECT_UI, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 2500u, 4096u),
    SPEC("devices_inspect", SCHEMA_NONE("Inspect live host hardware, thermals, battery, components, and connected LilaHub devices."),
         "system", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 5000u, 8192u),
    SPEC("host_processes", SCHEMA_NONE("List top running processes on the host OS."),
         "system", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 8000u, 4096u),
    SPEC("device_sense", SCHEMA_TC_TGT("Use local or paired device camera as eyes, speakers as mouth, mic as ears (target=eyes:local|eyes:phone|mouth:local|ears:local|list, content=text for mouth)."),
         "sense", LILA_EFFECT_DEVICE, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 6000u, 4096u),
    SPEC("artifact_create", SCHEMA_TC_BOTH("Save a finished deliverable artifact for the user to open on Windows."),
         "fs", LILA_EFFECT_WRITE, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 5000u, 4096u),
    SPEC("sentinel_triage", SCHEMA_NONE("Inspect live host CPU, RAM, disk, and health telemetry."),
         "system", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 5000u, 4096u),
    SPEC("capabilities_list", SCHEMA_NONE("List all active and available C11 capabilities and tools."),
         "system", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 3000u, 16384u),
    SPEC("file_read", SCHEMA_READ_SLICE("Read a local file, optionally a byte slice (offset/length). Secrets are redacted."),
         "fs", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 5000u, 8192u),
    SPEC("file_list", SCHEMA_LIST_LIMIT("List files in a directory (optional target dir, optional entry limit)."),
         "fs", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 5000u, 8192u),
    SPEC("file_search", SCHEMA_TC_OPT("Search workspace files for text (content) or list files (target dir)."),
         "fs", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 8000u, 8192u),
    SPEC("file_edit", SCHEMA_TC_BOTH("Edit a file using old\\n<<<REPLACE>>>\\nnew in content (requires owner approval)."),
         "fs", LILA_EFFECT_WRITE, LILA_RISK_HIGH, LILA_POLICY_APPROVAL, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 5000u, 4096u),
    SPEC("file_write", SCHEMA_TC_TGT("Write a full file (requires owner approval)."),
         "fs", LILA_EFFECT_WRITE, LILA_RISK_MODERATE, LILA_POLICY_APPROVAL, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 5000u, 4096u),
    SPEC("schedule_task", SCHEMA_TC_BOTH("Schedule a background autonomous task (target=reminder|health_watch|file_watch|device_watch, content=target or interval+message)."),
         "tasks", LILA_EFFECT_WRITE, LILA_RISK_MODERATE, LILA_POLICY_APPROVAL, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 3000u, 2048u),
    SPEC("skill_author", SCHEMA_TC_BOTH("Author and sandbox-verify a reusable Python/sh skill (target=name[:sh], content=script supporting --self-test)."),
         "skills", LILA_EFFECT_EXEC, LILA_RISK_HIGH, LILA_POLICY_APPROVAL, LILA_ISOLATION_SANDBOX_REQUIRED, LILA_IDEM_ONCE, 15000u, 4096u),
    SPEC("skill_run", SCHEMA_TC_TGT("Run a sandbox-verified skill (target=name for sandbox, or name@host to promote and run on the host, content=optional argument)."),
         "skills", LILA_EFFECT_EXEC, LILA_RISK_HIGH, LILA_POLICY_APPROVAL, LILA_ISOLATION_SANDBOX_PREFERRED, LILA_IDEM_ONCE, 15000u, 4096u),
    SPEC("harness_diagnose", SCHEMA_NONE("Inspect the recent before/after change journal, verified skills, and live action status."),
         "observability", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 3000u, 16384u),
    SPEC("harness_observe", SCHEMA_NONE("Analyze recorded runs on disk: verify the ledger hash chain, summarize trace outcomes, cluster failures and return the top evidence-bearing diagnosis candidate."),
         "observability", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 4000u, 16384u),
    SPEC("trajectory_replay", SCHEMA_TARGET_ONLY("Replay a recorded run's traces and ledger entries (target=run_id; empty = summarize all recent runs)."),
         "observability", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 4000u, 16384u),
    SPEC("result_read", SCHEMA_READ_SLICE("Read the full stored output referenced by a tool result handle (target=res_... handle; optional offset/length or content='offset:length')."),
         "observability", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 3000u, 8192u),
    SPEC("skill_list", SCHEMA_NONE("List the Skill Book protocol rules and all verified dynamic skills."),
         "skills", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 3000u, 8192u),
    SPEC("skill_save", SCHEMA_TARGET_ONLY("Save a sandbox-verified skill as a persistent tool in the model's tool catalog (target=skill name); it becomes callable as skill_<name> on this and future runs."),
         "skills", LILA_EFFECT_WRITE | LILA_EFFECT_EXEC, LILA_RISK_MODERATE, LILA_POLICY_APPROVAL, LILA_ISOLATION_NONE, LILA_IDEM_KEYED, 3000u, 2048u),
    SPEC("skill_forget", SCHEMA_TARGET_ONLY("Remove a saved skill tool from the catalog and delete its script (target=skill name or skill_<name>)."),
         "skills", LILA_EFFECT_WRITE, LILA_RISK_MODERATE, LILA_POLICY_APPROVAL, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 3000u, 2048u),
    SPEC("subagent_spawn", SCHEMA_TC_BOTH("Spawn a background C11 subagent (target=role name, content=task prompt). Returns an id immediately."),
         "agents", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 2000u, 2048u),
    SPEC("subagent_status", SCHEMA_TARGET_ONLY("Check status and result of a spawned subagent (target=subagent id)."),
         "agents", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 2000u, 8192u),
    SPEC("subagent_list", SCHEMA_NONE("List all spawned C11 harness subagents and their statuses."),
         "agents", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 2000u, 8192u),
    SPEC("subagent_wait", SCHEMA_TC_TGT("Wait for one or all background subagents to finish and return results (target=id or 'all', content=optional timeout_ms)."),
         "agents", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 60000u, 16384u),
    SPEC("ask_user", SCHEMA_TC_TGT("Pause and ask the user a clear question when blocked or when multiple approaches exist."),
         "agent", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 2000u, 2048u),
    SPEC("sensa_media", SCHEMA_TARGET_ONLY("Inspect an audio/video/image file or URL using Sensa media kernels."),
         "sense", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 8000u, 2048u),
    SPEC("sandbox_write", SCHEMA_TC_BOTH("Write a file inside Lila's isolated sandbox directory."),
         "sandbox", LILA_EFFECT_WRITE, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_SANDBOX_REQUIRED, LILA_IDEM_ONCE, 5000u, 2048u),
    SPEC("sandbox_run", SCHEMA_TC_TGT("Run a command inside Lila's isolated sandbox directory (testing code, verifying builds, security scanning; never for opening PC apps/files)."),
         "sandbox", LILA_EFFECT_EXEC, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_SANDBOX_REQUIRED, LILA_IDEM_ONCE, 12000u, 8192u),
    SPEC("bash", SCHEMA_TC_TGT("Run a shell command in the isolated sandbox (requires owner approval; target=command)."),
         "sandbox", LILA_EFFECT_EXEC, LILA_RISK_HIGH, LILA_POLICY_APPROVAL, LILA_ISOLATION_SANDBOX_REQUIRED, LILA_IDEM_ONCE, 12000u, 8192u),
    SPEC("mcp_list_tools", SCHEMA_TARGET_ONLY("List tools exposed by an external MCP server (target=server name from ~/.local/share/lila/mcp_servers.tsv or http://host:port)."),
         "mcp", LILA_EFFECT_READ | LILA_EFFECT_NET, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 15000u, 16384u),
    SPEC("mcp_call", SCHEMA_TC_BOTH("Call a tool on an external MCP server (target=server name or http://host:port, content=JSON {'tool':'name','arguments':{...}})."),
         "mcp", LILA_EFFECT_READ | LILA_EFFECT_NET, LILA_RISK_MODERATE, LILA_POLICY_APPROVAL, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 20000u, 16384u),
    SPEC("conversation_search", SCHEMA_TC_TGT("Search Lila's persisted conversation event history across sessions (target=query, content=optional 'exclude_current' to skip the active thread)."),
         "conversation", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 3000u, 8192u),
    SPEC("memory_recall", SCHEMA_TC_TGT("Recall relevant entries from Lila's Ember Diaries operational memory (target=query, content=optional scope)."),
         "memory", LILA_EFFECT_READ | LILA_EFFECT_MEMORY, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 3000u, 8192u),
    SPEC("memory_remember", SCHEMA_TC_CONTENT("Store one durable memory entry (content=body or JSON args; target=optional 'type|scope|tags' or id)."),
         "memory", LILA_EFFECT_MEMORY, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 3000u, 2048u),
    SPEC("memory_update", SCHEMA_TC_TGT("Update a memory entry by id (target=id, content=new body or JSON)."),
         "memory", LILA_EFFECT_MEMORY, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_KEYED, 3000u, 2048u),
    SPEC("memory_forget", SCHEMA_TARGET_ONLY("Delete a memory entry by id (target=id)."),
         "memory", LILA_EFFECT_MEMORY, LILA_RISK_LOW, LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 3000u, 1024u),
};

int lila_catalog_count(void) {
    return (int)(sizeof(k_catalog) / sizeof(k_catalog[0]));
}

const LilaToolSpec *lila_catalog_find(const char *id) {
    if (!id || !id[0]) return NULL;
    int n = lila_catalog_count();
    for (int i = 0; i < n; ++i) {
        if (strcmp(k_catalog[i].id, id) == 0) return &k_catalog[i];
    }
    return NULL;
}

int lila_catalog_register(LilaToolRegistry *r) {
    if (!r) return -1;
    int n = lila_catalog_count();
    int ok = 0;
    for (int i = 0; i < n; ++i) {
        if (lila_registry_register(r, &k_catalog[i]) == 0) ok++;
    }
    return ok == n ? ok : -1;
}

/* ------------------------------------------------------------------ */
/* provider renderers                                                 */
/* ------------------------------------------------------------------ */

static const char *find_desc(const char *schema, char *out, size_t cap) {
    out[0] = '\0';
    if (!schema) return out;
    const char *d = strstr(schema, "\"description\":");
    if (!d) return out;
    d += 14;
    while (*d == ' ' || *d == '\t') d++;
    if (*d != '"') return out;
    d++;
    size_t o = 0;
    while (*d && *d != '"' && o + 1 < cap) {
        if (*d == '\\' && d[1]) {
            d++;
            char c = *d;
            if (c == 'n') c = '\n';
            else if (c == 't') c = '\t';
            out[o++] = c;
        } else {
            out[o++] = *d;
        }
        d++;
    }
    out[o] = '\0';
    return out;
}

static int copy_json_string(const char *src, char *dst, size_t cap) {
    size_t o = 0;
    if (!dst || cap < 2) return 0;
    dst[o++] = '"';
    for (const unsigned char *p = (const unsigned char *)(src ? src : ""); *p && o + 6 < cap; ++p) {
        if (*p == '"' || *p == '\\') { dst[o++] = '\\'; dst[o++] = (char)*p; }
        else if (*p == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (*p == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (*p == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (*p >= 0x20u) dst[o++] = (char)*p;
    }
    dst[o++] = '"';
    dst[o] = '\0';
    return (int)o;
}

int lila_catalog_render_openai(const LilaToolRegistry *r, char *out, size_t cap) {
    if (!r || !out || cap < 64) return -1;
    size_t o = 0;
    o += (size_t)snprintf(out + o, cap - o, "[");
    for (int i = 0; i < r->count; ++i) {
        const LilaToolSpec *s = r->tools[i];
        if (!s) continue;
        char raw_desc[512], esc_desc[1024];
        find_desc(s->schema_json, raw_desc, sizeof(raw_desc));
        if (!raw_desc[0]) snprintf(raw_desc, sizeof(raw_desc), "%s", s->id);
        copy_json_string(raw_desc, esc_desc, sizeof(esc_desc));
        int n = snprintf(out + o, cap - o,
            "%s{\"type\":\"function\",\"function\":{\"name\":\"%s\",\"description\":%s,\"parameters\":%s}}",
            i ? "," : "", s->id, esc_desc, s->schema_json ? s->schema_json : "{}");
        if (n <= 0 || (size_t)n >= cap - o) return -1;
        o += (size_t)n;
    }
    if (o + 2 >= cap) return -1;
    out[o++] = ']';
    out[o] = '\0';
    return (int)o;
}

int lila_catalog_render_anthropic(const LilaToolRegistry *r, char *out, size_t cap) {
    if (!r || !out || cap < 64) return -1;
    size_t o = 0;
    o += (size_t)snprintf(out + o, cap - o, "[");
    for (int i = 0; i < r->count; ++i) {
        const LilaToolSpec *s = r->tools[i];
        if (!s) continue;
        char raw_desc[512], esc_desc[1024];
        find_desc(s->schema_json, raw_desc, sizeof(raw_desc));
        if (!raw_desc[0]) snprintf(raw_desc, sizeof(raw_desc), "%s", s->id);
        copy_json_string(raw_desc, esc_desc, sizeof(esc_desc));
        int n = snprintf(out + o, cap - o,
            "%s{\"name\":\"%s\",\"description\":%s,\"input_schema\":%s}",
            i ? "," : "", s->id, esc_desc, s->schema_json ? s->schema_json : "{}");
        if (n <= 0 || (size_t)n >= cap - o) return -1;
        o += (size_t)n;
    }
    if (o + 2 >= cap) return -1;
    out[o++] = ']';
    out[o] = '\0';
    return (int)o;
}

int lila_catalog_render_mcp(const LilaToolRegistry *r, char *out, size_t cap) {
    if (!r || !out || cap < 64) return -1;
    size_t o = 0;
    o += (size_t)snprintf(out + o, cap - o, "[");
    for (int i = 0; i < r->count; ++i) {
        const LilaToolSpec *s = r->tools[i];
        if (!s) continue;
        char raw_desc[512], esc_desc[1024];
        find_desc(s->schema_json, raw_desc, sizeof(raw_desc));
        if (!raw_desc[0]) snprintf(raw_desc, sizeof(raw_desc), "%s", s->id);
        copy_json_string(raw_desc, esc_desc, sizeof(esc_desc));
        int n = snprintf(out + o, cap - o,
            "%s{\"name\":\"%s\",\"description\":%s,\"inputSchema\":%s}",
            i ? "," : "", s->id, esc_desc, s->schema_json ? s->schema_json : "{}");
        if (n <= 0 || (size_t)n >= cap - o) return -1;
        o += (size_t)n;
    }
    if (o + 2 >= cap) return -1;
    out[o++] = ']';
    out[o] = '\0';
    return (int)o;
}

int lila_catalog_render_openai_all(char *out, size_t cap) {
    LilaToolRegistry reg;
    lila_registry_init(&reg);
    if (lila_catalog_register(&reg) < 0) return -1;
    return lila_catalog_render_openai(&reg, out, cap);
}

int lila_catalog_render_anthropic_all(char *out, size_t cap) {
    LilaToolRegistry reg;
    lila_registry_init(&reg);
    if (lila_catalog_register(&reg) < 0) return -1;
    return lila_catalog_render_anthropic(&reg, out, cap);
}
