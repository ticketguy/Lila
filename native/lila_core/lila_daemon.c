/*
 * lila_daemon.c — Portable Pure C11 Lila Daemon (mTLS + ASI v2.6 + OIA + Policy, Zero Python)
 */

#include "lila_daemon.h"
#include "lila_asi_bridge.h"
#include "lila_inference.h"
#include "lila_personality.h"
#include "lila_runtime_lock.h"
#include "lila_tasks.h"
#include "lila_act.h"
#include "lila_skills.h"
#include "lila_tls.h"
#include "lila_mcp.h"
#include "../lila_mcp_client/lila_mcp_client.h"
#include "lila_duplex.h"
#include "lila_live.h"
#include "lila_agent_loop.h"
#include "lila_transcript.h"
#include "../lila_conversation/lila_conversation.h"
#include "../lila_hub/lila_hub.h"
#include "../lila_sandbox/lila_sandbox.h"
#include "../lila_system/lila_system.h"
#include "../lila_capabilities/lila_capabilities.h"
#include "../lila_harness/lila_harness.h"
#include "../lila_harness/lila_catalog.h"
#include "../lila_harness/lila_handlers.h"
#include "../lila_harness/lila_ui_frame.h"
#include "../lila_harness/lila_tokens.h"
#include "../lila_harness/lila_ledger.h"
#include "../lila_runtime/rt_sha256.h"
#include "../lila_ember/lila_ember.h"
#include "../lila_evolve/lila_evolve.h"
#include "../lila_release/lila_release.h"
#include "../lila_replay/lila_replay.h"
#include "../lila_sensa/lila_sensa.h"
#include "../lila_companion_web.h"
#include "../lila_hal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
#  include <bcrypt.h>
   typedef SOCKET lila_sock_t;
#  define LILA_INVALID_SOCK INVALID_SOCKET
#  define lila_close_sock closesocket
#else
#  include <arpa/inet.h>
#  include <fcntl.h>
#  include <netinet/in.h>
#  include <pthread.h>
#  include <signal.h>
#  include <sys/socket.h>
#  include <sys/stat.h>
#  include <sys/time.h>
#  include <sys/wait.h>
#  include <time.h>
#  include <unistd.h>
   typedef int lila_sock_t;
#  define LILA_INVALID_SOCK (-1)
#  define lila_close_sock close
#endif

/* ------------------------------------------------------------------------- */
/* 1. Minimal HAL Implementation (Clock + Cryptographic Entropy)             */
/* ------------------------------------------------------------------------- */

uint64_t lila_hal_now_ms(void) {
#ifdef _WIN32
    return (uint64_t)GetTickCount64();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)(ts.tv_nsec / 1000000L);
#endif
}

int lila_hal_random_bytes(uint8_t *out, size_t len) {
    if (!out || len == 0) return -1;
#ifdef _WIN32
    return (BCryptGenRandom(NULL, out, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0) ? 0 : -1;
#else
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return -1;
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, out + got, len - got);
        if (n <= 0) { close(fd); return -1; }
        got += (size_t)n;
    }
    close(fd);
    return 0;
#endif
}

/* ------------------------------------------------------------------------- */
/* 2. Daemon State & Zero-Dependency Tiny JSON Helpers                       */
/* ------------------------------------------------------------------------- */

typedef struct {
    int               active;
    char              id[24];
    char              role[64];
    char              prompt[1024];
    char              status[16]; /* "running", "verifying", "blocked", "done", "error" */
    char              question[512];
    char              last_step[256];
    char              result[16384];
    int               depth;
    int               token_budget;
    int               tokens_used;
    int               budget_exhausted;
    char              token_id[32];
    uint64_t          started_ms;
    uint64_t          finished_ms;
    volatile int      cancel_flag;
    LilaContextWindow sub_ctx;
} LilaSubagentSlot;

struct LilaDaemon {
    LilaDaemonConfig    cfg;
    char                token[256];
    char                profile_path[512];
    char                history_path[512];
    char                asi_err[256];
    LilaOiaState        oia;
    LilaHub             hub;
    LilaHostIsolation   sandbox_iso;
    LilaPerceptionStore perception;
    LilaWorkstation     workstation;
    LilaCapabilityEngine caps;
    LilaHarness         harness;
    LilaSensaState      sensa;
    LilaTaskEngine      tasks;
    LilaActEngine       act;
    LilaSkillBook       skills;
    LilaEmberEngine    *ember;
    struct {
        uint64_t seq;
        char     tool[32];
        char     target[128];
        char     before_state[128];
        char     after_state[192];
        int      ok;
    } changes[16];
    int                 change_count;
    uint64_t            next_change_seq;
    char               *latest_screen_b64;
    uint64_t            latest_screen_seq;
    uint64_t            latest_screen_ms;
    struct {
        uint64_t seq;
        uint64_t ts_ms;
        uint64_t b64_hash;
        size_t   b64_len;
        int      changed;
    } frame_ring[8];
    int                 frame_ring_head;
    int                 frame_ring_count;
    uint64_t            next_frame_seq;
    uint64_t            last_frame_change_ms;
    char               *latest_ui_tree_json;
    uint64_t            latest_ui_tree_seq;
    LilaDuplexServer   *duplex;
    LilaLiveSession    *live;
    char                live_last_text[4096];
    uint64_t            next_duplex_seq;
    LilaSubagentSlot  **subagents;
    int                 subagents_cap;
    uint32_t            next_subagent_num;
    int                 active_subagents;
    LilaContextWindow   chat_ctx;
    char                active_chunk_id[48];
    uint32_t            next_chunk_seq;
    LilaInference      *infer;
    LilaTlsContext     *tls;
    double              last_tok_per_sec;
    double              last_prefill_ms;
    char                last_thought_summary[8192];
    volatile int        live_active;
    uint64_t            live_started_ms;
    char                live_thought[2048];
    char                steer_buf[1024];
    volatile int        chat_paused;
    char                exec_mode[16];
    struct { uint64_t key; uint64_t expires_ms; } grants[16];
    char                harness_profile[16];
    volatile int        tainted;
    LilaUiFrameStore    uiframe;
    struct {
        uint64_t seq;
        uint64_t ts_ms;
        char     state[24];
        char     action[48];
        char     target[128];
        int      unsafe_to_repeat;
        uint64_t pre_frame_seq;
        uint64_t post_frame_seq;
        int      width;
        int      height;
        int      dpi;
        int      dhash_hamming;
        char     pre_fg[96];
        char     post_fg[96];
        char     evidence[192];
    } cua_trace[32];
    int                 cua_trace_head;
    int                 cua_trace_count;
    uint64_t            next_cua_seq;
    LilaTokenStore      tokens;
    LilaLedger          ledger;
    LilaToolRegistry    registry;
    /* Dynamic tools promoted from sandbox-verified skills (persisted in
       ~/.local/share/lila/dynamic_tools.tsv and re-registered at startup). */
    char                dyn_tool_names[16][64];
    char                dyn_tool_schemas[16][512];
    LilaToolSpec        dyn_tools[16];
    int                 dyn_tool_count;
    char                ledger_path[512];
    char                traces_path[512];
    char                tokens_path[512];
    LilaConvStore      *conversations;
    char                conv_thread[48];
    char                conv_session[48];
    LilaEvolveEngine   *evolve;
    char                evolve_root[512];
    char                release_root[512];
    LilaAgentTask       active_task;
    uint64_t            next_task_id;
    uint64_t            started_ms;
    /* Voice session state + warm persistent Kokoro TTS server */
    int                 voice_recording;
    char                voice_session_id[48];
    uint64_t            voice_started_ms;
#ifndef _WIN32
    pid_t               tts_pid;
    int                 tts_in_fd;
    int                 tts_out_fd;
    pthread_mutex_t     tts_mu;
#endif
    volatile int        stop_flag;
    volatile int        cancel_flag;
    lila_sock_t         listen_fd;
#ifndef _WIN32
    pthread_mutex_t     state_mu;
    pthread_mutex_t     asi_mu;
    pthread_cond_t      event_cond;
    pthread_t           task_thread;
    int                 task_thread_started;
#endif
};

static int daemon_register_dynamic_tool(LilaDaemon *d, const char *tool_name, const char *description);
static void daemon_unregister_dynamic_tool(LilaDaemon *d, const char *tool_name);
static int daemon_load_dynamic_tools(LilaDaemon *d);

static void ensure_parent_dir_path(const char *path) {
#ifndef _WIN32
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%.480s", path);
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0700);
            *p = '/';
        }
    }
#else
    (void)path;
#endif
}

static void load_oia_profile(LilaDaemon *d) {
    if (!d->profile_path[0]) return;
    FILE *f = fopen(d->profile_path, "rb");
    if (!f) return;
    LilaOiaProfile prof;
    if (fread(&prof, 1, sizeof(prof), f) == sizeof(prof)) {
        if (memcmp(prof.magic, "LOIA", 4) == 0 && prof.version == 1 && prof.enrolled == 1) {
            d->oia.profile = prof;
        }
    }
    fclose(f);
}

static void save_oia_profile(const LilaDaemon *d) {
    if (!d->profile_path[0]) return;
    FILE *f = fopen(d->profile_path, "wb");
    if (!f) return;
    (void)fwrite(&d->oia.profile, 1, sizeof(d->oia.profile), f);
    fclose(f);
}

/* JSON-escape `src` safely into `dst` (without enclosing quotes). Returns written length. */
static size_t json_escape(const char *src, char *dst, size_t dst_cap) {
    if (!dst || dst_cap == 0) return 0;
    if (!src) { dst[0] = '\0'; return 0; }
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && o + 7 < dst_cap; ++p) {
        unsigned char c = *p;
        if (c == '"')       { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (c == '\\') { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20u) {
            int n = snprintf(dst + o, dst_cap - o, "\\u%04x", (unsigned)c);
            if (n > 0) o += (size_t)n;
        } else {
            dst[o++] = (char)c;
        }
    }
    dst[o] = '\0';
    return o;
}

/* Extracts `"key": "value"` cleanly into out_buf (handles basic JSON escapes) */
static int d_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int json_get_string(const char *json, const char *key, char *out_buf, size_t out_cap) {
    if (!json || !key || !out_buf || out_cap == 0) return 0;
    char pat[128];
    int pn = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (pn <= 0 || (size_t)pn >= sizeof(pat)) return 0;

    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += pn;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != '"') return 0;
    p++;

    size_t i = 0;
    while (*p && *p != '"' && i + 1 < out_cap) {
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case 'n':  out_buf[i++] = '\n'; break;
                case 'r':  out_buf[i++] = '\r'; break;
                case 't':  out_buf[i++] = '\t'; break;
                case 'u': {
                    int h0 = d_hex_val(p[1]), h1 = p[1] ? d_hex_val(p[2]) : -1;
                    int h2 = (p[1] && p[2]) ? d_hex_val(p[3]) : -1;
                    int h3 = (p[1] && p[2] && p[3]) ? d_hex_val(p[4]) : -1;
                    if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                        unsigned cp = (unsigned)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                        p += 4;
                        if (cp < 0x80u) {
                            out_buf[i++] = (char)cp;
                        } else if (cp < 0x800u && i + 2 < out_cap) {
                            out_buf[i++] = (char)(0xC0u | (cp >> 6));
                            out_buf[i++] = (char)(0x80u | (cp & 0x3Fu));
                        } else if (i + 3 < out_cap) {
                            out_buf[i++] = (char)(0xE0u | (cp >> 12));
                            out_buf[i++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                            out_buf[i++] = (char)(0x80u | (cp & 0x3Fu));
                        }
                    } else {
                        out_buf[i++] = 'u';
                    }
                    break;
                }
                default:   out_buf[i++] = *p;   break;
            }
            p++;
        } else {
            out_buf[i++] = *p++;
        }
    }
    out_buf[i] = '\0';
    return (*p == '"') ? 1 : 0;
}

static int json_get_bool(const char *json, const char *key, int default_val) {
    if (!json || !key) return default_val;
    char pat[128];
    int pn = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (pn <= 0 || (size_t)pn >= sizeof(pat)) return default_val;
    const char *p = strstr(json, pat);
    if (!p) return default_val;
    p += pn;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return default_val;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (strncmp(p, "true", 4) == 0)  return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return default_val;
}

static int json_get_int(const char *json, const char *key, int default_val) {
    if (!json || !key) return default_val;
    char pat[128];
    int pn = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (pn <= 0 || (size_t)pn >= sizeof(pat)) return default_val;
    const char *p = strstr(json, pat);
    if (!p) return default_val;
    p += pn;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return default_val;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p == '"') p++;
    if ((*p >= '0' && *p <= '9') || *p == '-') return atoi(p);
    return default_val;
}

static LilaEvolveKind evolve_kind_from_str(const char *s, int *ok) {
    *ok = 1;
    if (!s) { *ok = 0; return LE_KIND_MODULE_PATCH; }
    if (strcmp(s, "prompt") == 0) return LE_KIND_PROMPT;
    if (strcmp(s, "tool_desc") == 0) return LE_KIND_TOOL_DESC;
    if (strcmp(s, "procedure") == 0) return LE_KIND_PROCEDURE;
    if (strcmp(s, "skill") == 0) return LE_KIND_SKILL;
    if (strcmp(s, "memory_policy") == 0) return LE_KIND_MEMORY_POLICY;
    if (strcmp(s, "module_patch") == 0) return LE_KIND_MODULE_PATCH;
    *ok = 0;
    return LE_KIND_MODULE_PATCH;
}

static const char *evolve_scope_for_kind(LilaEvolveKind k) {
    switch (k) {
        case LE_KIND_PROMPT: return "prompt";
        case LE_KIND_TOOL_DESC: return "prompt";
        case LE_KIND_PROCEDURE: return "procedure";
        case LE_KIND_MEMORY_POLICY: return "procedure";
        case LE_KIND_SKILL: return "module";
        case LE_KIND_MODULE_PATCH: return "module";
        default: return "module";
    }
}

static const char *evolve_verdict_str(LilaEvalVerdict v) {
    switch (v) {
        case LE_EVAL_PASS: return "pass";
        case LE_EVAL_FAIL: return "fail";
        case LE_EVAL_ERROR: return "error";
        default: return "pending";
    }
}

static void evolve_new_nonce(char out[33]) {
    static const char hex[] = "0123456789abcdef";
    uint8_t b[16];
    if (lila_hal_random_bytes(b, sizeof(b)) != 0) {
        uint64_t t = lila_hal_now_ms();
        for (int i = 0; i < 16; ++i) b[i] = (uint8_t)((t >> ((i % 8) * 8)) ^ (uint8_t)(i * 37));
    }
    for (int i = 0; i < 16; ++i) {
        out[i * 2] = hex[(b[i] >> 4) & 0x0F];
        out[i * 2 + 1] = hex[b[i] & 0x0F];
    }
    out[32] = '\0';
}

/* Accepts either a JSON string ("a,b,c") or a JSON array of strings. */
static int json_get_string_or_array(const char *json, const char *key, char *out, size_t out_cap) {
    if (!json || !key || !out || out_cap == 0) return 0;
    out[0] = '\0';
    char pat[96];
    int pn = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (pn <= 0 || (size_t)pn >= sizeof(pat)) return 0;
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += pn;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p == '"') return json_get_string(json, key, out, out_cap);
    if (*p != '[') return 0;
    p++;
    size_t o = 0;
    int found = 0;
    while (*p && *p != ']') {
        while (*p && *p != '"' && *p != ']') p++;
        if (*p != '"') break;
        p++;
        if (found && o + 1 < out_cap) out[o++] = ',';
        while (*p && *p != '"' && o + 1 < out_cap) {
            if (*p == '\\' && p[1]) p++;
            out[o++] = *p++;
        }
        if (*p == '"') p++;
        found = 1;
    }
    out[o] = '\0';
    return found;
}

static _Thread_local int t_http_keep_alive = 0;

static int req_wants_keep_alive(const char *req) {
    if (!req) return 0;
    const char *end = strstr(req, "\r\n\r\n");
    size_t hlen = end ? (size_t)(end - req) : strlen(req);
    for (size_t i = 0; i + 16 < hlen; ++i) {
        if (i == 0 || req[i - 1] == '\n') {
            if ((req[i] == 'C' || req[i] == 'c') && strncmp(req + i + 1, "onnection:", 10) == 0) {
                const char *v = req + i + 11;
                while (*v == ' ' || *v == '\t') v++;
                if ((v[0] == 'k' || v[0] == 'K') && strncmp(v + 1, "eep-alive", 9) == 0) return 1;
            }
        }
    }
    return 0;
}

static int write_http_ctype(char *buf, size_t cap, int status, const char *reason,
                            const char *ctype, const char *body) {
    size_t blen = strlen(body);
    return snprintf(
        buf, cap,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "Cache-Control: no-store\r\n"
        "\r\n%s",
        status, reason, ctype, blen, t_http_keep_alive ? "keep-alive" : "close", body
    );
}

static int write_http_json(char *buf, size_t cap, int status, const char *reason, const char *body) {
    return write_http_ctype(buf, cap, status, reason, "application/json", body);
}

static int check_bearer_auth(const LilaDaemon *d, const char *req) {
    const char *h = req;
    while (*h) {
        if ((h == req || h[-1] == '\n') &&
            (strncmp(h, "Authorization:", 14) == 0 || strncmp(h, "authorization:", 14) == 0)) {
            h += 14;
            while (*h == ' ' || *h == '\t') h++;
            if (strncmp(h, "Bearer ", 7) != 0) return 0;
            h += 7;
            const char *end = h;
            while (*end && *end != '\r' && *end != '\n') end++;
            size_t tok_len = (size_t)(end - h);
            size_t exp_len = strlen(d->token);
            if (tok_len != exp_len) return 0;
            return lila_ct_equal((const uint8_t *)h, (const uint8_t *)d->token, exp_len);
        }
        if (h[0] == '\r' && h[1] == '\n' && h[2] == '\r' && h[3] == '\n') break;
        h++;
    }
    return 0;
}

static int parse_content_length(const char *headers, size_t header_len) {
    for (size_t i = 0; i + 15 < header_len; ++i) {
        if (i == 0 || headers[i - 1] == '\n') {
            const char *p = headers + i;
            if ((p[0] == 'C' || p[0] == 'c') &&
                (p[1] == 'o' || p[1] == 'O') &&
                (p[8] == 'L' || p[8] == 'l')) {
                char tag[16];
                for (int k = 0; k < 15; ++k) tag[k] = (char)tolower((unsigned char)p[k]);
                tag[15] = '\0';
                if (strcmp(tag, "content-length:") == 0) {
                    return atoi(p + 15);
                }
            }
        }
    }
    return 0;
}

static void on_duplex_frame(const char *b64_jpeg, const char *evidence, void *ctx);

static void daemon_seed_chat_ctx_from_events(LilaDaemon *d);

static void daemon_infer_state_path(char *out, size_t cap) {
    const char *home = getenv("HOME");
    if (!home || !home[0]) home = "/tmp";
    snprintf(out, cap, "%s/.config/lila/inference_state.json", home);
}

static void daemon_save_inference_state(const char *prov, const char *url, const char *model, const char *key) {
    char p[512];
    daemon_infer_state_path(p, sizeof(p));
    FILE *f = fopen(p, "wb");
    if (!f) return;
#ifndef _WIN32
    chmod(p, 0600);
#endif
    char ep[64] = {0}, eu[512] = {0}, em[256] = {0}, ek[512] = {0};
    json_escape(prov ? prov : "", ep, sizeof(ep));
    json_escape(url ? url : "", eu, sizeof(eu));
    json_escape(model ? model : "", em, sizeof(em));
    json_escape(key ? key : "", ek, sizeof(ek));
    fprintf(f, "{\"provider\":\"%s\",\"base_url\":\"%s\",\"model\":\"%s\",\"api_key\":\"%s\"}\n",
            ep, eu, em, ek);
    fclose(f);
}

static int daemon_load_inference_state(char *prov, size_t pcap, char *url, size_t ucap,
                                       char *model, size_t mcap, char *key, size_t kcap) {
    char p[512];
    daemon_infer_state_path(p, sizeof(p));
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    char buf[2048] = {0};
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    if (n == 0) return -1;
    (void)json_get_string(buf, "provider", prov, pcap);
    (void)json_get_string(buf, "base_url", url, ucap);
    (void)json_get_string(buf, "model", model, mcap);
    (void)json_get_string(buf, "api_key", key, kcap);
    return prov[0] ? 0 : -1;
}

LilaDaemon *lila_daemon_create(const LilaDaemonConfig *cfg) {
    if (!cfg || !cfg->api_token || strlen(cfg->api_token) < 32) return NULL;
    LilaDaemon *d = (LilaDaemon *)calloc(1, sizeof(LilaDaemon));
    if (!d) return NULL;
    d->cfg = *cfg;
    snprintf(d->token, sizeof(d->token), "%s", cfg->api_token);
    if (cfg->profile_path) snprintf(d->profile_path, sizeof(d->profile_path), "%s", cfg->profile_path);

#ifndef _WIN32
    pthread_mutex_init(&d->state_mu, NULL);
    pthread_mutex_init(&d->asi_mu, NULL);
    pthread_cond_init(&d->event_cond, NULL);
    pthread_mutex_init(&d->tts_mu, NULL);
    d->tts_pid    = -1;
    d->tts_in_fd  = -1;
    d->tts_out_fd = -1;
#endif

    lila_oia_init(&d->oia);
    load_oia_profile(d);
    lila_hub_init(&d->hub);
    lila_sandbox_assess_host(&d->sandbox_iso);
    lila_perception_init(&d->perception);
    lila_workstation_init(&d->workstation);
    lila_cap_init(&d->caps);
    {
        static const char *const core_caps[] = {
            "system.hardware", "hub.systems", "hub.devices",
            "sandbox.builder", "workspace.files", "shell.sandboxed",
            "media.sensa", "voice.vtalks", "security.oia",
            "code.review", "research.synth", NULL
        };
        uint64_t now_c = lila_hal_now_ms();
        for (int ci = 0; core_caps[ci]; ++ci) {
            (void)lila_cap_activate(&d->caps, core_caps[ci], "lila", now_c);
        }
    }
    lila_harness_init(&d->harness);
    lila_ui_frame_store_init(&d->uiframe);
    lila_tokens_init(&d->tokens);
    lila_ledger_init(&d->ledger);
    lila_registry_init(&d->registry);
    (void)lila_catalog_register(&d->registry);
    (void)lila_tool_handlers_attach(&d->registry);
    {
        const char *hp = getenv("LILA_HARNESS_PROFILE");
        if (!hp || (!strcmp(hp, "supervised") && 0)) hp = "supervised";
        if (strcmp(hp, "observe") != 0 && strcmp(hp, "delegated") != 0) hp = "supervised";
        snprintf(d->harness_profile, sizeof(d->harness_profile), "%s", hp);
        d->harness.auto_approve = (strcmp(hp, "delegated") == 0) ? 1 : 0;
    }
    snprintf(d->exec_mode, sizeof(d->exec_mode), "foreground");
    (void)lila_sensa_init(&d->sensa, NULL);
    lila_tasks_init(&d->tasks);
    lila_act_init(&d->act);
    lila_context_init(&d->chat_ctx);
    d->latest_screen_b64 = (char *)calloc(1, 1048576);

    const char *home_dir = getenv("HOME");
    lila_skills_init(&d->skills, home_dir);
    (void)daemon_load_dynamic_tools(d);
    if (home_dir && home_dir[0]) {
        char mem_root[512];
        snprintf(mem_root, sizeof(mem_root), "%.420s/.local/share/lila/ember_diaries", home_dir);
        char mem_err[128] = {0};
        d->ember = lila_ember_open(mem_root, mem_err, sizeof(mem_err));
        if (!d->ember) {
            fprintf(stderr, "[lila-daemon-c11] Ember Diaries warning: %s\n",
                    mem_err[0] ? mem_err : "open_failed");
        }
        {
            char conv_root[512];
            snprintf(conv_root, sizeof(conv_root), "%.400s/.local/share/lila/conversations", home_dir);
            char conv_err[64] = {0};
                d->conversations = lila_conv_open(conv_root, conv_err, sizeof(conv_err));
            snprintf(d->conv_thread, sizeof(d->conv_thread), "main");
            snprintf(d->conv_session, sizeof(d->conv_session), "session-%llu", (unsigned long long)lila_hal_now_ms());
            daemon_seed_chat_ctx_from_events(d);
        }
        snprintf(d->history_path, sizeof(d->history_path), "%s/.local/share/lila/conversations/history.jsonl", home_dir);
        ensure_parent_dir_path(d->history_path);
        snprintf(d->ledger_path, sizeof(d->ledger_path), "%.420s/.local/share/lila/runs/ledger.jsonl", home_dir);
        ensure_parent_dir_path(d->ledger_path);
        {
            /* Resume the hash-chained ledger across daemon restarts; a tampered
               or malformed file is left in place and verification reports it. */
            int led_bad = 0;
            LilaLedger resumed;
            if (lila_ledger_load_file(&resumed, d->ledger_path, &led_bad) == 0) {
                d->ledger = resumed;
            } else if (led_bad > 0) {
                fprintf(stderr, "[lila-daemon-c11] verifier ledger chain invalid at line %d\n", led_bad);
            }
        }
        snprintf(d->traces_path, sizeof(d->traces_path), "%.420s/.local/share/lila/runs/traces.jsonl", home_dir);
        {
            /* Signed, per-principal capability token store persisted alongside runs. */
            snprintf(d->tokens_path, sizeof(d->tokens_path), "%.420s/.local/share/lila/runs/tokens.tsv", home_dir);
            ensure_parent_dir_path(d->tokens_path);
            uint8_t secret[32];
            int have_key = 0;
            {
                char kpath[560];
                snprintf(kpath, sizeof(kpath), "%s.key", d->tokens_path);
                FILE *kf = fopen(kpath, "rb");
                if (kf) {
                    char hx[128] = {0};
                    size_t n = fread(hx, 1, sizeof(hx) - 1, kf);
                    fclose(kf);
                    hx[n] = '\0';
                    while (n > 0 && (hx[n - 1] == '\n' || hx[n - 1] == '\r')) hx[--n] = '\0';
                    if (lila_tokens_set_secret_hex(&d->tokens, hx) == 0) have_key = 1;
                }
            }
            if (!have_key && lila_hal_random_bytes(secret, sizeof(secret)) == 0) {
                lila_tokens_set_secret(&d->tokens, secret);
                char hx[LILA_TOKEN_SECRET_CAP];
                lila_tokens_export_secret_hex(&d->tokens, hx);
                char kpath[560];
                snprintf(kpath, sizeof(kpath), "%s.key", d->tokens_path);
                FILE *kf = fopen(kpath, "wb");
                if (kf) { fputs(hx, kf); fclose(kf); }
            }
            (void)lila_tokens_load(&d->tokens, d->tokens_path);
        }
        {
            snprintf(d->evolve_root, sizeof(d->evolve_root), "%.400s/.local/share/lila/evolve", home_dir);
            snprintf(d->release_root, sizeof(d->release_root), "%.400s/.local/share/lila/release", home_dir);
            LilaEvolveBudget eb;
            memset(&eb, 0, sizeof(eb));
            eb.max_iterations = 8;
            eb.max_tokens = 8000;
            eb.eval_timeout_ms = 30000;
            eb.storage_bytes = 16ULL * 1024ULL * 1024ULL;
            eb.max_concurrent = 2;
            eb.require_oia_promote = 1;
            char eerr[128] = {0};
            d->evolve = lila_evolve_open(d->evolve_root, &eb, eerr, sizeof(eerr));
            if (d->evolve) {
                lila_evolve_set_release_root(d->evolve, d->release_root);
            } else {
                fprintf(stderr, "[lila-daemon-c11] lila_evolve warning: %s\n",
                        eerr[0] ? eerr : "open_failed");
            }
        }
        /* Conversation history lives in the append-only events log; thread context is reconstructed per turn. */
        char dev_path[512];
        snprintf(dev_path, sizeof(dev_path), "%s/.local/share/lila/hub_devices.tsv", home_dir);
        ensure_parent_dir_path(dev_path);
        lila_hub_set_devices_file(&d->hub, dev_path);
        (void)lila_hub_load_devices(&d->hub);
    }

    /* Select inference backend: Anthropic, DeepSeek, Qwen/DashScope,
       generic OpenAI-compatible, or native ASI (default).
       DeepSeek and Qwen use the OpenAI-compatible chat/tool protocol; their
       default endpoints and key env vars are resolved here so they are
       first-class named providers. */
    {
        char sp_prov[32] = {0}, sp_url[256] = {0}, sp_model[128] = {0}, sp_key[256] = {0};
        const char *prov  = cfg->llm_provider ? cfg->llm_provider : "";
        const char *burl  = cfg->llm_base_url;
        const char *model = cfg->llm_model;
        const char *key   = cfg->llm_api_key;
        if (!prov[0] && (!burl || !burl[0]) && (!model || !model[0]) &&
            daemon_load_inference_state(sp_prov, sizeof(sp_prov), sp_url, sizeof(sp_url),
                                        sp_model, sizeof(sp_model), sp_key, sizeof(sp_key)) == 0 &&
            strcmp(sp_prov, "asi") != 0) {
            prov  = sp_prov;
            burl  = sp_url[0] ? sp_url : burl;
            model = sp_model[0] ? sp_model : model;
            key   = sp_key[0] ? sp_key : key;
        }
        int is_ds  = (strcmp(prov, "deepseek") == 0);
        int is_qw  = (strcmp(prov, "qwen") == 0 || strcmp(prov, "dashscope") == 0 || strcmp(prov, "alibaba") == 0);
        if (is_ds) {
            if (!burl || !burl[0]) burl = "https://api.deepseek.com/v1";
            if (!model || !model[0]) model = "deepseek-chat";
            if (!key || !key[0]) { const char *ek = getenv("DEEPSEEK_API_KEY"); if (ek && ek[0]) key = ek; }
        } else if (is_qw) {
            if (!burl || !burl[0]) burl = "https://dashscope.aliyuncs.com/compatible-mode/v1";
            if (!model || !model[0]) model = "qwen-plus";
            if (!key || !key[0]) {
                const char *ek = getenv("DASHSCOPE_API_KEY");
                if (!ek || !ek[0]) ek = getenv("QWEN_API_KEY");
                if (ek && ek[0]) key = ek;
            }
        }
        if (strcmp(prov, "anthropic") == 0 && model && model[0]) {
            LilaAnthropicConfig acfg;
            memset(&acfg, 0, sizeof(acfg));
            acfg.base_url    = burl;
            acfg.model       = model;
            acfg.api_key     = key;
            acfg.timeout_sec = 120;
            d->infer = lila_infer_open_anthropic(&acfg, d->asi_err, sizeof(d->asi_err));
            if (!d->infer) {
                fprintf(stderr, "[lila-daemon-c11] Anthropic init warning: %s\n", d->asi_err);
            }
        } else if ((is_ds || is_qw) ||
                   (burl && burl[0] && model && model[0])) {
            LilaOpenAiCompatConfig ocfg;
            memset(&ocfg, 0, sizeof(ocfg));
            ocfg.base_url    = burl;
            ocfg.model       = model;
            ocfg.api_key     = key;
            ocfg.timeout_sec = 120;
            d->infer = lila_infer_open_openai_compat(&ocfg, d->asi_err, sizeof(d->asi_err));
            if (!d->infer) {
                fprintf(stderr, "[lila-daemon-c11] OpenAI-compat init warning: %s\n", d->asi_err);
            }
        } else if (cfg->asi_lib_path && cfg->asi_lib_path[0] &&
                   cfg->asi_model_path && cfg->asi_model_path[0]) {
            LilaAsiBridgeConfig acfg;
            memset(&acfg, 0, sizeof(acfg));
            acfg.lib_path   = cfg->asi_lib_path;
            acfg.model_path = cfg->asi_model_path;
            acfg.max_ctx    = cfg->asi_max_ctx ? cfg->asi_max_ctx : 8192u;
            acfg.n_threads  = cfg->asi_n_threads ? cfg->asi_n_threads : 2u;
            d->infer = lila_infer_open_asi(&acfg, d->asi_err, sizeof(d->asi_err));
            if (!d->infer) {
                fprintf(stderr, "[lila-daemon-c11] ASI bridge warning: %s\n", d->asi_err);
            }
        }
    }

    LilaInferInfo iinfo;
    lila_infer_get_info(d->infer, &iinfo);

    /* Register core Pure-C11 standalones on the LilaHub Connector Board (auto-discovered, zero settings) */
    const LilaPluginDescriptorV1 builtin_mods[] = {
        { LILA_HUB_ABI_VERSION, LILA_MOD_ASI,          "lila-asi",          iinfo.engine_version[0] ? iinfo.engine_version : "2.7.0", "Inference C11 backend", NULL, NULL, NULL },
        { LILA_HUB_ABI_VERSION, LILA_MOD_OIA,          "lila-oia",          "1.0.0", "C11 PBKDF2-SHA256 OIA",                      NULL, NULL, NULL },
        { LILA_HUB_ABI_VERSION, LILA_MOD_SANDBOX,      "lila-sandbox",      "2.8.0", "C11 recursive learning isolation broker",    NULL, NULL, NULL },
        { LILA_HUB_ABI_VERSION, LILA_MOD_SENTINEL,     "lila-sentinel",     "1.0.0", "C11 host health triage",                     NULL, NULL, NULL },
        { LILA_HUB_ABI_VERSION, LILA_MOD_PERCEPTION,   "lila-perception",   "3.0.0", "C11 Blue Knight UI tree + DPI + dHash64 + Eye", NULL, NULL, NULL },
        { LILA_HUB_ABI_VERSION, LILA_MOD_VTALKS,       "lila-vtalks",       "2.0.0", "C11 Full-Duplex AEC+DTD + Turn-Taking + StressBridge", NULL, NULL, NULL },
        { LILA_HUB_ABI_VERSION, LILA_MOD_SENSA,        "lila-sensa",        "1.0.0", "C11 Sensa vision & audio kernels",           NULL, NULL, NULL },
        { LILA_HUB_ABI_VERSION, LILA_MOD_CAPABILITIES, "lila-capabilities", "2.9.0", "C11 capability engine + unlimited Skill Book", NULL, NULL, NULL },
        { LILA_HUB_ABI_VERSION, LILA_MOD_HARNESS,      "lila-harness",      "3.0.0", "C11 Blue Knight + Parallel Subagents + MCP + 6-Clock + Relay", NULL, NULL, NULL },
        { LILA_HUB_ABI_VERSION, LILA_MOD_MEMORY,       "lila-ember",        "1.0.0", "C11 Ember Diaries harness memory (.ember filesystem)", NULL, NULL, NULL },
        { LILA_HUB_ABI_VERSION, LILA_MOD_EVOLVE,       "lila-evolve",       "1.0.0", "C11 Nexora evolution engine (proposals, candidates, reproducible evals, approval binding, lineage)", NULL, NULL, NULL },
        { LILA_HUB_ABI_VERSION, LILA_MOD_RELEASE,      "lila-release",      "1.0.0", "C11 protected release/rollback kernel (immutable versions, hash-chained ledger)", NULL, NULL, NULL },
        { LILA_HUB_ABI_VERSION, LILA_MOD_REPLAY,       "lila-replay",       "1.0.0", "C11 trajectory replay and observer analysis over recorded runs", NULL, NULL, NULL },
    };
    d->subagents_cap = 16;
    d->subagents = (LilaSubagentSlot **)calloc((size_t)d->subagents_cap, sizeof(LilaSubagentSlot *));
    for (size_t i = 0; i < sizeof(builtin_mods) / sizeof(builtin_mods[0]); ++i) {
        lila_hub_register_static(&d->hub, &builtin_mods[i], "builtin-c11");
    }
    lila_hub_discover_plugins(&d->hub, getenv("LILA_PLUGINS_EXTRA_DIR"));

    d->started_ms = lila_hal_now_ms();
    d->listen_fd = LILA_INVALID_SOCK;

    /* Optional mTLS HTTPS */
    if (cfg->tls_server_cert && cfg->tls_server_cert[0] &&
        cfg->tls_server_key && cfg->tls_server_key[0]) {
        LilaTlsConfig tcfg;
        memset(&tcfg, 0, sizeof(tcfg));
        tcfg.server_cert_path          = cfg->tls_server_cert;
        tcfg.server_key_path           = cfg->tls_server_key;
        tcfg.client_ca_path            = cfg->tls_client_ca;
        tcfg.allowed_client_sha256_hex = cfg->tls_allowed_client_sha256;
        char terr[256] = {0};
        d->tls = lila_tls_create(&tcfg, terr, sizeof(terr));
        if (!d->tls) {
            fprintf(stderr, "[lila-daemon-c11] TLS init failed: %s\n", terr);
            lila_daemon_destroy(d);
            return NULL;
        }
    }

    d->duplex = lila_duplex_start(8766, d->token, on_duplex_frame, d);

    return d;
}

void lila_daemon_destroy(LilaDaemon *d) {
    if (!d) return;
    d->stop_flag = 1;
    d->cancel_flag = 1;
#ifndef _WIN32
    for (int w = 0; w < 40; ++w) {
        pthread_mutex_lock(&d->state_mu);
        int rem = d->active_subagents;
        pthread_mutex_unlock(&d->state_mu);
        if (rem <= 0) break;
        struct timespec ts_w = { 0, 50000000L };
        nanosleep(&ts_w, NULL);
    }
#endif
    if (d->listen_fd != LILA_INVALID_SOCK) {
        lila_close_sock(d->listen_fd);
        d->listen_fd = LILA_INVALID_SOCK;
    }
#ifndef _WIN32
    if (d->task_thread_started) {
        pthread_join(d->task_thread, NULL);
        d->task_thread_started = 0;
    }
    if (d->tts_pid > 0) {
        if (d->tts_in_fd >= 0) {
            ssize_t wn = write(d->tts_in_fd, "__QUIT__\n", 9);
            (void)wn;
            close(d->tts_in_fd);
        }
        if (d->tts_out_fd >= 0) close(d->tts_out_fd);
        waitpid(d->tts_pid, NULL, 0);
        d->tts_pid = -1;
    }
    pthread_mutex_destroy(&d->tts_mu);
#endif
    if (d->duplex) { lila_duplex_stop(d->duplex); d->duplex = NULL; }
    if (d->live) { lila_live_close(d->live); d->live = NULL; }
    if (d->infer) { lila_infer_close(d->infer); d->infer = NULL; }
    if (d->tls) { lila_tls_destroy(d->tls);      d->tls = NULL; }
    lila_sensa_shutdown(&d->sensa);
    lila_hub_shutdown(&d->hub);
    lila_skills_free(&d->skills);
    if (d->ember) { lila_ember_close(d->ember); d->ember = NULL; }
    if (d->conversations) { lila_conv_close(d->conversations); d->conversations = NULL; }
    if (d->evolve) { lila_evolve_close(d->evolve); d->evolve = NULL; }
    free(d->latest_screen_b64);
    free(d->latest_ui_tree_json);
    if (d->subagents) {
        for (int i = 0; i < d->subagents_cap; ++i) {
            free(d->subagents[i]);
        }
        free(d->subagents);
    }
#ifndef _WIN32
    pthread_cond_destroy(&d->event_cond);
    pthread_mutex_destroy(&d->state_mu);
    pthread_mutex_destroy(&d->asi_mu);
#endif
    lila_secure_zero(d, sizeof(*d));
    free(d);
}

int lila_daemon_has_tls(const LilaDaemon *d) { return (d && d->tls) ? 1 : 0; }
int lila_daemon_has_asi(const LilaDaemon *d) { return (d && lila_infer_is_ready(d->infer)) ? 1 : 0; }

void lila_daemon_request_stop(LilaDaemon *d) {
    if (!d) return;
    d->stop_flag = 1;
    d->cancel_flag = 1;
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
    pthread_cond_broadcast(&d->event_cond);
    pthread_mutex_unlock(&d->state_mu);
#endif
    if (d->listen_fd != LILA_INVALID_SOCK) {
        lila_close_sock(d->listen_fd);
        d->listen_fd = LILA_INVALID_SOCK;
    }
}

/* ------------------------------------------------------------------------- */
/* 3. HTTP Router (Headless + Live Socket + SSE Streaming /chat)             */
/* ------------------------------------------------------------------------- */

typedef struct ConnIo ConnIo;
static int conn_write(ConnIo *io, const void *buf, int len);

static uint64_t emit_event_and_wake(LilaDaemon *d, const char *kind, const char *title, const char *detail) {
    uint64_t seq = lila_tasks_emit_event(&d->tasks, kind, title, detail);
#ifndef _WIN32
    pthread_cond_broadcast(&d->event_cond);
#endif
    return seq;
}


static int daemon_tool_is_inline_approval(const char *tool) {
    if (!tool) return 0;
    if (strcmp(tool, "host_control") == 0 || strcmp(tool, "host_open") == 0 ||
        strcmp(tool, "device_act") == 0 || strcmp(tool, "schedule_task") == 0 ||
        strcmp(tool, "skill_author") == 0 || strcmp(tool, "skill_run") == 0 ||
        strcmp(tool, "skill_save") == 0 || strcmp(tool, "skill_forget") == 0 ||
        strcmp(tool, "mcp_call") == 0) return 1;
    /* Dynamic skill tools (skill_<name>) are approval-gated inline tools. */
    if (strncmp(tool, "skill_", 6) == 0 && strcmp(tool, "skill_list") != 0) return 1;
    return 0;
}

static int daemon_grant_check(LilaDaemon *d, uint64_t key) {
    int ok = 0;
    uint64_t now = lila_hal_now_ms();
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    for (int i = 0; i < 16; ++i) {
        if (d->grants[i].key == key && d->grants[i].expires_ms > now) { ok = 1; break; }
    }
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
    return ok;
}

static void daemon_grant_add(LilaDaemon *d, uint64_t key) {
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    int slot = 0;
    uint64_t oldest = d->grants[0].expires_ms;
    for (int i = 0; i < 16; ++i) {
        if (d->grants[i].key == 0 || d->grants[i].expires_ms <= lila_hal_now_ms()) { slot = i; break; }
        if (d->grants[i].expires_ms < oldest) { oldest = d->grants[i].expires_ms; slot = i; }
    }
    d->grants[slot].key = key;
    d->grants[slot].expires_ms = lila_hal_now_ms() + 300000ULL; /* 5 min grant */
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
}

/* Synchronous wait for an owner decision on a pending approval. */
static int daemon_wait_approval(LilaDaemon *d, const char *inv_id, volatile int *cancel) {
    if (!d || !inv_id || !inv_id[0]) return -1;
    uint64_t deadline = lila_hal_now_ms() + 60000ULL;
    for (;;) {
        int state = 0;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        for (int i = 0; i < LILA_HARNESS_MAX_APPROVALS; ++i) {
            if (strcmp(d->harness.approvals[i].invocation_id, inv_id) == 0) {
                state = (int)d->harness.approvals[i].state;
                break;
            }
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (state == LILA_APP_APPROVED) return 1;
        if (state == LILA_APP_REJECTED || state == LILA_APP_EXPIRED) return -1;
        if (cancel && *cancel) return 0;
        if (lila_hal_now_ms() >= deadline) return 0;
#ifdef _WIN32
        Sleep(100);
#else
        struct timespec ts = { 0, 100000000L };
        nanosleep(&ts, NULL);
#endif
    }
}


static void daemon_start_new_thread(LilaDaemon *d, const char *requested, char out_thread[48]) {
    if (!d) return;
    char th[48] = {0};
    if (requested && requested[0]) {
        size_t o = 0;
        for (const char *p = requested; *p && o + 1 < sizeof(th); ++p) {
            unsigned char c = (unsigned char)*p;
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '-' || c == '_') th[o++] = (char)c;
            else if (c == ' ' && o > 0 && th[o - 1] != '-') th[o++] = '-';
        }
        th[o] = '\0';
    }
    if (!th[0]) {
        snprintf(th, sizeof(th), "chat-%llu", (unsigned long long)lila_hal_now_ms());
    }
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    snprintf(d->conv_thread, sizeof(d->conv_thread), "%s", th);
    snprintf(d->conv_session, sizeof(d->conv_session), "session-%llu", (unsigned long long)lila_hal_now_ms());
    lila_context_init(&d->chat_ctx);
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
    if (out_thread) snprintf(out_thread, 48, "%s", th);
}

static _Thread_local int tl_subagent_depth = 0;
static _Thread_local char tl_subagent_role[64];
static _Thread_local int tl_subagent_token_budget = 0;
static _Thread_local int tl_subagent_tokens_used = 0;
static int subagent_spawn_ex(LilaDaemon *d, const char *role, const char *prompt, int token_budget,
                             char *out_id, size_t id_cap);

static int run_chat_with_tools_ex(
    LilaDaemon *d,
    const char *user_text,
    const char *image_b64,
    LilaContextWindow *ctx_override,
    volatile int *cancel_override,
    int parallel_worker,
    LilaAsiTokenCallback on_token,
    void *token_ctx,
    ConnIo *sse_io,
    char *out_reply,
    size_t out_cap,
    char *out_tools_json,
    size_t out_tools_cap,
    LilaAsiGenStats *out_stats
);

static int run_chat_with_tools(
    LilaDaemon *d,
    const char *user_text,
    const char *image_b64,
    LilaAsiTokenCallback on_token,
    void *token_ctx,
    ConnIo *sse_io,
    char *out_reply,
    size_t out_cap,
    char *out_tools_json,
    size_t out_tools_cap,
    LilaAsiGenStats *out_stats
) {
    return run_chat_with_tools_ex(
        d, user_text, image_b64, NULL, NULL, 0,
        on_token, token_ctx, sse_io, out_reply, out_cap,
        out_tools_json, out_tools_cap, out_stats
    );
}

typedef struct {
    LilaDaemon *d;
    int         slot;
} LilaSubagentArg;

#ifndef _WIN32
static void *subagent_worker_fn(void *arg) {
    LilaSubagentArg *sa = (LilaSubagentArg *)arg;
    if (!sa || !sa->d || !sa->d->subagents) { free(sa); return NULL; }
    LilaDaemon *d = sa->d;
    int idx = sa->slot;
    free(sa);

    char prompt_copy[1024] = {0};
    char id_copy[24] = {0};
    char role_copy[64] = {0};
    int depth_copy = 1;
    int budget_copy = 0;
    LilaContextWindow *sub_ctx = NULL;
    volatile int *sub_cancel = NULL;
    pthread_mutex_lock(&d->state_mu);
    if (d->subagents && idx >= 0 && idx < d->subagents_cap && d->subagents[idx]) {
        LilaSubagentSlot *s = d->subagents[idx];
        snprintf(prompt_copy, sizeof(prompt_copy), "%s", s->prompt);
        snprintf(id_copy, sizeof(id_copy), "%s", s->id);
        snprintf(role_copy, sizeof(role_copy), "%s", s->role);
        depth_copy = s->depth > 0 ? s->depth : 1;
        budget_copy = s->token_budget;
        sub_ctx = &s->sub_ctx;
        sub_cancel = &s->cancel_flag;
    }
    pthread_mutex_unlock(&d->state_mu);

    char *reply = (char *)calloc(1, 16384);
    int rc = -1;
    if (reply && !d->stop_flag && sub_ctx) {
        LilaAsiGenStats st;
        memset(&st, 0, sizeof(st));
        char wrapped[1300];
        snprintf(wrapped, sizeof(wrapped),
                 "[SUBAGENT ROLE: %.60s | depth %d/2] Complete only the delegated task and report a concise structured result.\nTASK: %.1000s",
                 role_copy, depth_copy, prompt_copy);
        tl_subagent_depth = depth_copy;
        snprintf(tl_subagent_role, sizeof(tl_subagent_role), "%s", role_copy);
        tl_subagent_token_budget = budget_copy;
        tl_subagent_tokens_used = 0;
        rc = run_chat_with_tools_ex(d, wrapped, NULL, sub_ctx, sub_cancel, 1,
                                    NULL, NULL, NULL, reply, 16384, NULL, 0, &st);
        tl_subagent_depth = 0;
        tl_subagent_role[0] = '\0';
        tl_subagent_token_budget = 0;
    }

    pthread_mutex_lock(&d->state_mu);
    if (d->subagents && idx >= 0 && idx < d->subagents_cap && d->subagents[idx]) {
        LilaSubagentSlot *s = d->subagents[idx];
        int is_blocked = (reply && strncmp(reply, "BLOCKED_QUESTION:", 17) == 0);
        if (is_blocked) {
            const char *q = reply + 17;
            while (*q == ' ') q++;
            snprintf(s->status, sizeof(s->status), "blocked");
            snprintf(s->question, sizeof(s->question), "%.511s", q);
            snprintf(s->result, sizeof(s->result), "%.16383s", q);
        } else {
            snprintf(s->status, sizeof(s->status), "%s", (rc == 0) ? "done" : "error");
            snprintf(s->result, sizeof(s->result), "%s",
                     (reply && reply[0]) ? reply : (rc == 0 ? "Completed." : "subagent_execution_failed"));
        }
        s->finished_ms = lila_hal_now_ms();
        s->tokens_used = tl_subagent_tokens_used;
        s->budget_exhausted = (s->token_budget > 0 && s->tokens_used >= s->token_budget) ? 1 : 0;
        if (s->token_id[0]) {
            (void)lila_tokens_revoke(&d->tokens, s->token_id);
        }
        if (d->active_subagents > 0) d->active_subagents--;
        char msg[256], tmsg[192];
        snprintf(msg, sizeof(msg), "Subagent %s (%s): %s", id_copy, role_copy, s->status);
        (void)emit_event_and_wake(d, is_blocked ? "subagent_blocked" : "subagent_done", id_copy, msg);
        snprintf(tmsg, sizeof(tmsg), is_blocked ? "Agent %s needs input: %.120s" : "Agent %s (%s) %s",
                 id_copy, is_blocked ? s->question : role_copy,
                 is_blocked ? "" : s->status);
        (void)emit_event_and_wake(d, "ui_control", "toast", tmsg);
    }
    pthread_mutex_unlock(&d->state_mu);
    free(reply);
    return NULL;
}
#endif

static int subagent_spawn_internal(LilaDaemon *d, const char *role, const char *prompt, char *out_id, size_t id_cap) {
    return subagent_spawn_ex(d, role, prompt, 0, out_id, id_cap);
}

static int subagent_spawn_ex(LilaDaemon *d, const char *role, const char *prompt, int token_budget,
                             char *out_id, size_t id_cap) {
    if (!d || !d->subagents || !prompt || !prompt[0]) return -1;
    if (tl_subagent_depth >= 2) return -3;      /* max delegation depth 2 */
    if (d->active_subagents >= 32) return -4;   /* bounded fan-out */
    if (token_budget <= 0) token_budget = 4096; /* default per-agent token budget */
#ifndef _WIN32
    LilaSubagentArg *sa = (LilaSubagentArg *)malloc(sizeof(LilaSubagentArg));
    if (!sa) return -1;
    pthread_mutex_lock(&d->state_mu);
#endif
    int slot = -1;
    for (int i = 0; i < d->subagents_cap; ++i) {
        if (!d->subagents[i] || !d->subagents[i]->active) { slot = i; break; }
    }
    if (slot < 0) {
        int new_cap = d->subagents_cap > 0 ? d->subagents_cap * 2 : 16;
        LilaSubagentSlot **arr = (LilaSubagentSlot **)realloc(d->subagents, (size_t)new_cap * sizeof(LilaSubagentSlot *));
        if (arr) {
            memset(arr + d->subagents_cap, 0, (size_t)(new_cap - d->subagents_cap) * sizeof(LilaSubagentSlot *));
            slot = d->subagents_cap;
            d->subagents = arr;
            d->subagents_cap = new_cap;
        }
    }
    if (slot >= 0 && !d->subagents[slot]) {
        d->subagents[slot] = (LilaSubagentSlot *)calloc(1, sizeof(LilaSubagentSlot));
        if (!d->subagents[slot]) slot = -1;
    }
    if (slot < 0) {
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
        free(sa);
#endif
        return -2;
    }
    LilaSubagentSlot *s = d->subagents[slot];
    memset(s, 0, sizeof(*s));
    s->active = 1;
    s->depth = tl_subagent_depth + 1;
    s->token_budget = token_budget;
    lila_context_init(&s->sub_ctx);
    s->cancel_flag = 0;
    d->next_subagent_num++;
    snprintf(s->id, sizeof(s->id), "sa_%u", d->next_subagent_num);
    snprintf(s->role, sizeof(s->role), "%s", (role && role[0]) ? role : "worker");
    snprintf(s->prompt, sizeof(s->prompt), "%s", prompt);
    snprintf(s->status, sizeof(s->status), "running");
    s->started_ms = lila_hal_now_ms();
    {
        char sprinc[80];
        snprintf(sprinc, sizeof(sprinc), "subagent:%.60s", s->role);
        (void)lila_tokens_issue_for(&d->tokens, sprinc, "*", "*", "subagent_scoped",
                                    120000ULL, 32, lila_hal_now_ms(), s->token_id);
    }
    if (out_id && id_cap > 0) snprintf(out_id, id_cap, "%s", s->id);
    d->active_subagents++;
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
    sa->d = d;
    sa->slot = slot;
    pthread_t th;
    if (pthread_create(&th, NULL, subagent_worker_fn, sa) == 0) {
        pthread_detach(th);
        return 0;
    }
    free(sa);
    pthread_mutex_lock(&d->state_mu);
    s->active = 0;
    snprintf(s->status, sizeof(s->status), "error");
    snprintf(s->result, sizeof(s->result), "pthread_create_failed");
    if (d->active_subagents > 0) d->active_subagents--;
    pthread_mutex_unlock(&d->state_mu);
    return -1;
#else
    return 0;
#endif
}

static void subagent_list_json(LilaDaemon *d, char *out, size_t cap) {
    if (!d || !out || cap < 32) return;
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    size_t o = (size_t)snprintf(out, cap, "{\"active\":%d,\"subagents\":[", d->active_subagents);
    int first = 1;
    if (d->subagents) {
        for (int i = 0; i < d->subagents_cap && o + 256 < cap; ++i) {
            const LilaSubagentSlot *s = d->subagents[i];
            if (!s || !s->active) continue;
            char erole[160], eres[512], eq[256], els[160];
            json_escape(s->role, erole, sizeof(erole));
            json_escape(s->result, eres, sizeof(eres));
            json_escape(s->question, eq, sizeof(eq));
            json_escape(s->last_step, els, sizeof(els));
            o += (size_t)snprintf(
                out + o, cap - o,
                "%s{\"id\":\"%s\",\"role\":\"%s\",\"status\":\"%s\",\"started_ms\":%llu,\"finished_ms\":%llu,"
                "\"token_budget\":%d,\"tokens_used\":%d,\"budget_exhausted\":%s,\"token_id\":\"%s\","
                "\"question\":\"%s\",\"last_step\":\"%s\",\"result_preview\":\"%.240s\","
                "\"structured\":{\"role\":\"%s\",\"principal\":\"subagent:%s\",\"status\":\"%s\","
                "\"depth\":%d,\"tokens_used\":%d,\"token_budget\":%d,\"budget_exhausted\":%s}}",
                first ? "" : ",", s->id, erole, s->status,
                (unsigned long long)s->started_ms, (unsigned long long)s->finished_ms,
                s->token_budget, s->tokens_used, s->budget_exhausted ? "true" : "false", s->token_id,
                eq, els, eres,
                erole, erole, s->status, s->depth, s->tokens_used, s->token_budget,
                s->budget_exhausted ? "true" : "false");
            first = 0;
        }
    }
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
    if (o + 3 < cap) { out[o++] = ']'; out[o++] = '}'; out[o] = '\0'; }
}

static int subagent_status_json(LilaDaemon *d, const char *id, char *out, size_t cap) {
    if (!d || !d->subagents || !id || !id[0] || !out || cap < 64) return -1;
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    int found = 0;
    for (int i = 0; i < d->subagents_cap; ++i) {
        const LilaSubagentSlot *s = d->subagents[i];
        if (s && s->active && strcmp(s->id, id) == 0) {
            char erole[160], eq[256];
            char *eres = (char *)calloc(1, 8192);
            json_escape(s->role, erole, sizeof(erole));
            json_escape(s->question, eq, sizeof(eq));
            if (eres) json_escape(s->result, eres, 8192);
            snprintf(out, cap,
                     "{\"ok\":true,\"id\":\"%s\",\"role\":\"%s\",\"status\":\"%s\","
                     "\"started_ms\":%llu,\"finished_ms\":%llu,\"token_budget\":%d,\"tokens_used\":%d,"
                     "\"budget_exhausted\":%s,\"token_id\":\"%s\",\"question\":\"%s\",\"result\":\"%s\","
                     "\"structured\":{\"role\":\"%s\",\"principal\":\"subagent:%s\",\"status\":\"%s\","
                     "\"depth\":%d,\"tokens_used\":%d,\"token_budget\":%d,\"budget_exhausted\":%s,"
                     "\"summary\":\"%.240s\"}}",
                     s->id, erole, s->status,
                     (unsigned long long)s->started_ms, (unsigned long long)s->finished_ms,
                     s->token_budget, s->tokens_used, s->budget_exhausted ? "true" : "false",
                     s->token_id, eq, eres ? eres : "",
                     erole, erole, s->status, s->depth, s->tokens_used, s->token_budget,
                     s->budget_exhausted ? "true" : "false", eres ? eres : "");
            free(eres);
            found = 1;
            break;
        }
    }
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
    if (!found) {
        snprintf(out, cap, "{\"ok\":false,\"error\":\"subagent_not_found\"}");
        return -1;
    }
    return 0;
}

static int subagent_wait_internal(LilaDaemon *d, const char *target, int timeout_ms,
                                 const volatile int *cancel_flag, char *out, size_t cap) {
    if (!d || !d->subagents || !out || cap < 64) return -1;
    if (timeout_ms <= 0) timeout_ms = 30000;
    if (timeout_ms > 60000) timeout_ms = 60000;
    int wait_all = (!target || !target[0] || strcmp(target, "all") == 0);
    uint64_t deadline = lila_hal_now_ms() + (uint64_t)timeout_ms;
    while (!d->stop_flag && (!cancel_flag || !*cancel_flag)) {
        int any_running = 0, found = 0;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        for (int i = 0; i < d->subagents_cap; ++i) {
            const LilaSubagentSlot *s = d->subagents[i];
            if (!s || !s->active) continue;
            if (wait_all || strcmp(s->id, target) == 0) {
                found = 1;
                if (strcmp(s->status, "running") == 0 || strcmp(s->status, "verifying") == 0) {
                    any_running = 1;
                }
            }
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (!found) {
            snprintf(out, cap, "{\"ok\":false,\"error\":\"subagent_not_found\"}");
            return -1;
        }
        if (!any_running || lila_hal_now_ms() >= deadline) break;
#ifndef _WIN32
        struct timespec ts = { 0, 120000000L };
        nanosleep(&ts, NULL);
#endif
    }
    if (!wait_all) return subagent_status_json(d, target, out, cap);
    subagent_list_json(d, out, cap);
    return 0;
}

/* Live Chat Capability Skill Controller: activates matching capabilities & injects verified
 * real hardware/hub/harness telemetry into Lila's prompt context for this turn, then reclaims. */
static int ci_has_kw(const char *text, const char *kw) {
    if (!text || !kw) return 0;
    size_t kl = strlen(kw);
    for (const char *p = text; *p; ++p) {
        size_t i = 0;
        while (i < kl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)kw[i])) i++;
        if (i == kl) return 1;
    }
    return 0;
}

static void prepare_chat_capability_context(LilaDaemon *d, const char *user_text, char *out_ctx, size_t out_cap) {
    out_ctx[0] = '\0';
    if (!d || !user_text || out_cap < 256) return;

    int want_hw = ci_has_kw(user_text, "cpu") || ci_has_kw(user_text, "ram") ||
                  ci_has_kw(user_text, "memory") || ci_has_kw(user_text, "disk") ||
                  ci_has_kw(user_text, "hardware") || ci_has_kw(user_text, "system info") ||
                  ci_has_kw(user_text, "performance") || ci_has_kw(user_text, "specs") ||
                  ci_has_kw(user_text, "uptime") || ci_has_kw(user_text, "status") ||
                  ci_has_kw(user_text, "fan") || ci_has_kw(user_text, "temp") ||
                  ci_has_kw(user_text, "thermal") || ci_has_kw(user_text, "battery") ||
                  ci_has_kw(user_text, "component") || ci_has_kw(user_text, "gpu");
    int want_hub = ci_has_kw(user_text, "hub") || ci_has_kw(user_text, "module") ||
                   ci_has_kw(user_text, "system") || ci_has_kw(user_text, "capabilit") ||
                   ci_has_kw(user_text, "harness") || ci_has_kw(user_text, "sensa") ||
                   ci_has_kw(user_text, "sandbox") || ci_has_kw(user_text, "approval") ||
                   ci_has_kw(user_text, "skill");

    int want_devices = ci_has_kw(user_text, "device") || ci_has_kw(user_text, "phone") ||
                       ci_has_kw(user_text, "esp32") || ci_has_kw(user_text, "mcu") ||
                       ci_has_kw(user_text, "smart") || ci_has_kw(user_text, "relay");

    if (!want_hw && !want_hub && !want_devices) return;
    size_t o = (size_t)snprintf(out_ctx, out_cap,
        "Live verified C11 system telemetry (use these exact facts when answering):\n");

    if (want_hw) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)lila_cap_activate(&d->caps, "system.hardware", "chat", lila_hal_now_ms());
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        LilaSentinelSnapshot snap;
        lila_sentinel_collect("/", &snap);
        uint64_t used_mb = (snap.mem_total_mb > snap.mem_avail_mb) ? (snap.mem_total_mb - snap.mem_avail_mb) : 0;
        LilaInferInfo iinfo;
        lila_infer_get_info(d->infer, &iinfo);
        o += (size_t)snprintf(out_ctx + o, out_cap - o,
            "- Hardware: CPU=%s (%u cores, %u MHz, %.1f%% load, 1m=%.2f), Arch=%s, OS=%s, GPU=%s\n"
            "- Sensors & Components: Thermals=%s | Fans=%s | Battery=%s | Components=%s\n"
            "- Memory/Disk: RAM=%llu/%llu MB used (%llu MB free), Disk=%.1f/%.1f GB free, Daemon RSS=%llu MB, Health=%s\n"
            "- Inference Engine: provider=%s, model=%s, last_decode=%.2f tok/s, last_prefill=%.1f ms\n",
            snap.cpu_model, snap.cpu_cores, snap.cpu_mhz, snap.cpu_usage_pct, snap.load_1m,
            snap.arch, snap.kernel, snap.gpu_hint,
            snap.thermals, snap.fans, snap.battery, snap.components,
            (unsigned long long)used_mb, (unsigned long long)snap.mem_total_mb,
            (unsigned long long)snap.mem_avail_mb,
            (double)snap.disk_free_mb / 1024.0, (double)snap.disk_total_mb / 1024.0,
            (unsigned long long)snap.daemon_rss_mb, snap.highest_tier,
            iinfo.provider, iinfo.model_name[0] ? iinfo.model_name : "none",
            d->last_tok_per_sec, d->last_prefill_ms);
    }

    if (want_hub && o + 256 < out_cap) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)lila_cap_activate(&d->caps, "hub.systems", "chat", lila_hal_now_ms());
        o += (size_t)snprintf(out_ctx + o, out_cap - o, "- Connected Hub Systems (%d): ", d->hub.module_count);
        for (int i = 0; i < d->hub.module_count && o + 40 < out_cap; ++i) {
            o += (size_t)snprintf(out_ctx + o, out_cap - o, "%s%s", (i > 0) ? ", " : "", d->hub.modules[i].module_id);
        }
        o += (size_t)snprintf(out_ctx + o, out_cap - o,
            "\n- Sensa C11 kernels: %d/8 loaded | Sandbox: %s | Capabilities: %d registered (audit=%s)\n",
            d->sensa.kernels_verified, d->sandbox_iso.recommended_backend,
            d->caps.item_count, lila_cap_verify_audit_chain(&d->caps) ? "intact" : "check");
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
    }
    if (want_devices && o + 256 < out_cap) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)lila_cap_activate(&d->caps, "hub.devices", "chat", lila_hal_now_ms());
        o += (size_t)snprintf(out_ctx + o, out_cap - o, "- Coordinated Devices (%d): ", d->hub.edge_count);
        for (int i = 0; i < d->hub.edge_count && o + 80 < out_cap; ++i) {
            const LilaEdgeNode *e = &d->hub.edges[i];
            if (!e->active) continue;
            o += (size_t)snprintf(out_ctx + o, out_cap - o, "%s[%s %s route=%s]",
                                  (i > 0) ? ", " : "", e->node_id, e->device_type, e->active_route);
        }
        o += (size_t)snprintf(out_ctx + o, out_cap - o, "\n");
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
    }
}

static void reclaim_chat_capabilities(LilaDaemon *d) {
    if (!d) return;
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    (void)lila_cap_deactivate(&d->caps, "system.hardware", "chat");
    (void)lila_cap_deactivate(&d->caps, "hub.systems", "chat");
    (void)lila_cap_deactivate(&d->caps, "hub.devices", "chat");
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
}

static int conn_write(ConnIo *io, const void *buf, int len);

static void wait_for_host_ack(LilaDaemon *d, uint64_t seq, int timeout_ms,
                              int *out_ok, char *out_ev, size_t ev_cap) {
    if (out_ok) *out_ok = 0;
    if (out_ev && ev_cap > 0) snprintf(out_ev, ev_cap, "timeout_no_host_ack");
    if (!d || seq == 0) return;
    int waited = 0;
    while (waited < timeout_ms && !d->cancel_flag && !d->stop_flag) {
        int acked = 0, ok = 0;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        acked = lila_tasks_get_ack(&d->tasks, seq, &ok, out_ev, ev_cap);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (acked) {
            if (out_ok) *out_ok = ok;
            return;
        }
#ifndef _WIN32
        struct timespec ts_ack = { 0, 50000000L };
        nanosleep(&ts_ack, NULL);
#endif
        waited += 50;
    }
}

static void daemon_record_frame_locked(LilaDaemon *d, const char *b64_jpeg, uint64_t now_ms,
                                       int width, int height, int dpi,
                                       uint64_t ext_dhash64, const char *fg_window) {
    if (!d || !b64_jpeg || !b64_jpeg[0]) return;
    size_t blen = strlen(b64_jpeg);
    uint64_t h = ext_dhash64;
    if (h == 0) {
        h = 14695981039346656037ULL ^ (uint64_t)blen;
        for (size_t i = 0; i < blen; i += 256) {
            h ^= (uint64_t)(unsigned char)b64_jpeg[i];
            h *= 1099511628211ULL;
        }
    }
    int changed = 1;
    if (d->frame_ring_count > 0) {
        int prev_idx = (d->frame_ring_head + 7) % 8;
        if (d->frame_ring[prev_idx].b64_hash == h && d->frame_ring[prev_idx].b64_len == blen) {
            changed = 0;
        }
    }
    uint64_t fseq = ++d->next_frame_seq;
    if (fseq == 0) fseq = ++d->next_frame_seq;
    int slot = d->frame_ring_head;
    d->frame_ring[slot].seq = fseq;
    d->frame_ring[slot].ts_ms = now_ms;
    d->frame_ring[slot].b64_hash = h;
    d->frame_ring[slot].b64_len = blen;
    d->frame_ring[slot].changed = changed;
    d->frame_ring_head = (slot + 1) % 8;
    if (d->frame_ring_count < 8) d->frame_ring_count++;
    if (changed || d->last_frame_change_ms == 0) {
        d->last_frame_change_ms = now_ms;
    }
    LilaUiFrame uf;
    memset(&uf, 0, sizeof(uf));
    snprintf(uf.device_id, sizeof(uf.device_id), "local");
    snprintf(uf.handle, sizeof(uf.handle), "screen_frame_%llu", (unsigned long long)fseq);
    uf.ts_ms = now_ms;
    uf.dhash64 = h;
    uf.width = width;
    uf.height = height;
    uf.dpi = dpi;
    if (fg_window && fg_window[0]) snprintf(uf.fg_window, sizeof(uf.fg_window), "%s", fg_window);
    rt_sha256(b64_jpeg, blen, uf.sha256);
    (void)lila_ui_frame_publish(&d->uiframe, &uf, now_ms);
}

static void daemon_update_latest_frame_meta_locked(LilaDaemon *d, int width, int height, int dpi,
                                                   uint64_t ext_dhash64, const char *fg_window) {
    if (!d || d->uiframe.count <= 0) return;
    int idx = (d->uiframe.head - 1 + LILA_UI_FRAME_MAX) % LILA_UI_FRAME_MAX;
    LilaUiFrame *cur = &d->uiframe.frames[idx];
    if (width > 0) cur->width = width;
    if (height > 0) cur->height = height;
    if (dpi > 0) cur->dpi = dpi;
    if (ext_dhash64 != 0) {
        cur->dhash64 = ext_dhash64;
        if (d->uiframe.count > 1) {
            int pidx = (idx - 1 + LILA_UI_FRAME_MAX) % LILA_UI_FRAME_MAX;
            int hd = lila_ui_hamming64(d->uiframe.frames[pidx].dhash64, ext_dhash64);
            cur->changed_pct = (uint32_t)((hd * 100 + 32) / 64);
        }
    }
    if (fg_window && fg_window[0]) snprintf(cur->fg_window, sizeof(cur->fg_window), "%s", fg_window);
}

static int cua_icontains(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0;
    size_t nl = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nl) return 1;
    }
    return 0;
}

static int cua_is_unsafe_to_repeat(const char *action, const char *target, const char *content) {
    (void)action;
    static const char *const kw[] = {
        "pay", "purchase", "checkout", "transfer", "delete",
        "send_mail", "submit_order", "confirm_payment", NULL
    };
    for (int i = 0; kw[i]; ++i) {
        if ((target && cua_icontains(target, kw[i])) || (content && cua_icontains(content, kw[i]))) return 1;
    }
    return 0;
}

static void daemon_record_cua_trace_locked(LilaDaemon *d, const char *state, const char *action,
                                           const char *target, int unsafe_rep,
                                           const LilaUiFrame *before, const LilaUiFrame *after,
                                           const char *evidence) {
    if (!d) return;
    int slot = d->cua_trace_head;
    memset(&d->cua_trace[slot], 0, sizeof(d->cua_trace[slot]));
    d->cua_trace[slot].seq = ++d->next_cua_seq;
    d->cua_trace[slot].ts_ms = lila_hal_now_ms();
    snprintf(d->cua_trace[slot].state, sizeof(d->cua_trace[slot].state), "%s", state ? state : "UNKNOWN");
    snprintf(d->cua_trace[slot].action, sizeof(d->cua_trace[slot].action), "%s", action ? action : "");
    snprintf(d->cua_trace[slot].target, sizeof(d->cua_trace[slot].target), "%s", target ? target : "");
    d->cua_trace[slot].unsafe_to_repeat = unsafe_rep ? 1 : 0;
    d->cua_trace[slot].pre_frame_seq = before ? before->seq : 0;
    d->cua_trace[slot].post_frame_seq = after ? after->seq : 0;
    d->cua_trace[slot].width = after && after->width > 0 ? after->width : (before ? before->width : 0);
    d->cua_trace[slot].height = after && after->height > 0 ? after->height : (before ? before->height : 0);
    d->cua_trace[slot].dpi = after && after->dpi > 0 ? after->dpi : (before ? before->dpi : 0);
    d->cua_trace[slot].dhash_hamming = (before && after && after->seq > before->seq)
                                           ? lila_ui_hamming64(before->dhash64, after->dhash64) : 0;
    if (before && before->fg_window[0]) snprintf(d->cua_trace[slot].pre_fg, sizeof(d->cua_trace[slot].pre_fg), "%.95s", before->fg_window);
    if (after && after->fg_window[0]) snprintf(d->cua_trace[slot].post_fg, sizeof(d->cua_trace[slot].post_fg), "%.95s", after->fg_window);
    if (evidence && evidence[0]) snprintf(d->cua_trace[slot].evidence, sizeof(d->cua_trace[slot].evidence), "%.191s", evidence);
    d->cua_trace_head = (slot + 1) % 32;
    if (d->cua_trace_count < 32) d->cua_trace_count++;
}

static void daemon_get_perception_stream_locked(
    const LilaDaemon *d, uint64_t now_ms,
    uint64_t *out_seq, uint64_t *out_stable_ms, int *out_animating
) {
    if (out_seq) *out_seq = d ? d->next_frame_seq : 0;
    if (out_stable_ms) {
        *out_stable_ms = (d && d->last_frame_change_ms > 0 && now_ms >= d->last_frame_change_ms)
            ? (now_ms - d->last_frame_change_ms) : 0;
    }
    int recent_changes = 0;
    if (d) {
        for (int i = 0; i < d->frame_ring_count; ++i) {
            if (d->frame_ring[i].changed && d->frame_ring[i].ts_ms > 0 &&
                now_ms >= d->frame_ring[i].ts_ms && (now_ms - d->frame_ring[i].ts_ms) <= 2500u) {
                recent_changes++;
            }
        }
    }
    if (out_animating) *out_animating = (recent_changes >= 2) ? 1 : 0;
}

static void on_duplex_frame(const char *b64_jpeg, const char *evidence, void *ctx) {
    LilaDaemon *d = (LilaDaemon *)ctx;
    (void)evidence;
    if (!d || !b64_jpeg || !b64_jpeg[0]) return;
    LilaLiveSession *live = NULL;
    uint64_t now_f = lila_hal_now_ms();
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    if (d->latest_screen_b64) {
        snprintf(d->latest_screen_b64, 1048576, "%s", b64_jpeg);
    }
    d->latest_screen_ms = now_f;
    daemon_record_frame_locked(d, b64_jpeg, now_f, 0, 0, 0, 0, NULL);
    live = d->live;
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
    if (live && lila_live_is_connected(live)) {
        (void)lila_live_send_frame(live, b64_jpeg);
    }
}

static void on_live_text(const char *text, int is_thought, void *ctx) {
    LilaDaemon *d = (LilaDaemon *)ctx;
    if (!d || !text || !text[0]) return;
    if (is_thought) return;
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    snprintf(d->live_last_text, sizeof(d->live_last_text), "%s", text);
    (void)emit_event_and_wake(d, "live_text", "gemini_live", text);
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
}

static uint64_t daemon_host_rpc(LilaDaemon *d, const char *kind, const char *tool,
                                const char *payload, int timeout_ms,
                                int *out_ok, char *out_ev, size_t ev_cap) {
    if (out_ok) *out_ok = 0;
    if (out_ev && ev_cap > 0) out_ev[0] = '\0';
    if (!d) return 0;
    if (d->duplex && lila_duplex_is_connected(d->duplex)) {
        uint64_t seq = 0;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        seq = ++d->next_duplex_seq;
        if (seq == 0) seq = ++d->next_duplex_seq;
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (lila_duplex_rpc(d->duplex, seq, kind, tool,
                            payload ? payload : "", timeout_ms,
                            out_ok, out_ev, ev_cap) == 0) {
            return seq;
        }
    }
    uint64_t seq = 0;
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    seq = emit_event_and_wake(d, kind, tool, payload ? payload : "");
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
    wait_for_host_ack(d, seq, timeout_ms, out_ok, out_ev, ev_cap);
    return seq;
}

static uint64_t fnv1a_action_id(int ti, const char *tool, const char *target, const char *content) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)(ti + 1);
    const char *parts[3] = { tool ? tool : "", target ? target : "", content ? content : "" };
    for (int p = 0; p < 3; ++p) {
        for (const unsigned char *s = (const unsigned char *)parts[p]; *s; ++s) {
            h ^= (uint64_t)(*s);
            h *= 1099511628211ULL;
        }
        h ^= 0xffULL;
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

/* Provider call IDs are stable across a replay of the same tool-call envelope.
   Use them for dispatch deduplication without suppressing a later, intentional
   repeat that has a new call ID. */
static uint64_t fnv1a_call_id(const char *call_id) {
    uint64_t h = 14695981039346656037ULL;
    const unsigned char *s = (const unsigned char *)(call_id ? call_id : "");
    for (; *s; ++s) {
        h ^= (uint64_t)(*s);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static int starts_with_ci(const char *s, const char *prefix) {
    if (!s || !prefix) return 0;
    while (*prefix) {
        if (!*s || tolower((unsigned char)*s) != tolower((unsigned char)*prefix)) return 0;
        ++s;
        ++prefix;
    }
    return 1;
}

typedef struct ConnIo ConnIo;

/* ------------------------------------------------------------------ */
/* Dynamic skill tools: saved skills registered in the tool catalog    */
/* ------------------------------------------------------------------ */

/* Register one dynamic tool in the daemon registry (idempotent). */
static int daemon_register_dynamic_tool(LilaDaemon *d, const char *tool_name,
                                        const char *description) {
    if (!d || !tool_name || !tool_name[0]) return -1;
    if (lila_registry_find(&d->registry, tool_name) != NULL) return 0;
    if (d->dyn_tool_count >= 16 || d->registry.count >= LILA_REG_MAX_TOOLS) return -2;
    int idx = d->dyn_tool_count;
    LilaToolSpec *sp = &d->dyn_tools[idx];
    memset(sp, 0, sizeof(*sp));
    snprintf(d->dyn_tool_names[idx], sizeof(d->dyn_tool_names[idx]), "%s", tool_name);
    char *desc = d->dyn_tool_schemas[idx];
    size_t doff = 0;
    desc[doff++] = '{';
    doff += (size_t)snprintf(desc + doff, 512 - doff,
        "\"type\":\"object\",\"description\":\"Run saved sandbox-verified skill tool: ");
    for (const char *p = description ? description : ""; *p && doff + 8 < 512 - 200; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') { desc[doff++] = '\\'; desc[doff++] = (char)c; }
        else if (c == '\n' || c == '\r' || c == '\t') desc[doff++] = ' ';
        else if (c >= 0x20) desc[doff++] = (char)c;
    }
    snprintf(desc + doff, 512 - doff,
        "\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}}}");
    sp->id = d->dyn_tool_names[idx];
    sp->version = 1u;
    sp->schema_json = desc;
    sp->tool_group = "dynamic";
    sp->effects = LILA_EFFECT_EXEC;
    sp->risk = LILA_RISK_MODERATE;
    sp->default_mode = LILA_POLICY_APPROVAL;
    sp->isolation = LILA_ISOLATION_SANDBOX_REQUIRED;
    sp->idempotency = LILA_IDEM_ONCE;
    sp->timeout_ms = 15000u;
    sp->max_output_bytes = 8192u;
    sp->handler = NULL;
    sp->verify = NULL;
    if (lila_registry_register(&d->registry, sp) != 0) return -1;
    d->dyn_tool_count++;
    return 0;
}

static void daemon_unregister_dynamic_tool(LilaDaemon *d, const char *tool_name) {
    if (!d || !tool_name) return;
    for (int i = 0; i < d->registry.count; ++i) {
        if (d->registry.tools[i] && strcmp(d->registry.tools[i]->id, tool_name) == 0) {
            for (int j = i; j + 1 < d->registry.count; ++j) d->registry.tools[j] = d->registry.tools[j + 1];
            d->registry.count--;
            break;
        }
    }
}

/* Load persisted dynamic tools from ~/.local/share/lila/dynamic_tools.tsv. */
static int daemon_load_dynamic_tools(LilaDaemon *d) {
    if (!d || !d->skills.tsv_path[0]) return 0;
    char path[560];
    snprintf(path, sizeof(path), "%s", d->skills.tsv_path);
    char *slash = strrchr(path, '/');
    if (slash) snprintf(slash + 1, sizeof(path) - (size_t)(slash + 1 - path), "dynamic_tools.tsv");
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    int n = 0;
    char line[1024];
    while (fgets(line, sizeof(line), f)) {
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (!l) continue;
        char *t1 = strchr(line, '\t');
        if (!t1) continue;
        *t1 = '\0';
        char *t2 = strchr(t1 + 1, '\t');
        if (t2) *t2 = '\0';
        char *t3 = t2 ? strchr(t2 + 1, '\t') : NULL;
        const char *desc = t3 ? t3 + 1 : "";
        if (daemon_register_dynamic_tool(d, line, desc) == 0) n++;
    }
    fclose(f);
    return n;
}

static void sync_agent_task_and_emit(LilaDaemon *d, const LilaAgentTask *t, int parallel_worker, ConnIo *sse_io) {
    if (!d || !t) return;
    if (!parallel_worker) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        d->active_task = *t;
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
    }
    if (sse_io) {
        char eph[256];
        json_escape(t->phase_label, eph, sizeof(eph));
        char frm[512];
        int fl = snprintf(frm, sizeof(frm),
                          "data: {\"type\":\"agent_phase\",\"state\":\"%s\",\"phase\":\"%s\",\"round\":%u,\"recoveries\":%u}\n\n",
                          lila_agent_state_name(t->state), eph, t->round + 1u, t->recovery_attempts);
        if (fl > 0) (void)conn_write(sse_io, frm, fl);
    }
}

typedef struct {
    ConnIo *sse_io;
    char   *buf;
    size_t  cap;
    LilaDaemon *d;
} ThoughtAccCtx;

static void append_and_emit_thought(ThoughtAccCtx *tc, const char *piece, size_t len) {
    if (!tc || !piece || !piece[0]) return;
    if (len == 0) len = strlen(piece);
    if (tc->buf && tc->cap > 1) {
        size_t cur = strlen(tc->buf);
        if (cur + 1 < tc->cap) {
            size_t avail = tc->cap - 1 - cur;
            size_t cp = len < avail ? len : avail;
            memcpy(tc->buf + cur, piece, cp);
            tc->buf[cur + cp] = '\0';
        }
    }
    if (tc->d) {
#ifndef _WIN32
        pthread_mutex_lock(&tc->d->state_mu);
#endif
        size_t cur = strlen(tc->d->live_thought);
        if (cur + 1 < sizeof(tc->d->live_thought)) {
            size_t avail = sizeof(tc->d->live_thought) - 1 - cur;
            size_t cp = len < avail ? len : avail;
            memcpy(tc->d->live_thought + cur, piece, cp);
            tc->d->live_thought[cur + cp] = '\0';
        }
#ifndef _WIN32
        pthread_mutex_unlock(&tc->d->state_mu);
#endif
    }
    if (tc->sse_io) {
        char esc[1024], frame[1280];
        json_escape(piece, esc, sizeof(esc));
        int flen = snprintf(frame, sizeof(frame), "data: {\"type\":\"thought\",\"delta\":\"%s\"}\n\n", esc);
        if (flen > 0) (void)conn_write(tc->sse_io, frame, flen);
    }
}

static void on_thought_stream_cb(const char *piece, size_t len, void *ctx) {
    append_and_emit_thought((ThoughtAccCtx *)ctx, piece, len);
}

/* Consume a queued mid-flight user steering message, if any. */
static int daemon_take_steer(LilaDaemon *d, char *out, size_t cap) {
    if (!d || !out || cap == 0) return 0;
    out[0] = '\0';
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    if (d->steer_buf[0]) {
        snprintf(out, cap, "%s", d->steer_buf);
        d->steer_buf[0] = '\0';
    }
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
    return out[0] ? 1 : 0;
}

static void daemon_live_append(LilaDaemon *d, const char *piece, size_t len) {
    if (!d || !piece || !piece[0]) return;
    if (len == 0) len = strlen(piece);
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    size_t cur = strlen(d->live_thought);
    if (cur + 1 < sizeof(d->live_thought)) {
        size_t avail = sizeof(d->live_thought) - 1 - cur;
        size_t cp = len < avail ? len : avail;
        memcpy(d->live_thought + cur, piece, cp);
        d->live_thought[cur + cp] = '\0';
    }
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
}

typedef struct {
    LilaDaemon        *d;
    LilaAsiTokenCallback cb;
    void              *cb_ctx;
    int                record;
} LiveTokenWrap;

static void live_token_cb(const char *piece, size_t len, void *ctx) {
    LiveTokenWrap *w = (LiveTokenWrap *)ctx;
    if (!w) return;
    if (w->record) {
        daemon_live_append(w->d, piece, len ? len : strlen(piece));
    }
    if (w->cb) w->cb(piece, len, w->cb_ctx);
}


static const char *daemon_mcp_resolve_url(const char *target, char *out, size_t cap) {
    out[0] = '\0';
    if (!target || !target[0]) return NULL;
    if (strncmp(target, "http://", 7) == 0) { snprintf(out, cap, "%s", target); return out; }
    const char *home = getenv("HOME");
    if (!home) return NULL;
    char path[512];
    snprintf(path, sizeof(path), "%.420s/.local/share/lila/mcp_servers.tsv", home);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char line[512];
    const char *found = NULL;
    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = '\0';
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        if (strcmp(line, target) == 0) {
            snprintf(out, cap, "%s", tab + 1);
            found = out;
            break;
        }
    }
    fclose(f);
    return found;
}

static int daemon_mcp_client_tool(LilaDaemon *d, const char *tool, const char *target,
                                  const char *content, char *out, size_t cap) {
    (void)d;
    if (!out || cap < 128) return -1;
    char url[320];
    if (!daemon_mcp_resolve_url(target, url, sizeof(url))) {
        snprintf(out, cap, "{\"ok\":false,\"error\":\"mcp_server_not_found\",\"target\":\"%.120s\"}",
                 target ? target : "");
        return -1;
    }
    char *resp = (char *)malloc(65536);
    if (!resp) return -1;
    int rc;
    if (strcmp(tool, "mcp_list_tools") == 0) {
        rc = lila_mcp_client_list_tools(url, resp, 65536);
    } else {
        char mtool[96] = {0};
        if (!content || !json_get_string(content, "tool", mtool, sizeof(mtool)) || !mtool[0]) {
            free(resp);
            snprintf(out, cap, "{\"ok\":false,\"error\":\"missing_mcp_tool_in_content\"}");
            return -1;
        }
        char args[8192] = "{}";
        const char *ap = strstr(content, "\"arguments\"");
        if (ap) {
            ap = strchr(ap + 11, ':');
            if (ap) {
                ap++;
                while (*ap == ' ' || *ap == '\t') ap++;
                if (*ap == '{') {
                    int depth = 0, in_str = 0;
                    const char *q = ap;
                    const char *start = ap;
                    while (*q) {
                        char c = *q;
                        if (in_str) {
                            if (c == '\\' && q[1]) { q += 2; continue; }
                            if (c == '"') in_str = 0;
                        } else {
                            if (c == '"') in_str = 1;
                            else if (c == '{') depth++;
                            else if (c == '}') { depth--; if (depth == 0) { q++; break; } }
                        }
                        q++;
                    }
                    size_t al = (size_t)(q - start);
                    if (al >= sizeof(args)) al = sizeof(args) - 1;
                    memcpy(args, start, al);
                    args[al] = '\0';
                }
            }
        }
        rc = lila_mcp_client_call_tool(url, mtool, args, resp, 65536);
    }
    if (rc != 0) {
        free(resp);
        snprintf(out, cap, "{\"ok\":false,\"error\":\"mcp_request_failed\",\"rc\":%d}", rc);
        return -1;
    }
    snprintf(out, cap, "%s", resp[0] ? resp : "{\"ok\":false,\"error\":\"empty_mcp_response\"}");
    free(resp);
    return 0;
}

/* Ember Diaries memory tools: harness-owned .ember operational memory. */
static const char *ember_cat_from_legacy(const char *s) {
    if (!s) return "episodic";
    if (!strcmp(s, "procedural") || !strcmp(s, "procedure")) return "procedural";
    if (!strcmp(s, "environment")) return "environment";
    if (!strcmp(s, "policies") || !strcmp(s, "policy") || !strcmp(s, "preference") ||
        !strcmp(s, "constraint")) return "policies";
    if (!strcmp(s, "failures") || !strcmp(s, "failure")) return "failures";
    if (!strcmp(s, "tasks") || !strcmp(s, "task")) return "tasks";
    if (!strcmp(s, "episodic") || !strcmp(s, "episode") || !strcmp(s, "fact")) return "episodic";
    return NULL;
}

static const char *ember_verify_from_legacy(const char *s) {
    if (!s || !s[0]) return "observed";
    if (!strcmp(s, "verified")) return "verified";
    if (!strcmp(s, "observed")) return "observed";
    if (!strcmp(s, "user_confirmed")) return "user_confirmed";
    if (!strcmp(s, "inferred") || !strcmp(s, "rumor") || !strcmp(s, "unverified")) return "unverified";
    if (!strcmp(s, "contradicted")) return "contradicted";
    if (!strcmp(s, "stale")) return "stale";
    return "observed";
}

static int daemon_ember_hits_json(const EmberHit *hits, int n, char *out, size_t cap) {
    size_t o = (size_t)snprintf(out, cap, "{\"ok\":true,\"source\":\"ember_diaries\",\"hits\":[");
    for (int i = 0; i < n; ++i) {
        char eid[160], ecat[64], ekind[96], ever[96], etags[520], esnip[1400];
        json_escape(hits[i].id, eid, sizeof(eid));
        json_escape(hits[i].category, ecat, sizeof(ecat));
        json_escape(hits[i].memory_kind, ekind, sizeof(ekind));
        json_escape(hits[i].verify, ever, sizeof(ever));
        json_escape(hits[i].tags, etags, sizeof(etags));
        json_escape(hits[i].snippet, esnip, sizeof(esnip));
        int m = snprintf(out + o, cap - o,
            "%s{\"id\":\"%s\",\"category\":\"%s\",\"type\":\"%s\",\"memory_kind\":\"%s\","
            "\"epistemic\":\"%s\",\"verify\":\"%s\",\"confidence\":%.3f,\"score\":%.4f,"
            "\"tags\":\"%s\",\"snippet\":\"%s\"}",
            i ? "," : "", eid, ecat, ecat, ekind, ever, ever,
            (double)hits[i].confidence, (double)hits[i].score, etags, esnip);
        if (m <= 0 || o + (size_t)m + 16 >= cap) break;
        o += (size_t)m;
    }
    if (o + 3 < cap) { memcpy(out + o, "]}", 2); o += 2; out[o] = '\0'; }
    return (int)o;
}

static int daemon_memory_tool(LilaDaemon *d, const char *tool, const char *target,
                              const char *content, char *out, size_t cap) {
    if (!d || !out || cap < 32 || !tool) return -1;
    if (!d->ember) {
        snprintf(out, cap, "{\"ok\":false,\"error\":\"ember_unavailable\"}");
        return -1;
    }
    if (strcmp(tool, "memory_recall") == 0) {
        const char *query = (target && target[0]) ? target : content;
        if (!query || !query[0]) {
            snprintf(out, cap, "{\"ok\":false,\"error\":\"missing_query\"}");
            return -1;
        }
        EmberQuery q;
        memset(&q, 0, sizeof(q));
        q.query = query;
        q.limit = 8;
        q.max_tokens = 600;
        q.now_ms = 0;
        if (content && content[0] && content[0] != '{') {
            const char *cat = ember_cat_from_legacy(content);
            if (cat && strcmp(cat, "episodic") != 0) q.category = (int)lila_ember_category_from_name(cat);
            else if (!strcmp(content, "episodic")) q.category = EMBER_CAT_EPISODIC;
        }
        EmberHit hits[EMBER_MAX_HITS];
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int n = lila_ember_recall(d->ember, &q, hits, EMBER_MAX_HITS);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (n < 0) n = 0;
        daemon_ember_hits_json(hits, n, out, cap);
        return 0;
    }
    if (strcmp(tool, "memory_remember") == 0) {
        EmberInput in;
        memset(&in, 0, sizeof(in));
        char body[EMBER_BODY_CAP] = {0};
        char id[EMBER_ID_CAP] = "", room[EMBER_ROOM_CAP] = "", tags[EMBER_TAGS_CAP] = "";
        char cat[24] = "episodic", verify[EMBER_VERIFY_CAP] = "observed";
        char source_type[EMBER_SOURCE_CAP] = "model_generated", source[EMBER_SOURCE_CAP] = "";
        char ns[EMBER_NS_CAP] = "default", reason[256];
        float conf = -1.0f;
        reason[0] = '\0';
        if (content && content[0] == '{') {
            if (!json_get_string(content, "body", body, sizeof(body)) || !body[0]) {
                snprintf(out, cap, "{\"ok\":false,\"error\":\"missing_body\"}");
                return -1;
            }
            char t[24] = "", v[24] = "", st[24] = "";
            if (json_get_string(content, "type", t, sizeof(t)) && t[0]) snprintf(cat, sizeof(cat), "%s", t);
            if (json_get_string(content, "category", t, sizeof(t)) && t[0]) snprintf(cat, sizeof(cat), "%s", t);
            if (json_get_string(content, "verify", v, sizeof(v)) && v[0]) snprintf(verify, sizeof(verify), "%s", v);
            if (json_get_string(content, "epistemic", v, sizeof(v)) && v[0]) snprintf(verify, sizeof(verify), "%s", v);
            if (json_get_string(content, "source_type", st, sizeof(st)) && st[0]) snprintf(source_type, sizeof(source_type), "%s", st);
            if (json_get_string(content, "source", source, sizeof(source)) && source[0]) {
                if (strstr(source, "user")) snprintf(source_type, sizeof(source_type), "user_provided");
                else if (strstr(source, "tool")) snprintf(source_type, sizeof(source_type), "tool_result");
                else if (strstr(source, "verifier") || strstr(source, "harness")) snprintf(source_type, sizeof(source_type), "harness_derived");
            }
            (void)json_get_string(content, "id", id, sizeof(id));
            (void)json_get_string(content, "room", room, sizeof(room));
            (void)json_get_string(content, "tags", tags, sizeof(tags));
            (void)json_get_string(content, "scope", ns, sizeof(ns));
            (void)json_get_string(content, "namespace", ns, sizeof(ns));
            (void)json_get_string(content, "creation_reason", reason, sizeof(reason));
            char cb[32] = {0};
            if (json_get_string(content, "confidence", cb, sizeof(cb)) && cb[0]) conf = (float)atof(cb);
        } else {
            if (!content || !content[0]) {
                snprintf(out, cap, "{\"ok\":false,\"error\":\"missing_body\"}");
                return -1;
            }
            snprintf(body, sizeof(body), "%.8000s", content);
            if (target && target[0]) {
                const char *b1 = strchr(target, '|');
                if (b1) {
                    size_t tl = (size_t)(b1 - target);
                    if (tl >= sizeof(cat)) tl = sizeof(cat) - 1;
                    memcpy(cat, target, tl); cat[tl] = '\0';
                    const char *rest = b1 + 1;
                    const char *b2 = strchr(rest, '|');
                    if (b2) {
                        size_t sl = (size_t)(b2 - rest);
                        if (sl >= sizeof(ns)) sl = sizeof(ns) - 1;
                        memcpy(ns, rest, sl); ns[sl] = '\0';
                        snprintf(tags, sizeof(tags), "%.200s", b2 + 1);
                    } else {
                        snprintf(ns, sizeof(ns), "%.60s", rest);
                    }
                } else {
                    snprintf(id, sizeof(id), "%.60s", target);
                }
            }
        }
        const char *cname = ember_cat_from_legacy(cat);
        if (!cname) cname = "episodic";
        if (strcmp(verify, "verified") == 0 && strcmp(source_type, "model_generated") == 0) {
            snprintf(verify, sizeof(verify), "observed");
        }
        in.id = id[0] ? id : NULL;
        in.namespace = ns;
        in.category = lila_ember_category_from_name(cname);
        in.room = room[0] ? room : NULL;
        in.tags = tags;
        in.body = body;
        in.confidence = conf;
        in.verify = ember_verify_from_legacy(verify);
        in.source_type = source_type;
        in.creation_reason = reason[0] ? reason : NULL;
        char out_id[EMBER_ID_CAP] = {0}, merr[96] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_ember_write(d->ember, &in, out_id, sizeof(out_id), merr, sizeof(merr));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            snprintf(out, cap, "{\"ok\":false,\"error\":\"%.80s\"}", merr[0] ? merr : "remember_failed");
            return -1;
        }
        snprintf(out, cap, "{\"ok\":true,\"id\":\"%s\",\"stored\":true,\"source\":\"ember_diaries\"}", out_id);
        return 0;
    }
    if (strcmp(tool, "memory_update") == 0) {
        if (!target || !target[0]) {
            snprintf(out, cap, "{\"ok\":false,\"error\":\"missing_id\"}");
            return -1;
        }
        EmberPatch p;
        memset(&p, 0, sizeof(p));
        char body[EMBER_BODY_CAP] = {0}, verify[EMBER_VERIFY_CAP] = "", tags[EMBER_TAGS_CAP] = "";
        float conf = -1.0f;
        if (content && content[0] == '{') {
            char b[EMBER_BODY_CAP] = {0}, cb[32] = {0}, eb[24] = {0};
            if (json_get_string(content, "body", b, sizeof(b)) && b[0]) snprintf(body, sizeof(body), "%s", b);
            if (json_get_string(content, "tags", tags, sizeof(tags)) && tags[0]) p.tags = tags;
            if (json_get_string(content, "verify", eb, sizeof(eb)) && eb[0]) snprintf(verify, sizeof(verify), "%s", eb);
            if (json_get_string(content, "epistemic", eb, sizeof(eb)) && eb[0]) snprintf(verify, sizeof(verify), "%s", eb);
            if (json_get_string(content, "confidence", cb, sizeof(cb)) && cb[0]) conf = (float)atof(cb);
        } else if (content && content[0]) {
            snprintf(body, sizeof(body), "%.8000s", content);
        }
        p.body = body[0] ? body : NULL;
        p.confidence = conf;
        p.verify = verify[0] ? ember_verify_from_legacy(verify) : NULL;
        char new_id[EMBER_ID_CAP] = {0}, merr[96] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_ember_update(d->ember, target, &p, new_id, sizeof(new_id), merr, sizeof(merr));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            snprintf(out, cap, "{\"ok\":false,\"error\":\"%.80s\"}", merr[0] ? merr : "update_failed");
            return -1;
        }
        snprintf(out, cap, "{\"ok\":true,\"id\":\"%s\",\"supersedes\":\"%s\",\"updated\":true}", new_id, target);
        return 0;
    }
    if (strcmp(tool, "memory_forget") == 0) {
        if (!target || !target[0]) {
            snprintf(out, cap, "{\"ok\":false,\"error\":\"missing_id\"}");
            return -1;
        }
        int permanent = (content && strstr(content, "permanent") != NULL);
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = permanent ? lila_ember_delete_permanent(d->ember, target, NULL, 0)
                           : lila_ember_forget(d->ember, target);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            snprintf(out, cap, "{\"ok\":false,\"error\":\"not_found\"}");
            return -1;
        }
        snprintf(out, cap, "{\"ok\":true,\"id\":\"%s\",\"forgotten\":true,\"permanent\":%s}",
                 target, permanent ? "true" : "false");
        return 0;
    }
    return -1;
}

/* ------------------------------------------------------------------ */
/* Tool ABI: daemon-owned tool executor behind the registry gate       */
/* ------------------------------------------------------------------ */

typedef struct {
    LilaDaemon *d;
    const LilaInferToolCall *tc;
    char *out;
    size_t out_cap;
    ConnIo *sse_io;
    volatile int *use_cancel;
    int parallel_worker;
    char *out_reply;
    size_t out_reply_cap;
    ThoughtAccCtx *tctx;
    int ask_user_break;
    char *dyn_img;
    char inv_id[40];
    char full_output[16384];
    int full_output_len;
} DaemonToolExec;

/* Executes one already-gated tool call. Moved verbatim from the chat loop so
 * the registry handler can invoke it; returns the historical hrc code. */
static int daemon_tool_chain(DaemonToolExec *x) {
    if (!x || !x->d || !x->tc || !x->out || x->out_cap < 64) return -1;
    LilaDaemon *d = x->d;
    const LilaInferToolCall *tc = x->tc;
    char *exec_out = x->out;
    ConnIo *sse_io = x->sse_io;
    volatile int *use_cancel = x->use_cancel;
    int parallel_worker = x->parallel_worker;
    char *out_reply = x->out_reply;
    size_t out_cap = x->out_reply_cap;
    ThoughtAccCtx *tctx_ptr = x->tctx;
    char *dyn_img = x->dyn_img;
    char *inv_id = x->inv_id;
    int ask_user_break = 0;
    int already_done = 0;
    int hrc = -1;
    (void)parallel_worker; (void)out_cap; (void)out_reply; (void)tctx_ptr;
    inv_id[0] = '\0';
            if (already_done) {
                /* already populated */
            } else if (strcmp(tc->tool, "conversation_search") == 0) {
                if (!d->conversations) {
                    snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"conversations_unavailable\"}");
                    hrc = -1;
                } else {
                    const char *exclude = (tc->content[0] && strcmp(tc->content, "exclude_current") == 0)
                                          ? d->conv_thread : NULL;
                    char *ch = (char *)calloc(1, 65536);
                    if (ch) {
#ifndef _WIN32
                        pthread_mutex_lock(&d->state_mu);
#endif
                        (void)lila_conv_search_json(d->conversations, tc->target, exclude, 5, ch, 65536);
#ifndef _WIN32
                        pthread_mutex_unlock(&d->state_mu);
#endif
                        snprintf(exec_out, 16384, "%s", ch);
                        free(ch);
                        hrc = 0;
                    } else {
                        snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"oom\"}");
                        hrc = -1;
                    }
                }
            } else if (strcmp(tc->tool, "mcp_list_tools") == 0 ||
                       strcmp(tc->tool, "mcp_call") == 0) {
                hrc = daemon_mcp_client_tool(d, tc->tool, tc->target, tc->content, exec_out, 16384);
            } else if (strcmp(tc->tool, "memory_recall") == 0 ||
                       strcmp(tc->tool, "memory_remember") == 0 ||
                       strcmp(tc->tool, "memory_update") == 0 ||
                       strcmp(tc->tool, "memory_forget") == 0) {
                hrc = daemon_memory_tool(d, tc->tool, tc->target, tc->content, exec_out, 16384);
            } else if (strcmp(tc->tool, "capabilities_list") == 0) {
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                hrc = lila_cap_snapshot_json(&d->caps, exec_out, 16384) > 0 ? 0 : -1;
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
            } else if (strcmp(tc->tool, "devices_inspect") == 0) {
                LilaSentinelSnapshot snap;
                lila_sentinel_collect("/", &snap);
                char host_j[4096] = {0}, devs_j[8192] = {0};
                (void)lila_sentinel_json(&snap, host_j, sizeof(host_j));
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                (void)lila_hub_probe_devices(&d->hub);
                (void)lila_hub_devices_json(&d->hub, devs_j, sizeof(devs_j));
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
                snprintf(exec_out, 16384, "{\"host\":%s,\"connected_devices\":%s}",
                         host_j[0] ? host_j : "{}", devs_j[0] ? devs_j : "{}");
                hrc = 0;
            } else if (strcmp(tc->tool, "schedule_task") == 0) {
                char tid[24] = {0};
                const char *kind = tc->target[0] ? tc->target : "reminder";
                uint32_t iv = 10u;
                const char *msg = tc->content;
                unsigned long val = 0;
                char unit = '\0';
                if (sscanf(tc->content, "%lu%c", &val, &unit) == 2 && val > 0) {
                    if (unit == 's' || unit == 'S') iv = (uint32_t)val;
                    else if (unit == 'm' || unit == 'M') iv = (uint32_t)(val * 60u);
                    else if (unit == 'h' || unit == 'H') iv = (uint32_t)(val * 3600u);
                    const char *sep = strpbrk(tc->content, ":| ");
                    if (sep) {
                        while (*sep == ':' || *sep == '|' || *sep == ' ') ++sep;
                        if (*sep) msg = sep;
                    }
                }
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                int trc = lila_tasks_add(&d->tasks, kind, msg, msg, iv, tid, sizeof(tid));
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
                if (trc == 0) {
                    snprintf(exec_out, 16384, "{\"ok\":true,\"task_id\":\"%s\",\"kind\":\"%s\",\"interval_sec\":%u}",
                             tid, kind, (unsigned)iv);
                    hrc = 0;
                } else {
                    snprintf(exec_out, 16384, "schedule_task_error");
                }
            } else if (strcmp(tc->tool, "skill_author") == 0) {
                char sname[64] = {0}, slang[16] = "python";
                const char *colon = strchr(tc->target, ':');
                if (colon) {
                    size_t dl = (size_t)(colon - tc->target);
                    if (dl >= sizeof(sname)) dl = sizeof(sname) - 1;
                    memcpy(sname, tc->target, dl);
                    sname[dl] = '\0';
                    snprintf(slang, sizeof(slang), "%s", colon + 1);
                } else {
                    snprintf(sname, sizeof(sname), "%.63s", tc->target);
                }
                char vout[4096] = {0};
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                int src = lila_skills_author(&d->skills, &d->sandbox_iso, sname, slang,
                                             "Dynamic sandbox-verified skill", tc->content,
                                             vout, sizeof(vout));
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
                char ev[4096];
                json_escape(vout, ev, sizeof(ev));
                snprintf(exec_out, 16384, "{\"ok\":%s,\"skill\":\"%s\",\"verify_output\":\"%s\"}",
                         (src == 0) ? "true" : "false", sname, ev);
                hrc = 0;
            } else if (strcmp(tc->tool, "skill_run") == 0) {
                size_t tlen = strlen(tc->target);
                if (tlen > 5 && strcmp(tc->target + tlen - 5, "@host") == 0) {
                    /* Fail closed: promoting model-authored code to the host
                       requires a verified OIA approval path, which is not wired
                       into this inline executor yet. Sandbox execution remains
                       available via skill_run without the @host suffix. */
                    snprintf(exec_out, 16384,
                             "{\"ok\":false,\"error\":\"host_execution_requires_oia_approval\","
                             "\"hint\":\"Run the skill in the sandbox (omit @host) or ask the owner to approve host execution.\"}");
                    hrc = -1;
                } else {
                    char sout[8192] = {0};
#ifndef _WIN32
                    pthread_mutex_lock(&d->state_mu);
#endif
                    int rrc = lila_skills_run(&d->skills, &d->sandbox_iso, tc->target, tc->content, sout, sizeof(sout));
#ifndef _WIN32
                    pthread_mutex_unlock(&d->state_mu);
#endif
                    char es[8192];
                    json_escape(sout, es, sizeof(es));
                    snprintf(exec_out, 16384, "{\"ok\":%s,\"skill\":\"%s\",\"output\":\"%s\"}",
                             (rrc == 0) ? "true" : "false", tc->target, es);
                    hrc = 0;
                }
            } else if (strcmp(tc->tool, "harness_diagnose") == 0) {
                char act_j[2048] = {0}, sk_j[2048] = {0};
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                (void)lila_act_status_json(&d->act, lila_hal_now_ms(), act_j, sizeof(act_j));
                (void)lila_skills_list_json(&d->skills, sk_j, sizeof(sk_j));
                size_t co = (size_t)snprintf(exec_out, 16384, "{\"act\":%s,\"skills\":%s,\"changes\":[",
                                             act_j[0] ? act_j : "{}", sk_j[0] ? sk_j : "{}");
                for (int ci = 0; ci < d->change_count && co + 512 < 16384; ++ci) {
                    char bt[64], bbf[192], baf[256];
                    json_escape(d->changes[ci].target, bt, sizeof(bt));
                    json_escape(d->changes[ci].before_state, bbf, sizeof(bbf));
                    json_escape(d->changes[ci].after_state, baf, sizeof(baf));
                    co += (size_t)snprintf(exec_out + co, 16384 - co,
                                           "%s{\"seq\":%llu,\"tool\":\"%s\",\"target\":\"%s\",\"before\":\"%s\",\"after\":\"%s\",\"ok\":%s}",
                                           (ci > 0) ? "," : "",
                                           (unsigned long long)d->changes[ci].seq,
                                           d->changes[ci].tool, bt, bbf, baf,
                                           d->changes[ci].ok ? "true" : "false");
                }
                if (co + 3 < 16384) { exec_out[co++] = ']'; exec_out[co++] = '}'; exec_out[co] = '\0'; }
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
                hrc = 0;
            } else if (strcmp(tc->tool, "harness_observe") == 0 ||
                       strcmp(tc->tool, "trajectory_replay") == 0) {
                char runs_dir[480] = {0};
                const char *home = getenv("HOME");
                if (home && home[0]) snprintf(runs_dir, sizeof(runs_dir), "%.400s/.local/share/lila/runs", home);
                if (!runs_dir[0]) {
                    snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"runs_dir_unavailable\"}");
                    hrc = -1;
                } else if (strcmp(tc->tool, "harness_observe") == 0) {
                    char sj[8192];
                    if (lila_replay_summary_json(runs_dir, sj, sizeof(sj)) > 0) {
                        snprintf(exec_out, 16384, "{\"ok\":true,\"observer\":%s}", sj);
                        hrc = 0;
                    } else {
                        snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"replay_analyze_failed\"}");
                        hrc = -1;
                    }
                } else {
                    /* Replay: filter recorded trace + ledger lines for target run_id,
                       or summarize all recorded runs when target is empty. */
                    char erid[40] = {0};
                    json_escape(tc->target, erid, sizeof(erid));
                    char *rb = (char *)calloc(1, 16384);
                    if (!rb) {
                        snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"out_of_memory\"}");
                        hrc = -1;
                    } else if (!tc->target[0]) {
                        char sj[8192];
                        if (lila_replay_summary_json(runs_dir, sj, sizeof(sj)) > 0) {
                            int n = snprintf(rb, 16384, "{\"ok\":true,\"mode\":\"summary\",\"observer\":%s}", sj);
                            if (n > 0) { snprintf(exec_out, 16384, "%s", rb); hrc = 0; }
                        } else {
                            snprintf(rb, 16384, "{\"ok\":false,\"error\":\"replay_analyze_failed\"}");
                            snprintf(exec_out, 16384, "%s", rb);
                            hrc = -1;
                        }
                    } else {
                        char tp[560], lp[560], needle[64];
                        snprintf(tp, sizeof(tp), "%s/traces.jsonl", runs_dir);
                        snprintf(lp, sizeof(lp), "%s/ledger.jsonl", runs_dir);
                        snprintf(needle, sizeof(needle), "\"run_id\":\"%s\"", erid);
                        size_t o = (size_t)snprintf(rb, 16384, "{\"ok\":true,\"mode\":\"run\",\"run_id\":\"%s\",\"traces\":[", erid);
                        int first = 1, tcount = 0, vcount = 0, fcount = 0;
                        FILE *rf = fopen(tp, "rb");
                        if (rf) {
                            char line[2048];
                            while (fgets(line, sizeof(line), rf) && o + 2100 < 16384) {
                                if (!strstr(line, needle)) continue;
                                size_t ll = strlen(line);
                                while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = '\0';
                                char tool[64] = {0}, st[24] = {0};
                                int ver = 0;
                                (void)lila_replay_classify_trace_line(line, tool, sizeof(tool), st, sizeof(st), &ver);
                                tcount++;
                                if (ver) vcount++;
                                if (strcmp(st, "ok") != 0) fcount++;
                                o += (size_t)snprintf(rb + o, 16384 - o, "%s%s", first ? "" : ",", line);
                                first = 0;
                            }
                            fclose(rf);
                        }
                        o += (size_t)snprintf(rb + o, 16384 - o, "],\"ledger\":[");
                        first = 1;
                        int lcount = 0, lverified = 0;
                        rf = fopen(lp, "rb");
                        if (rf) {
                            char line[2048];
                            while (fgets(line, sizeof(line), rf) && o + 2100 < 16384) {
                                if (!strstr(line, needle)) continue;
                                size_t ll = strlen(line);
                                while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = '\0';
                                lcount++;
                                if (strstr(line, "\"verdict\":\"verified\"")) lverified++;
                                o += (size_t)snprintf(rb + o, 16384 - o, "%s%s", first ? "" : ",", line);
                                first = 0;
                            }
                            fclose(rf);
                        }
                        o += (size_t)snprintf(rb + o, 16384 - o,
                            "],\"summary\":{\"traces\":%d,\"trace_verified\":%d,\"trace_failed\":%d,"
                            "\"ledger_entries\":%d,\"ledger_verified\":%d}}",
                            tcount, vcount, fcount, lcount, lverified);
                        snprintf(exec_out, 16384, "%s", rb);
                        hrc = (tcount > 0 || lcount > 0) ? 0 : -1;
                    }
                    free(rb);
                }
            } else if (strcmp(tc->tool, "result_read") == 0) {
                const char *home = getenv("HOME");
                int okh = home && home[0] && strncmp(tc->target, "res_", 4) == 0;
                if (okh) {
                    for (const char *q = tc->target; *q; ++q) {
                        if (!(isalnum((unsigned char)*q) || *q == '_')) { okh = 0; break; }
                    }
                }
                if (!okh) {
                    snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"invalid_result_handle\"}");
                    hrc = -1;
                } else {
                    char rpath[600];
                    snprintf(rpath, sizeof(rpath), "%.300s/.local/share/lila/results/%s.out", home, tc->target);
                    FILE *rf = fopen(rpath, "rb");
                    if (!rf) {
                        snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"result_not_found\"}");
                        hrc = -1;
                    } else {
                        char *rb = (char *)calloc(1, 16385);
                        char *esc = (char *)calloc(1, 24600);
                        if (!rb || !esc) {
                            free(rb); free(esc); fclose(rf);
                            snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"oom\"}");
                            hrc = -1;
                        } else {
                            size_t got = fread(rb, 1, 16384, rf);
                            int more = (fgetc(rf) != EOF);
                            fclose(rf);
                            rb[got] = '\0';
                            json_escape(rb, esc, 24000);
                            snprintf(exec_out, 16384,
                                     "{\"ok\":true,\"handle\":\"%s\",\"truncated\":%s,\"content\":\"%s\"}",
                                     tc->target, more ? "true" : "false", esc);
                            free(rb); free(esc);
                            hrc = 0;
                        }
                    }
                }
            } else if (strcmp(tc->tool, "skill_list") == 0) {
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                (void)lila_skills_list_json(&d->skills, exec_out, 16384);
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
                hrc = 0;
            } else if (strcmp(tc->tool, "skill_save") == 0) {
                char tname[64] = {0}, err[64] = {0}, es[128] = {0};
                int src = lila_skills_promote_to_tool(&d->skills, tc->target, tc->content,
                                                      tname, sizeof(tname), err, sizeof(err));
                if (src == 0) {
                    (void)daemon_register_dynamic_tool(d, tname, tc->content);
                    json_escape(tname, es, sizeof(es));
                    snprintf(exec_out, 16384,
                             "{\"ok\":true,\"tool\":\"%s\",\"persisted\":true,\"note\":\"Saved as a model tool; callable now and after restart.\"}",
                             es);
                    hrc = 0;
                } else {
                    json_escape(err, es, sizeof(es));
                    snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"%s\"}", es[0] ? es : "promote_failed");
                    hrc = -1;
                }
            } else if (strcmp(tc->tool, "skill_forget") == 0) {
                char tname[64] = {0};
                if (strncmp(tc->target, "skill_", 6) == 0) snprintf(tname, sizeof(tname), "%.63s", tc->target);
                else snprintf(tname, sizeof(tname), "skill_%.50s", tc->target);
                int src = lila_skills_demote_tool(&d->skills, tc->target);
                daemon_unregister_dynamic_tool(d, tname);
                if (src == 0) {
                    snprintf(exec_out, 16384, "{\"ok\":true,\"removed\":\"%s\"}", tname);
                    hrc = 0;
                } else {
                    snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"tool_not_found\"}");
                    hrc = -1;
                }
            } else if (strncmp(tc->tool, "skill_", 6) == 0 &&
                       strcmp(tc->tool, "skill_list") != 0) {
                /* Dynamic tool saved from a sandbox-verified skill. */
                const char *base = tc->tool + 6;
                char sname[64];
                snprintf(sname, sizeof(sname), "%.63s", base);
                char sout[8192] = {0};
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                int rrc = lila_skills_run(&d->skills, &d->sandbox_iso, sname, tc->content, sout, sizeof(sout));
                if (rrc != 0 && strchr(sname, '_')) {
                    /* Saved tool ids use underscores; retry the hyphenated skill name. */
                    for (char *p = sname; *p; ++p) if (*p == '_') *p = '-';
                    rrc = lila_skills_run(&d->skills, &d->sandbox_iso, sname, tc->content, sout, sizeof(sout));
                }
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
                char es[8192];
                json_escape(sout, es, sizeof(es));
                snprintf(exec_out, 16384, "{\"ok\":%s,\"tool\":\"%s\",\"output\":\"%s\"}",
                         (rrc == 0) ? "true" : "false", tc->tool, es);
                hrc = (rrc == 0) ? 0 : -1;
            } else if (strcmp(tc->tool, "host_files") == 0) {
                char qbuf[256] = {0};
                snprintf(qbuf, sizeof(qbuf), "%s", tc->target[0] ? tc->target : "downloads");
                const char *py_script =
                    "import os,sys,glob,json\n"
                    "q=(sys.argv[1] if len(sys.argv)>1 else '').strip()\n"
                    "ql=q.lower()\n"
                    "skip={'windows','program files','program files (x86)','programdata','recovery','perflogs','msocache','appdata','node_modules','.git','.venv','__pycache__','build','dist','target','system volume information','$recycle.bin'}\n"
                    "roots=[]\n"
                    "if len(q)>=2 and q[1]==':':\n"
                    "  p='/mnt/'+q[0].lower()+'/'+q[2:].replace('\\\\','/').lstrip('/')\n"
                    "  if os.path.exists(p): roots.append(p)\n"
                    "  ql=''\n"
                    "elif q.startswith('/') and os.path.exists(q):\n"
                    "  roots.append(q); ql=''\n"
                    "else:\n"
                    "  for p in glob.glob('/mnt/c/Users/*'):\n"
                    "    for d in ('Downloads','Desktop','Documents','Pictures','Videos','Music'):\n"
                    "      dp=os.path.join(p,d)\n"
                    "      if os.path.isdir(dp): roots.append(dp)\n"
                    "  for d in ('~/Downloads','~/Desktop','~/Documents','~/Pictures','~/Videos','~/Music'):\n"
                    "    dp=os.path.expanduser(d)\n"
                    "    if os.path.isdir(dp) and dp not in roots: roots.append(dp)\n"
                    "  if ql not in ('downloads','desktop','documents','pictures','videos','music'):\n"
                    "    for drv in sorted(glob.glob('/mnt/?')):\n"
                    "      for ent in sorted(glob.glob(os.path.join(drv,'*'))):\n"
                    "        bn=os.path.basename(ent).lower()\n"
                    "        if bn in skip or bn=='users' or bn.startswith('$') or bn.startswith('.'): continue\n"
                    "        if os.path.isdir(ent) and ent not in roots: roots.append(ent)\n"
                    "res=[]\n"
                    "for r in roots:\n"
                    "  if ql in ('downloads','desktop','documents','pictures','videos','music') and not r.lower().endswith(ql): continue\n"
                    "  rdepth=r.rstrip('/').count('/')\n"
                    "  for cur,dirs,files in os.walk(r):\n"
                    "    dirs[:]=[d for d in dirs if d.lower() not in skip]\n"
                    "    if cur.rstrip('/').count('/')-rdepth>=5: dirs[:]=[]\n"
                    "    for fn in sorted(files, reverse=True):\n"
                    "      if ql and ql not in ('downloads','desktop','documents','pictures','videos','music') and ql not in fn.lower(): continue\n"
                    "      fp=os.path.join(cur,fn)\n"
                    "      wp=(fp[5].upper()+':\\\\'+fp[7:].replace('/','\\\\')) if (len(fp)>7 and fp.startswith('/mnt/') and fp[6]=='/') else fp\n"
                    "      try: res.append({'name':fn,'path':wp,'size':os.path.getsize(fp)})\n"
                    "      except Exception: pass\n"
                    "      if len(res)>=20: break\n"
                    "    if len(res)>=20: break\n"
                    "print(json.dumps(res[:20]))\n";
                const char *argv[4] = { "python3", "-c", py_script, qbuf };
                const char *argv_z[5] = { argv[0], argv[1], argv[2], argv[3], NULL };
                LilaExecRequest req;
                memset(&req, 0, sizeof(req));
                req.argv = argv_z;
                req.timeout_ms = 6000u;
                req.max_bytes = 12288u;
                LilaExecResult er;
                memset(&er, 0, sizeof(er));
                (void)lila_sandbox_exec(&req, exec_out, 16384, &er);
                if (strstr(tc->content, "attach")) {
                    char first_path[512] = {0};
                    if (json_get_string(exec_out, "path", first_path, sizeof(first_path)) && first_path[0]) {
#ifndef _WIN32
                        pthread_mutex_lock(&d->state_mu);
#endif
                        (void)emit_event_and_wake(d, "host_attach", "attach", first_path);
#ifndef _WIN32
                        pthread_mutex_unlock(&d->state_mu);
#endif
                    }
                }
                hrc = 0;
            } else if (strcmp(tc->tool, "sensa_media") == 0) {
                char sensa_j[2048] = {0};
                lila_sensa_status_json(&d->sensa, sensa_j, sizeof(sensa_j));
                char et[512];
                json_escape(tc->target, et, sizeof(et));
                snprintf(exec_out, 16384, "{\"target\":\"%s\",\"sensa\":%s}", et, sensa_j[0] ? sensa_j : "{}");
                hrc = 0;
            } else if (strcmp(tc->tool, "host_open") == 0) {
                int ack_ok = 0;
                char ev[512] = {0}, eev[768] = {0}, et[512] = {0};
                (void)daemon_host_rpc(d, "host_open", "open", tc->target, 6000, &ack_ok, ev, sizeof(ev));
                json_escape(ev, eev, sizeof(eev));
                json_escape(tc->target, et, sizeof(et));
                snprintf(exec_out, 16384, "{\"ok\":%s,\"target\":\"%s\",\"evidence\":\"%s\"}",
                         ack_ok ? "true" : "false", et, eev);
                hrc = 0;
            } else if (strcmp(tc->tool, "host_control") == 0) {
                const char *act = tc->target[0] ? tc->target : "focus_window";
                int ack_ok = 0;
                char ev[512] = {0}, eev[768] = {0};
                (void)daemon_host_rpc(d, "host_control", act, tc->content, 4000, &ack_ok, ev, sizeof(ev));
                json_escape(ev, eev, sizeof(eev));
                snprintf(exec_out, 16384, "{\"ok\":%s,\"action\":\"%s\",\"evidence\":\"%s\"}",
                         ack_ok ? "true" : "false", act, eev);
                hrc = 0;
            } else if (strcmp(tc->tool, "screen_observe") == 0) {
                const char *tgt = tc->target[0] ? tc->target : "full";
                int ack_ok = 0;
                char ev[512] = {0}, eev[768] = {0};
                uint64_t seq = daemon_host_rpc(d, "screen_observe", tgt, tc->content, 4000, &ack_ok, ev, sizeof(ev));
                if (ack_ok) {
#ifndef _WIN32
                    pthread_mutex_lock(&d->state_mu);
#endif
                    if (d->latest_screen_b64 && d->latest_screen_b64[0] &&
                        (d->latest_screen_seq == seq || (d->duplex && lila_duplex_is_connected(d->duplex)))) {
                        free(dyn_img);
                        dyn_img = strdup(d->latest_screen_b64);
                    }
#ifndef _WIN32
                    pthread_mutex_unlock(&d->state_mu);
#endif
                }
                json_escape(ev, eev, sizeof(eev));
                snprintf(exec_out, 16384, "{\"ok\":%s,\"vision_attached\":%s,\"evidence\":\"%s\"}",
                         ack_ok ? "true" : "false", dyn_img ? "true" : "false", eev);
                hrc = 0;
            } else if (strcmp(tc->tool, "device_sense") == 0) {
                const char *tgt = tc->target[0] ? tc->target : "list";
                uint64_t seq = 0;
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                seq = emit_event_and_wake(d, "device_sense", tgt, tc->content);
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
                int ack_ok = 0;
                char ev[512] = {0}, eev[768] = {0};
                wait_for_host_ack(d, seq, 5000, &ack_ok, ev, sizeof(ev));
                if (strncmp(tgt, "eyes:", 5) == 0 && ack_ok) {
#ifndef _WIN32
                    pthread_mutex_lock(&d->state_mu);
#endif
                    if (d->latest_screen_b64 && d->latest_screen_b64[0]) {
                        free(dyn_img);
                        dyn_img = strdup(d->latest_screen_b64);
                    }
#ifndef _WIN32
                    pthread_mutex_unlock(&d->state_mu);
#endif
                }
                json_escape(ev, eev, sizeof(eev));
                if (strcmp(tgt, "list") == 0) {
                    char hubs[4096] = {0};
#ifndef _WIN32
                    pthread_mutex_lock(&d->state_mu);
#endif
                    lila_hub_devices_json(&d->hub, hubs, sizeof(hubs));
#ifndef _WIN32
                    pthread_mutex_unlock(&d->state_mu);
#endif
                    snprintf(exec_out, 16384,
                             "{\"ok\":%s,\"sense\":\"list\",\"local_senses\":\"%s\",\"paired_devices\":%s}",
                             ack_ok ? "true" : "false", eev, hubs[0] ? hubs : "[]");
                } else {
                    snprintf(exec_out, 16384,
                             "{\"ok\":%s,\"sense\":\"%s\",\"vision_attached\":%s,\"evidence\":\"%s\"}",
                             ack_ok ? "true" : "false", tgt, dyn_img ? "true" : "false", eev);
                }
                hrc = 0;
            } else if (strcmp(tc->tool, "ui_tree") == 0) {
                const char *tgt = tc->target[0] ? tc->target : "foreground";
                uint64_t t_d0 = lila_hal_now_ms();
                int ack_ok = 0;
                char ev[4096] = {0}, eev[4608] = {0};
                uint64_t seq = daemon_host_rpc(d, "ui_tree", tgt, tc->content, 4000, &ack_ok, ev, sizeof(ev));
                uint64_t t_d1 = lila_hal_now_ms();
                {
                    LilaActionClock6 c6;
                    memset(&c6, 0, sizeof(c6));
                    c6.seq = seq;
                    snprintf(c6.action, sizeof(c6.action), "ui_tree");
                    c6.observe_ms = (double)(t_d1 - t_d0);
                    c6.ok = ack_ok ? 1 : 0;
#ifndef _WIN32
                    pthread_mutex_lock(&d->state_mu);
#endif
                    lila_harness_record_clock6(&d->harness, &c6);
#ifndef _WIN32
                    pthread_mutex_unlock(&d->state_mu);
#endif
                }
                char *tree_json = NULL;
                if (ack_ok) {
#ifndef _WIN32
                    pthread_mutex_lock(&d->state_mu);
#endif
                    if (d->latest_ui_tree_json && d->latest_ui_tree_json[0] && d->latest_ui_tree_seq == seq) {
                        tree_json = strdup(d->latest_ui_tree_json);
                    }
#ifndef _WIN32
                    pthread_mutex_unlock(&d->state_mu);
#endif
                    if (!tree_json && ev[0] == '{') {
                        tree_json = strdup(ev);
                    }
                }
                json_escape(ev, eev, sizeof(eev));
                if (tree_json) {
                    snprintf(exec_out, 16384, "{\"ok\":%s,\"evidence\":\"%s\",\"tree\":%s}",
                             ack_ok ? "true" : "false", eev, tree_json);
                    free(tree_json);
                } else {
                    snprintf(exec_out, 16384, "{\"ok\":%s,\"evidence\":\"%s\"}",
                             ack_ok ? "true" : "false", eev);
                }
                hrc = 0;
            } else if (strcmp(tc->tool, "subagent_spawn") == 0) {
                char sid[24] = {0};
                int src = subagent_spawn_internal(d, tc->target, tc->content, sid, sizeof(sid));
                char erole[160];
                json_escape(tc->target[0] ? tc->target : "worker", erole, sizeof(erole));
                snprintf(exec_out, 16384, "{\"ok\":%s,\"id\":\"%s\",\"role\":\"%s\",\"status\":\"%s\"}",
                         (src == 0) ? "true" : "false", sid, erole, (src == 0) ? "running" : "error");
                hrc = (src == 0) ? 0 : -1;
            } else if (strcmp(tc->tool, "subagent_status") == 0) {
                hrc = subagent_status_json(d, tc->target, exec_out, 16384);
            } else if (strcmp(tc->tool, "subagent_list") == 0) {
                subagent_list_json(d, exec_out, 16384);
                hrc = 0;
            } else if (strcmp(tc->tool, "subagent_wait") == 0) {
                int wms = tc->content[0] ? atoi(tc->content) : 30000;
                hrc = subagent_wait_internal(d, tc->target, wms, use_cancel, exec_out, 16384);
            } else if (strcmp(tc->tool, "ask_user") == 0) {
                const char *q = tc->target[0] ? tc->target : "How would you like me to proceed?";
                char eq[1024];
                json_escape(q, eq, sizeof(eq));
                snprintf(exec_out, 16384, "{\"ok\":true,\"status\":\"blocked\",\"question\":\"%s\"}", eq);
                if (parallel_worker) {
                    snprintf(out_reply, out_cap, "BLOCKED_QUESTION: %s", q);
                } else if (tc->content[0]) {
                    snprintf(out_reply, out_cap, "%s\nOptions: %s", q, tc->content);
                } else {
                    snprintf(out_reply, out_cap, "%s", q);
                }
                (void)emit_event_and_wake(d, "ui_control", "toast", q);
                hrc = 0;
                ask_user_break = 1;
            } else if (strcmp(tc->tool, "ui_control") == 0) {
                const char *act = tc->target[0] ? tc->target : "toast";
                int ack_ok = 0;
                char ev[512] = {0}, eev[768] = {0};
                (void)daemon_host_rpc(d, "ui_control", act, tc->content, 2500, &ack_ok, ev, sizeof(ev));
                json_escape(ev, eev, sizeof(eev));
                snprintf(exec_out, 16384, "{\"ok\":%s,\"action\":\"%s\",\"evidence\":\"%s\"}",
                         ack_ok ? "true" : "false", act, eev);
                hrc = 0;
            } else if (strcmp(tc->tool, "device_act") == 0) {
                char dev[48] = "local", act[24] = "noop", txt[1024] = {0};
                int ax = 0, ay = 0;
                const char *colon = strchr(tc->target, ':');
                if (colon) {
                    size_t dl = (size_t)(colon - tc->target);
                    if (dl >= sizeof(dev)) dl = sizeof(dev) - 1;
                    memcpy(dev, tc->target, dl);
                    dev[dl] = '\0';
                    snprintf(act, sizeof(act), "%s", colon + 1);
                } else if (tc->target[0]) {
                    snprintf(act, sizeof(act), "%.23s", tc->target);
                }
                if (tc->content[0]) {
                    int is_coord = (strcmp(act, "click") == 0 || strcmp(act, "double_click") == 0 ||
                                    strcmp(act, "right_click") == 0 || strcmp(act, "move") == 0 ||
                                    strcmp(act, "drag") == 0 || strcmp(act, "scroll") == 0);
                    int n = is_coord ? sscanf(tc->content, "%d,%d,%1023[^\n]", &ax, &ay, txt) : 0;
                    if (n < 2) {
                        ax = 0; ay = 0;
                        snprintf(txt, sizeof(txt), "%.1023s", tc->content);
                    }
                }
                const char *st = "preview";
                uint64_t t_a0 = lila_hal_now_ms();
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                int arc = lila_act_record(&d->act, lila_hal_now_ms(), dev, act, ax, ay, txt, &st);
                if (arc == 1) {
                    char msg[192];
                    snprintf(msg, sizeof(msg), "Dry-run preview: %s on %s", act, dev);
                    (void)emit_event_and_wake(d, "ui_control", "toast", msg);
                }
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
                if (arc == 0 && strcmp(dev, "local") == 0) {
                    int is_coord_act = (strcmp(act, "click") == 0 || strcmp(act, "double_click") == 0 ||
                                        strcmp(act, "right_click") == 0 || strcmp(act, "move") == 0 ||
                                        strcmp(act, "drag") == 0 || strcmp(act, "scroll") == 0);
                    char det[1152];
                    if (is_coord_act) snprintf(det, sizeof(det), "%d,%d,%s", ax, ay, txt);
                    else snprintf(det, sizeof(det), "%s", txt);
                    int ack_ok = 0;
                    char ev[512] = {0}, eev[768] = {0};
                    uint64_t act_seq = daemon_host_rpc(d, "os_act", act, det,
                                                       (strcmp(act, "batch") == 0) ? 12000 : 4000,
                                                       &ack_ok, ev, sizeof(ev));
                    uint64_t t_a1 = lila_hal_now_ms();
                    LilaActionClock6 c6;
                    memset(&c6, 0, sizeof(c6));
                    c6.seq = act_seq;
                    snprintf(c6.action, sizeof(c6.action), "device_act:%s", act);
                    c6.dispatch_ms = (d->duplex && lila_duplex_is_connected(d->duplex)) ? 0.1 : 0.5;
                    c6.app_resp_ms = (double)(t_a1 - t_a0);
                    c6.ok = ack_ok ? 1 : 0;
#ifndef _WIN32
                    pthread_mutex_lock(&d->state_mu);
#endif
                    lila_harness_record_clock6(&d->harness, &c6);
#ifndef _WIN32
                    pthread_mutex_unlock(&d->state_mu);
#endif
                    json_escape(ev, eev, sizeof(eev));
                    snprintf(exec_out, 16384, "{\"ok\":%s,\"device\":\"local\",\"action\":\"%s\",\"status\":\"%s\",\"evidence\":\"%s\"}",
                             ack_ok ? "true" : "false", act, ack_ok ? "executed" : "failed", eev);
                    hrc = 0;
                } else {
                    if (arc == 0 && strcmp(dev, "local") != 0) {
                        char pjson[256], out[4096] = {0};
                        snprintf(pjson, sizeof(pjson), "{\"x\":%d,\"y\":%d,\"text\":\"%s\"}", ax, ay, txt);
#ifndef _WIN32
                        pthread_mutex_lock(&d->state_mu);
#endif
                        (void)lila_hub_edge_send_cmd(&d->hub, dev, act, pjson, out, sizeof(out));
#ifndef _WIN32
                        pthread_mutex_unlock(&d->state_mu);
#endif
                    }
                    snprintf(exec_out, 16384, "{\"ok\":%s,\"device\":\"%s\",\"action\":\"%s\",\"status\":\"%s\"}",
                             (arc >= 0) ? "true" : "false", dev, act, st);
                    hrc = 0;
                }
            } else if (strcmp(tc->tool, "sandbox_run") == 0 &&
                       (strncmp(tc->target, "open ", 5) == 0 ||
                        strncmp(tc->target, "start ", 6) == 0 ||
                        strncmp(tc->target, "explorer ", 9) == 0 ||
                        strncmp(tc->content, "open ", 5) == 0 ||
                        strncmp(tc->content, "start ", 6) == 0)) {
                snprintf(exec_out, 16384,
                         "{\"error\":\"use_host_open_for_os_apps\","
                         "\"hint\":\"Do not use sandbox_run to open PC apps or files; call host_open instead.\"}");
                hrc = -1;
            } else {
                int tok_ok = 0;
                if (!d->tainted) {
                    char principal[LILA_TOKEN_PRINCIPAL_CAP];
                    if (tl_subagent_depth > 0 && tl_subagent_role[0])
                        snprintf(principal, sizeof(principal), "subagent:%.20s", tl_subagent_role);
                    else
                        snprintf(principal, sizeof(principal), "owner");
#ifndef _WIN32
                    pthread_mutex_lock(&d->state_mu);
#endif
                    tok_ok = lila_tokens_check_and_consume_for(&d->tokens, principal,
                                                               tc->tool, tc->target, lila_hal_now_ms(), NULL);
#ifndef _WIN32
                    pthread_mutex_unlock(&d->state_mu);
#endif
                }
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                int prev_auto = d->harness.auto_approve;
                if (tok_ok) d->harness.auto_approve = 1;
                hrc = lila_harness_invoke(&d->harness, tc->tool, tc->target, tc->content, exec_out, 16384, inv_id);
                d->harness.auto_approve = prev_auto;
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
                if (hrc == 1 && inv_id[0] && sse_io) {
                    if (sse_io) {
                        char etool[128], etarg[512], af[1024];
                        json_escape(tc->tool, etool, sizeof(etool));
                        json_escape(tc->target, etarg, sizeof(etarg));
                        int alen = snprintf(af, sizeof(af),
                            "data: {\"type\":\"approval\",\"invocation_id\":\"%s\",\"tool\":\"%s\",\"target\":\"%s\"}\n\n",
                            inv_id, etool, etarg);
                        if (alen > 0) (void)conn_write(sse_io, af, alen);
                    }
                    char wmsg[256];
                    snprintf(wmsg, sizeof(wmsg), "\nWaiting for owner approval: %.60s %.160s\n", tc->tool, tc->target);
                    append_and_emit_thought(tctx_ptr, wmsg, strlen(wmsg));
                    int wrc = daemon_wait_approval(d, inv_id, use_cancel);
                    if (wrc == 1) {
#ifndef _WIN32
                        pthread_mutex_lock(&d->state_mu);
#endif
                        if (strcmp(d->harness.last_exec_id, inv_id) == 0) {
                            snprintf(exec_out, 16384, "%s", d->harness.last_exec_output);
                            hrc = d->harness.last_exec_rc == 0 ? 0 : -1;
                        } else {
                            hrc = -1;
                            snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"approval_result_missing\"}");
                        }
#ifndef _WIN32
                        pthread_mutex_unlock(&d->state_mu);
#endif
                        append_and_emit_thought(tctx_ptr, "Approved by owner.\n", 0);
                    } else {
                        hrc = -3;
                        snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"%s\"}",
                                 wrc == -1 ? "approval_rejected" : "approval_timeout");
                        append_and_emit_thought(tctx_ptr, wrc == -1 ? "Owner rejected the action.\n" : "Approval timed out.\n", 0);
                    }
                }
            }
    x->ask_user_break = ask_user_break;
    x->dyn_img = dyn_img;
    return hrc;
}

/* Canonical structured arguments for the registry digest/validation: prefer
 * the model's raw JSON arguments when they validate against the catalog
 * schema; otherwise fall back to the two-string canonical form. */
static void daemon_build_call_args(const LilaInferToolCall *tc, const LilaToolSpec *spec,
                                   char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!tc) return;
    if (tc->arguments[0] == '{') {
        if (spec && lila_registry_validate_args(spec, tc->arguments, NULL, 0) == 0) {
            snprintf(out, cap, "%s", tc->arguments);
            return;
        }
        /* Legacy provider aliases: some models use path/file/code keys instead
           of the catalog's target/content; normalize only those. Any other
           malformed structured object is passed through so the registry
           rejects it as invalid_args instead of silently coercing it. */
        if (!(strstr(tc->arguments, "\"path\"") || strstr(tc->arguments, "\"file\"") ||
              strstr(tc->arguments, "\"code\""))) {
            snprintf(out, cap, "%s", tc->arguments);
            return;
        }
    }
    char *ec = (char *)calloc(1, 33000);
    if (!ec) { snprintf(out, cap, "{}"); return; }
    char et[768];
    json_escape(tc->target, et, sizeof(et));
    json_escape(tc->content, ec, 32768);
    snprintf(out, cap, "{\"target\":\"%s\",\"content\":\"%s\"}", et, ec);
    free(ec);
}

static void daemon_store_result(LilaDaemon *d, const char *data, int len, char out_handle[48]) {
    (void)d;
    if (!out_handle) return;
    out_handle[0] = '\0';
    if (!data || len <= 0) return;
    const char *home = getenv("HOME");
    if (!home || !home[0]) return;
    char hx[65];
    rt_sha256_hex(data, (size_t)len, hx);
    char handle[48];
    snprintf(handle, sizeof(handle), "res_%.24s", hx);
    char path[640];
    snprintf(path, sizeof(path), "%.300s/.local/share/lila/results/%s.out", home, handle);
    ensure_parent_dir_path(path);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    size_t wn = fwrite(data, 1, (size_t)len, f);
    fclose(f);
    if (wn == (size_t)len) snprintf(out_handle, 48, "%s", handle);
}

static int daemon_registry_handler(const char *args_json, void *ctx, char *out,
                                   size_t out_cap, int *out_truncated) {
    (void)args_json; /* execution uses the parsed call carried in x->tc */
    DaemonToolExec *x = (DaemonToolExec *)ctx;
    if (!x || !x->d || !x->tc) return -1;
    x->out = x->full_output;
    x->out_cap = sizeof(x->full_output);
    x->full_output[0] = '\0';
    x->inv_id[0] = '\0';
    int hrc = daemon_tool_chain(x);
    x->full_output_len = (int)strlen(x->full_output);
    if (out && out_cap) {
        size_t take = (size_t)x->full_output_len;
        if (take > out_cap - 1) {
            take = out_cap - 1;
            if (out_truncated) *out_truncated = 1;
        }
        memcpy(out, x->full_output, take);
        out[take] = '\0';
    }
    return hrc;
}

static void transcript_fill_missing_results(LilaTranscript *tr, const LilaInferToolCall *calls, int n,
                                            const char *status, const char *body) {
    if (!tr || !calls || n <= 0) return;
    for (int c = 0; c < n; ++c) {
        if (!calls[c].tool[0]) continue;
        int found = 0;
        for (int i = tr->count - 1; i >= 0; --i) {
            const LilaTranscriptMsg *m = &tr->msgs[i];
            if (m->kind == LILA_MSG_ASSISTANT) break;
            if (m->kind == LILA_MSG_TOOL_RESULT && strcmp(m->call_id, calls[c].call_id) == 0) {
                found = 1;
                break;
            }
        }
        if (!found) {
            lila_transcript_append_tool_result(tr, calls[c].call_id, calls[c].tool, status,
                                               body, "", 0, LILA_TRUST_TOOL);
        }
    }
}

static void daemon_seed_chat_ctx_from_events(LilaDaemon *d) {
    if (!d || !d->conversations) return;
    lila_context_init(&d->chat_ctx);
    int n = lila_conv_event_count(d->conversations);
    if (n <= 0) return;
    int picked[16];
    int np = 0;
    int skip_turns = 0;
    for (int i = n - 1; i >= 0 && np < 16; --i) {
        const LilaConvEvent *e = lila_conv_event_at(d->conversations, i);
        if (!e) continue;
        if (strcmp(e->thread, d->conv_thread) != 0) continue;
        if (d->active_chunk_id[0] && strcmp(e->topic, d->active_chunk_id) != 0) continue;
        if (strcmp(e->role, "system") == 0 && strcmp(e->tool, "chat_rewind") == 0) {
            int rw = 1;
            if (sscanf(e->content, "Rewound %d", &rw) == 1 && rw > 0) skip_turns += rw;
            else skip_turns += 1;
            continue;
        }
        if (strcmp(e->role, "user") != 0 && strcmp(e->role, "assistant") != 0) continue;
        if (!e->content[0]) continue;
        if (skip_turns > 0) {
            if (strcmp(e->role, "user") == 0) skip_turns--;
            continue;
        }
        picked[np++] = i;
    }
    char last_assistant[LILA_CONV_CONTENT_CAP];
    last_assistant[0] = '\0';
    int is_asi = 0;
    if (d->infer) {
        LilaInferInfo ii;
        memset(&ii, 0, sizeof(ii));
        lila_infer_get_info(d->infer, &ii);
        is_asi = (strcmp(ii.provider, "asi") == 0);
    }
    int start_k = (is_asi && np > 6) ? 5 : (np - 1);
    for (int k = start_k; k >= 0; --k) {
        const LilaConvEvent *e = lila_conv_event_at(d->conversations, picked[k]);
        if (!e) continue;
        int is_assistant = (strcmp(e->role, "assistant") == 0);
        if (is_assistant) {
            if (strncmp(e->content, "I tried to call a tool", 22) == 0 ||
                strncmp(e->content, "An action requires your approval", 32) == 0) continue;
            if (last_assistant[0] && strcmp(last_assistant, e->content) == 0) continue;
            snprintf(last_assistant, sizeof(last_assistant), "%s", e->content);
        }
        lila_context_push(&d->chat_ctx, is_assistant ? 0 : 1, e->content);
    }
}

static void daemon_route_context_chunk(
    LilaDaemon *d,
    const char *req_thread,
    const char *user_text,
    int is_task,
    char out_chunk_id[48],
    char out_title[128],
    char out_kind[16]
) {
    out_chunk_id[0] = '\0';
    snprintf(out_title, 128, "%.60s", user_text ? user_text : "chat");
    snprintf(out_kind, 16, "%s", is_task ? "task" : "chat");
    if (!d || !d->conversations) {
        snprintf(out_chunk_id, 48, "ctx_0001");
        return;
    }

    LilaConvChunk chunks[12];
    int n_chunks = 0;
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    n_chunks = lila_conv_list_chunks(d->conversations, req_thread, chunks, 12);
    char cur_id[48];
    snprintf(cur_id, sizeof(cur_id), "%s", d->active_chunk_id);
    if (d->next_chunk_seq < (uint32_t)n_chunks) d->next_chunk_seq = (uint32_t)n_chunks;
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif

    if (n_chunks == 0 || !d->infer || getenv("LILA_DISABLE_CONTEXT_ROUTER") != NULL) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        if (!cur_id[0]) {
            d->next_chunk_seq++;
            snprintf(cur_id, sizeof(cur_id), "ctx_%04u", d->next_chunk_seq);
            snprintf(d->active_chunk_id, sizeof(d->active_chunk_id), "%s", cur_id);
        }
        snprintf(out_chunk_id, 48, "%s", cur_id);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return;
    }

    if (!cur_id[0]) snprintf(cur_id, sizeof(cur_id), "%s", chunks[n_chunks - 1].id);

    /* Ask the brain to decide: continue active chunk, switch to a paused chunk, or start a new chunk. */
    char *rprompt = (char *)calloc(1, 4096);
    char *rbuf = (char *)calloc(1, 1024);
    if (!rprompt || !rbuf) {
        free(rprompt); free(rbuf);
        snprintf(out_chunk_id, 48, "%s", cur_id);
        return;
    }
    size_t po = (size_t)snprintf(rprompt, 4096,
        "You are a conversation context router. Given the saved context chunks and the new user message, "
        "reply with ONLY one JSON object: {\"action\":\"continue\"|\"switch\"|\"new\",\"chunk_id\":\"<id>\","
        "\"title\":\"<2-5 word topic>\",\"kind\":\"chat\"|\"task\"}.\n"
        "- Use \"continue\" if the message follows up on the active chunk.\n"
        "- Use \"switch\" with chunk_id if it returns to a paused chunk.\n"
        "- Use \"new\" if it changes to a new topic or greeting.\n\n"
        "Active chunk: %s\nSaved chunks:\n", cur_id);
    int start_c = n_chunks > 8 ? (n_chunks - 8) : 0;
    for (int i = start_c; i < n_chunks && po + 240 < 3600; ++i) {
        po += (size_t)snprintf(rprompt + po, 4096 - po,
            "- %s [%s/%s] title=\"%.48s\" summary=\"%.80s\"\n",
            chunks[i].id, chunks[i].kind, chunks[i].status, chunks[i].title, chunks[i].summary);
    }
    snprintf(rprompt + po, 4096 - po, "\nNew user message: \"%.300s\"", user_text ? user_text : "");

    LilaContextWindow tmp_ctx;
    lila_context_init(&tmp_ctx);
    LilaInferParams rp;
    memset(&rp, 0, sizeof(rp));
    rp.max_new_tokens = 128u;
    rp.think_budget = 64u;
    rp.temperature = 0.1f;
    rp.enable_tools = 0;

    LilaInferResult rres;
    memset(&rres, 0, sizeof(rres));
    rres.text = rbuf;
    rres.text_cap = 1024;
    volatile int no_cancel = 0;

#ifndef _WIN32
    pthread_mutex_lock(&d->asi_mu);
#endif
    lila_infer_set_transient_context(d->infer, NULL);
    int irc = lila_infer_chat(d->infer, &tmp_ctx, rprompt, &rp, &no_cancel, NULL, NULL, &rres);
#ifndef _WIN32
    pthread_mutex_unlock(&d->asi_mu);
#endif

    char act[16] = "continue", cid[48] = {0}, btitle[128] = {0}, bkind[16] = {0};
    if (irc == 0 && rbuf[0]) {
        const char *jb = strchr(rbuf, '{');
        if (jb) {
            (void)json_get_string(jb, "action", act, sizeof(act));
            (void)json_get_string(jb, "chunk_id", cid, sizeof(cid));
            (void)json_get_string(jb, "title", btitle, sizeof(btitle));
            (void)json_get_string(jb, "kind", bkind, sizeof(bkind));
        }
    }
    free(rprompt);
    free(rbuf);

    if (btitle[0]) snprintf(out_title, 128, "%s", btitle);
    if (strcmp(bkind, "task") == 0 || strcmp(bkind, "chat") == 0) snprintf(out_kind, 16, "%s", bkind);

#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    if (strcmp(act, "switch") == 0 && cid[0]) {
        int valid = 0;
        for (int i = 0; i < n_chunks; ++i) {
            if (strcmp(chunks[i].id, cid) == 0) {
                valid = 1;
                if (!btitle[0] && chunks[i].title[0]) snprintf(out_title, 128, "%s", chunks[i].title);
                break;
            }
        }
        if (valid) {
            snprintf(d->active_chunk_id, sizeof(d->active_chunk_id), "%s", cid);
            snprintf(out_chunk_id, 48, "%s", cid);
            daemon_seed_chat_ctx_from_events(d);
        } else {
            snprintf(d->active_chunk_id, sizeof(d->active_chunk_id), "%s", cur_id);
            snprintf(out_chunk_id, 48, "%s", cur_id);
        }
    } else if (strcmp(act, "new") == 0) {
        d->next_chunk_seq++;
        snprintf(d->active_chunk_id, sizeof(d->active_chunk_id), "ctx_%04u", d->next_chunk_seq);
        snprintf(out_chunk_id, 48, "%s", d->active_chunk_id);
        lila_context_init(&d->chat_ctx);
    } else {
        snprintf(d->active_chunk_id, sizeof(d->active_chunk_id), "%s", cur_id);
        snprintf(out_chunk_id, 48, "%s", cur_id);
    }
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
}

static int daemon_text_looks_like_task(const char *t) {
    if (!t || !t[0]) return 0;
    static const char *const verbs[] = {
        "open", "create", "make", "write", "read", "run", "execute", "build", "fix",
        "edit", "delete", "remove", "move", "copy", "search", "find", "list", "show",
        "play", "pause", "stop", "change", "set", "schedule", "remind", "remember",
        "save", "download", "upload", "install", "send", "call", "check", "inspect",
        "analyze", "compare", "explain", "summarize", "translate", "convert",
        "click", "type", "launch", "start", "turn", "increase", "decrease", "focus",
        "switch", "toggle", "record", "scan", "test", "debug", "deploy", "commit",
        "refactor", "update", "add", "append", "patch", "generate", "draft", "review",
        "plan", "verify", "monitor", "watch", "report", "export", "import", "sort",
        "clean", "organize", "rename", "zip", "unzip", "compile", "benchmark",
        NULL
    };
    char low[512];
    size_t i = 0;
    for (; t[i] && i + 1 < sizeof(low); ++i) low[i] = (char)tolower((unsigned char)t[i]);
    low[i] = '\0';
    for (int v = 0; verbs[v]; ++v) {
        const char *p = low;
        size_t vl = strlen(verbs[v]);
        while ((p = strstr(p, verbs[v])) != NULL) {
            int start_ok = (p == low) || !isalnum((unsigned char)p[-1]);
            int end_ok = !isalnum((unsigned char)p[vl]);
            if (start_ok && end_ok) return 1;
            p += vl;
        }
    }
    int words = 0;
    for (const char *p = low; *p; ++p) if (*p == ' ' || *p == '\t' || *p == '\n') words++;
    return words >= 12;
}

static int daemon_commit_extracted_memories_locked(LilaDaemon *d) {
    if (!d || !d->conversations || !d->ember) return 0;
    char ext[8192];
    ext[0] = '\0';
    if (lila_conv_extract_candidates(d->conversations, d->conv_thread, 4, ext, sizeof(ext)) <= 0) return 0;
    int committed = 0;
    const char *p = ext;
    while ((p = strstr(p, "\"text\":\"")) != NULL && committed < 4) {
        p += 8;
        char ctext[512] = {0};
        size_t o = 0;
        while (*p && *p != '"' && o + 1 < sizeof(ctext)) {
            if (*p == '\\' && p[1]) {
                p++;
                if (*p == 'n') ctext[o++] = ' ';
                else ctext[o++] = *p;
                p++;
            } else {
                ctext[o++] = *p++;
            }
        }
        ctext[o] = '\0';
        if (strlen(ctext) < 8) continue;
        /* Skip if an identical or near-identical entry already exists in Ember. */
        EmberQuery eq;
        memset(&eq, 0, sizeof(eq));
        eq.query = ctext;
        eq.limit = 2;
        EmberHit hits[2];
        int nh = lila_ember_recall(d->ember, &eq, hits, 2);
        int dup = 0;
        for (int hi = 0; hi < nh; ++hi) {
            if (strstr(hits[hi].snippet, ctext) != NULL || strcmp(hits[hi].snippet, ctext) == 0) {
                dup = 1;
                break;
            }
        }
        if (dup) continue;
        EmberInput ein;
        memset(&ein, 0, sizeof(ein));
        ein.category = EMBER_CAT_EPISODIC;
        ein.record_type = "extracted";
        ein.memory_kind = "fact";
        ein.source_type = "harness_derived";
        ein.verify = "observed";
        ein.origin = d->conv_thread;
        ein.session_id = d->conv_session;
        ein.tags = "auto_extracted";
        ein.body = ctext;
        ein.confidence = 0.75f;
        char oid[EMBER_ID_CAP] = {0}, oerr[128] = {0};
        if (lila_ember_write(d->ember, &ein, oid, sizeof(oid), oerr, sizeof(oerr)) == 0) {
            committed++;
        }
    }
    return committed;
}

static int run_chat_with_tools_ex(
    LilaDaemon *d,
    const char *user_text,
    const char *image_b64,
    LilaContextWindow *ctx_override,
    volatile int *cancel_override,
    int parallel_worker,
    LilaAsiTokenCallback on_token,
    void *token_ctx,
    ConnIo *sse_io,
    char *out_reply,
    size_t out_cap,
    char *out_tools_json,
    size_t out_tools_cap,
    LilaAsiGenStats *out_stats
) {
    if (!d || !user_text || !out_reply || out_cap < 64) return -1;
    LilaContextWindow *use_ctx = ctx_override ? ctx_override : &d->chat_ctx;
    volatile int *use_cancel = cancel_override ? cancel_override : &d->cancel_flag;
    out_reply[0] = '\0';
    if (out_tools_json && out_tools_cap >= 4) snprintf(out_tools_json, out_tools_cap, "[]");
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));

    char *cap_ctx = (char *)calloc(1, 4096);
    char *round_reply = (char *)calloc(1, 32768);
    char *cur_prompt = (char *)calloc(1, 24576);
    char *exec_out = (char *)calloc(1, 16384);
    char *esc_tmp = (char *)calloc(1, 16384);
    char *sse_frame = (char *)calloc(1, 20480);
    char *prompt_tmp = (char *)calloc(1, 24576);
    char *hist_buf = (char *)calloc(1, 16384);
    LilaTranscript tr;
    lila_transcript_init(&tr);
    LilaInferResult *res = (LilaInferResult *)calloc(1, sizeof(LilaInferResult));
    if (!cap_ctx || !round_reply || !cur_prompt || !exec_out || !esc_tmp || !sse_frame || !prompt_tmp || !hist_buf || !res) {
        free(cap_ctx); free(round_reply); free(cur_prompt);
        free(exec_out); free(esc_tmp); free(sse_frame); free(prompt_tmp); free(hist_buf); free(res);
        lila_transcript_free(&tr);
        return -1;
    }

    char req_thread[48] = {0};
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    snprintf(req_thread, sizeof(req_thread), "%s", d->conv_thread[0] ? d->conv_thread : "main");
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
    int is_task = daemon_text_looks_like_task(user_text);
    int is_local_asi = 0;
    if (d->infer) {
        LilaInferInfo ii;
        memset(&ii, 0, sizeof(ii));
        lila_infer_get_info(d->infer, &ii);
        is_local_asi = (strcmp(ii.provider, "asi") == 0);
    }
    char req_chunk_id[48] = {0}, req_chunk_title[128] = {0}, req_chunk_kind[16] = "chat";
    if (!parallel_worker && use_ctx == &d->chat_ctx && d->conversations) {
        daemon_route_context_chunk(d, req_thread, user_text, is_task,
                                   req_chunk_id, req_chunk_title, req_chunk_kind);
    }
    if (!req_chunk_id[0]) snprintf(req_chunk_id, sizeof(req_chunk_id), "ctx_0001");

    int want_recall = is_task ||
                      ci_has_kw(user_text, "remember") || ci_has_kw(user_text, "earlier") ||
                      ci_has_kw(user_text, "yesterday") || ci_has_kw(user_text, "last time") ||
                      ci_has_kw(user_text, "diary") || ci_has_kw(user_text, "memory");

    prepare_chat_capability_context(d, user_text, cap_ctx, 4096);
    if (d->ember && want_recall) {
        char mem_block[2048];
        mem_block[0] = '\0';
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int ml = lila_ember_ambient_block(d->ember, user_text, 240, mem_block, sizeof(mem_block));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (ml > 0 && mem_block[0]) {
            size_t cl = strlen(cap_ctx);
            if (cl + (size_t)ml + 4 < 4096) snprintf(cap_ctx + cl, 4096 - cl, "\n\n%s", mem_block);
        }
    }
    if (d->conversations && want_recall) {
        char conv_ctx[2048];
        conv_ctx[0] = '\0';
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int cl = lila_conv_related_context(d->conversations, req_thread, user_text, 180, conv_ctx, sizeof(conv_ctx));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (cl > 0 && conv_ctx[0]) {
            size_t cur = strlen(cap_ctx);
            if (cur + (size_t)cl + 4 < 4096) snprintf(cap_ctx + cur, 4096 - cur, "\n\n%s", conv_ctx);
        }
    }
    /* Rebuild the active thread's turns from the persisted event log so the
       model sees history as real user/assistant turns (works across restarts
       for both local ChatML and native provider messages). */
    if (!parallel_worker && use_ctx == &d->chat_ctx && use_ctx->count == 0 && d->conversations) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        daemon_seed_chat_ctx_from_events(d);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
    }
    if (is_task && !is_local_asi) {
        snprintf(cur_prompt, 24576,
                 "%s\n\n[EXECUTION CONTRACT] For tasks requiring tools, first emit a complete structured plan using "
                 "one <tool_call>{\"tool\":\"task_plan\",\"target\":\"<short action>\","
                 "\"content\":\"<observable result>\"}</tool_call> per step (up to 12). "
                 "target is the action/step description; content is a concrete outcome observable in app state, "
                 "UI Automation, a screenshot, API response, receipt or file state. Do not mix plan calls and actions "
                 "in one response. After each step, inspect fresh evidence and call task_verify with target=<one-based step> "
                 "and content='PASS: <specific observed evidence>' or 'FAIL: <what was not observed>'. "
                 "Never mark a step complete from an input/tool acknowledgement alone; never put later actions in the "
                 "same response as task_verify.",
                 user_text);
    } else if (is_local_asi) {
        snprintf(cur_prompt, 24576, "%s", user_text);
    } else {
        snprintf(cur_prompt, 24576,
                 "%s\n\n[CONVERSATION REPLY] This is casual conversation, not a multi-step task. "
                 "Reply directly and concisely to the user's message. Do not emit task_plan or task_verify, "
                 "and do not call a tool unless the user explicitly asked for an action.",
                 user_text);
    }

    size_t tj_len = 0;
    if (out_tools_json && out_tools_cap > 4) {
        out_tools_json[0] = '[';
        out_tools_json[1] = '\0';
        tj_len = 1;
    }

    int final_rc = 0;
    char *dyn_img = NULL;
    int prev_used_vision_act = 0;
    struct {
        char tool[32];
        char target[128];
        char content[128];
    } done_acts[32];
    int done_act_cnt = 0;
    int sb_started = 0;
    char sb_id[32] = {0};
    char *thought_buf = (char *)calloc(1, 8192);
    char run_id[32] = {0};
    ThoughtAccCtx tctx = { sse_io, thought_buf, thought_buf ? 8192 : 0, d };
    if (!parallel_worker) {
        d->last_thought_summary[0] = '\0';
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        d->live_thought[0] = '\0';
        d->steer_buf[0] = '\0';
        d->live_active = 1;
        d->tainted = 0;
        d->live_started_ms = lila_hal_now_ms();
        if (d->conversations) {
            (void)lila_conv_append(d->conversations, req_thread, d->conv_session,
                                   "user", user_text, req_chunk_kind, req_chunk_id, "", req_chunk_title, "active", 0, NULL);
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        append_and_emit_thought(&tctx, "Thinking about your request...\n", 0);
    }
    LilaAgentTask task;
    uint64_t tid = 1;
    if (!parallel_worker) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        tid = ++d->next_task_id;
        if (tid == 0) tid = ++d->next_task_id;
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
    }
    lila_agent_task_init(&task, tid, user_text, LILA_EXEC_PLANNED, lila_hal_now_ms());
    task.require_independent_evidence = 1;
    {
        /* Budgets: defaults 24 rounds / 180 s / unlimited tokens; override via
           LILA_AGENT_MAX_ROUNDS, LILA_AGENT_MAX_TOKENS, LILA_AGENT_MAX_WALL_MS.
           Verified steps adaptively extend the round budget up to hard_max. */
        unsigned br = 24u;
        uint64_t bt = 0u, bw = 180000u;
        const char *er = getenv("LILA_AGENT_MAX_ROUNDS");
        if (er && er[0] && atoi(er) > 0) br = (unsigned)atoi(er);
        const char *et = getenv("LILA_AGENT_MAX_TOKENS");
        if (et && et[0] && strtoull(et, NULL, 10) > 0) bt = strtoull(et, NULL, 10);
        const char *ew = getenv("LILA_AGENT_MAX_WALL_MS");
        if (ew && ew[0] && strtoull(ew, NULL, 10) > 0) bw = strtoull(ew, NULL, 10);
        if (parallel_worker) {
            /* Subagents get a tighter wall-clock ceiling by default. */
            if (!ew || !ew[0]) bw = 120000u;
        }
        lila_agent_task_set_budget(&task, br, bt, bw, lila_hal_now_ms());
    }
    sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
    if (!parallel_worker) {
        snprintf(run_id, sizeof(run_id), "run-%llu", (unsigned long long)tid);
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_harness_set_run_id(&d->harness, run_id);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
    }

    int native_messages = 0;
    if (!parallel_worker && d->infer) {
        LilaInferInfo nii;
        memset(&nii, 0, sizeof(nii));
        lila_infer_get_info(d->infer, &nii);
        if (nii.caps & LILA_INFER_CAP_NATIVE_TOOLS) native_messages = 1;
    }
    if (native_messages && use_ctx) {
        /* Seed the native transcript with the prior turns of this thread so the
           provider receives proper user/assistant history before this turn. */
        for (int i = 0; i < use_ctx->count; ++i) {
            if (use_ctx->turns[i].is_user)
                lila_transcript_append_user(&tr, use_ctx->turns[i].text, LILA_TRUST_OWNER);
            else
                lila_transcript_append_assistant(&tr, use_ctx->turns[i].text, NULL, 0);
        }
    }

    int malformed_retries = 0;
    for (int round = 0; ; ++round) {
        if (task.max_rounds > 0 && (unsigned)round >= task.max_rounds) {
            /* Budget reached: surface a clean escalation rather than falling off the loop. */
            if (out_reply && out_cap && !out_reply[0]) {
                snprintf(out_reply, out_cap, "%s",
                         task.blocked_question[0] ? task.blocked_question :
                         "I reached the step or time limit before confirming the task succeeded. Should I keep trying or take a different approach?");
            }
            break;
        }
        task.round = (unsigned)round;
        if (!parallel_worker && d->chat_paused) {
            int pause_emitted = 0;
            while (d->chat_paused && !*use_cancel && !d->stop_flag) {
                if (!pause_emitted && sse_io) {
                    char pfrm[192];
                    int pfl = snprintf(pfrm, sizeof(pfrm),
                                       "data: {\"type\":\"agent_phase\",\"state\":\"paused\",\"phase\":\"Paused by owner\",\"round\":%u,\"recoveries\":%u}\n\n",
                                       task.round + 1u, task.recovery_attempts);
                    if (pfl > 0) (void)conn_write(sse_io, pfrm, pfl);
                    pause_emitted = 1;
                }
#ifdef _WIN32
                Sleep(100);
#else
                { struct timespec ts = { 0, 100000000L }; nanosleep(&ts, NULL); }
#endif
            }
            if (*use_cancel || d->stop_flag) break;
        }
        if (!parallel_worker && round > 0) {
            char steer[1024];
            if (daemon_take_steer(d, steer, sizeof(steer))) {
                snprintf(cur_prompt, 24576,
                         "[STEERING FROM USER — sent while you were working; adjust immediately]\n%.900s\n\n"
                         "Continue toward the objective using this correction.", steer);
            }
        }
        if (!parallel_worker && lila_transcript_count(&tr) > 0) {
            if (lila_transcript_estimate_tokens(&tr) > 1500) {
                (void)lila_transcript_fold_older(&tr, 14,
                    "Earlier steps summarized to fit the context budget. The objective, working state, and latest tool results are preserved.");
            }
            if (round > 0 && !native_messages) {
                hist_buf[0] = '\0';
                (void)lila_transcript_render_plain(&tr, hist_buf, 16384);
                if (hist_buf[0]) {
                    snprintf(prompt_tmp, 24576,
                             "[CONVERSATION SO FAR — you performed these steps already; do not repeat completed actions]\n"
                             "%s\n\n[YOUR CURRENT INSTRUCTION]\n%.16000s",
                             hist_buf, cur_prompt);
                    snprintf(cur_prompt, 24576, "%s", prompt_tmp);
                }
            }
        }
        round_reply[0] = '\0';
        memset(res, 0, sizeof(*res));
        res->text = round_reply;
        res->text_cap = 32768;

        LilaInferParams ip;
        memset(&ip, 0, sizeof(ip));
        ip.max_new_tokens = 0u;
        if (is_local_asi) {
            const char *mt = getenv("LILA_ASI_MAX_TOKENS");
            int mv = (mt && mt[0]) ? atoi(mt) : 0;
            ip.max_new_tokens = (mv > 0) ? (uint32_t)mv : (is_task ? 6144u : 768u);
            ip.think_budget = is_task ? 4000u : 256u;
        }
        ip.temperature = 0.55f;
        ip.enable_tools = 1;
        ip.parallel_worker = parallel_worker;
        ip.request_id = (task.task_id * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)round + 1u);
        ip.on_stream_action = NULL;
        ip.stream_action_ctx = NULL;
        ip.on_thought = parallel_worker ? NULL : on_thought_stream_cb;
        ip.thought_ctx = &tctx;
        ip.transcript = native_messages ? &tr : NULL;
        ip.prompt_cache = 1;
        ip.cache_key = req_thread;
        uint64_t attached_frame_ms = 0;
        int want_visual = is_task || ci_has_kw(user_text, "screen") || ci_has_kw(user_text, "window") ||
                          ci_has_kw(user_text, "click") || ci_has_kw(user_text, "look") || ci_has_kw(user_text, "see");
        if (!dyn_img && ((round > 0 && prev_used_vision_act) || (round == 0 && want_visual && (!image_b64 || !image_b64[0])))) {
            uint64_t now_f = lila_hal_now_ms();
#ifndef _WIN32
            pthread_mutex_lock(&d->state_mu);
#endif
            if (d->latest_screen_b64 && d->latest_screen_b64[0] &&
                ((round > 0 && d->latest_screen_ms > task.last_action_ms) ||
                 (round == 0 && d->latest_screen_ms > 0 && (now_f - d->latest_screen_ms) < 15000u))) {
                dyn_img = strdup(d->latest_screen_b64);
                attached_frame_ms = d->latest_screen_ms;
            }
#ifndef _WIN32
            pthread_mutex_unlock(&d->state_mu);
#endif
        }
        ip.image_base64 = dyn_img ? dyn_img : ((round == 0 && image_b64 && image_b64[0]) ? image_b64 : NULL);

        uint64_t t_inf0 = lila_hal_now_ms();
        if (!parallel_worker) {
#ifndef _WIN32
            pthread_mutex_lock(&d->asi_mu);
#endif
            *use_cancel = 0;
            lila_infer_set_transient_context(d->infer, (round == 0 && cap_ctx[0]) ? cap_ctx : NULL);
        } else {
            *use_cancel = 0;
        }
        LiveTokenWrap ltw;
        ltw.d = d;
        ltw.cb = on_token;
        ltw.cb_ctx = token_ctx;
        ltw.record = parallel_worker ? 0 : 1;
        int rc = lila_infer_chat(
            d->infer, use_ctx, cur_prompt, &ip, use_cancel,
            live_token_cb, &ltw, res
        );
        if (rc == 0 && round > 0 && prev_used_vision_act && ip.image_base64 != NULL &&
            attached_frame_ms > task.last_action_ms) {
            task.post_act_frame_seen = 1;
            task.last_frame_ms = attached_frame_ms;
            task.last_obs.frame_ms = attached_frame_ms;
            task.last_obs.ok = 1;
            task.last_obs_fresh = 1;
            task.independent_evidence = 1;
            {
                size_t evlen = strlen(task.last_obs.evidence);
                if (evlen + 1 < sizeof(task.last_obs.evidence)) {
                    snprintf(task.last_obs.evidence + evlen,
                             sizeof(task.last_obs.evidence) - evlen,
                             " | fresh_screen_frame_ms=%llu",
                             (unsigned long long)attached_frame_ms);
                }
            }
        }
        if (!parallel_worker) {
            lila_infer_set_transient_context(d->infer, NULL);
        }
        free(dyn_img);
        dyn_img = NULL;
        double infer_elapsed_ms = (double)(lila_hal_now_ms() - t_inf0);
        if (rc == 0 && res->tok_per_sec > 0.0 && !parallel_worker) {
            d->last_tok_per_sec = res->tok_per_sec;
            d->last_prefill_ms  = res->prefill_ms;
        }
        if (!parallel_worker) {
#ifndef _WIN32
            pthread_mutex_unlock(&d->asi_mu);
#endif
        }
        if (!parallel_worker) {
#ifndef _WIN32
            pthread_mutex_lock(&d->state_mu);
#endif
            LilaActionClock6 c6;
            memset(&c6, 0, sizeof(c6));
            snprintf(c6.action, sizeof(c6.action), "turn_infer");
            c6.infer_ms = infer_elapsed_ms;
            c6.ok = (rc == 0) ? 1 : 0;
            lila_harness_record_clock6(&d->harness, &c6);
#ifndef _WIN32
            pthread_mutex_unlock(&d->state_mu);
#endif
        }
        if (out_stats) {
            out_stats->gen_tokens += res->gen_tokens;
            out_stats->decode_ms  += res->decode_ms;
            if (round == 0) out_stats->prefill_ms = res->prefill_ms;
            if (res->tok_per_sec > 0.0) out_stats->tok_per_sec = res->tok_per_sec;
            out_stats->cancelled = res->cancelled;
            out_stats->prefix_reused = res->prefix_reused;
        }
        lila_agent_task_add_tokens(&task, (uint64_t)(res->prompt_tokens + res->gen_tokens));
        if (parallel_worker && tl_subagent_token_budget > 0) {
            tl_subagent_tokens_used += (int)(res->prompt_tokens + res->gen_tokens);
            if (tl_subagent_tokens_used >= tl_subagent_token_budget) {
                if (!round_reply[0] && res->text && res->text[0])
                    snprintf(out_reply, out_cap, "%s", res->text);
                else if (!out_reply[0])
                    snprintf(out_reply, out_cap, "%s", "Token budget exhausted before the subagent finished.");
                append_and_emit_thought(&tctx, "Subagent token budget exhausted.\n", 0);
                break;
            }
        }
        if (task.max_tokens > 0 && task.tokens_used >= task.max_tokens) {
            if (!round_reply[0] && res->text && res->text[0]) snprintf(out_reply, out_cap, "%s", res->text);
            else if (!out_reply[0]) snprintf(out_reply, out_cap, "%s", "Token budget exhausted before the task finished.");
            task.last_failure = LILA_FAIL_BUDGET_EXHAUSTED;
            task.state = LILA_AGENT_BLOCKED;
            append_and_emit_thought(&tctx, "Task token budget exhausted.\n", 0);
            break;
        }
        if (rc != 0) {
            if (!round_reply[0] && res->error[0]) snprintf(out_reply, out_cap, "Inference error: %s", res->error);
            final_rc = rc;
            break;
        }

        if (!parallel_worker) {
            LilaTranscriptCall tcs[LILA_TR_MAX_CALLS];
            int tcn = res->tool_call_count;
            if (tcn < 0) tcn = 0;
            if (tcn > LILA_TR_MAX_CALLS) tcn = LILA_TR_MAX_CALLS;
            memset(tcs, 0, sizeof(tcs));
            for (int ci = 0; ci < tcn; ++ci) {
                const LilaInferToolCall *tc = &res->tool_calls[ci];
                snprintf(tcs[ci].call_id, sizeof(tcs[ci].call_id), "%.47s", tc->call_id);
                snprintf(tcs[ci].tool, sizeof(tcs[ci].tool), "%.63s", tc->tool);
                if (tc->arguments[0] == '{') {
                    /* Keep the model's structured JSON arguments verbatim in the
                       transcript so native tool-call replay matches exactly. */
                    snprintf(tcs[ci].arguments, sizeof(tcs[ci].arguments), "%.4095s", tc->arguments);
                } else {
                    char et[1024] = {0}, ec[2500] = {0};
                    json_escape(tc->target, et, sizeof(et));
                    json_escape(tc->content, ec, sizeof(ec));
                    snprintf(tcs[ci].arguments, sizeof(tcs[ci].arguments),
                             "{\"target\":\"%s\",\"content\":\"%s\"}", et, ec);
                }
            }
            if ((round_reply && round_reply[0]) || tcn > 0) {
                lila_transcript_append_assistant(&tr, round_reply, tcs, tcn);
            }
        }

        if (res->tool_call_count == 0 && res->malformed_tool_call) {
            task.last_failure = LILA_FAIL_INVALID_ARGS;
            task.recovery_attempts++;
            append_and_emit_thought(&tctx, "Intercepted malformed <tool_call> (missing \"tool\" field or unclosed tag); retrying.\n", 0);
            if (malformed_retries < 1 && (task.max_rounds == 0 || (unsigned)(round + 1) < task.max_rounds)) {
                malformed_retries++;
                snprintf(cur_prompt, 24576,
                         "[MALFORMED TOOL CALL] Your previous <tool_call> was missing the required \"tool\" field or closing </tool_call>. "
                         "Emit valid JSON with \"tool\", \"target\", and \"content\", or reply concisely in plain text.");
                continue;
            }
            task.state = LILA_AGENT_FAILED;
            if (!out_reply[0]) {
                snprintf(out_reply, out_cap,
                         "I tried to call a tool but formatted the call incorrectly. Please try again or switch to a larger model.");
            }
            break;
        }

        /* Planning is a separate phase: no actions dispatch in the same
           model batch as a plan, and verification is a single-call boundary. */
        int plan_calls = 0, action_calls = 0, verify_calls = 0, plan_invalid = 0;
        for (int pi = 0; pi < res->tool_call_count; ++pi) {
            const LilaInferToolCall *ptc = &res->tool_calls[pi];
            if (!ptc->tool[0]) continue;
            if (strcmp(ptc->tool, "task_plan") == 0) {
                plan_calls++;
            } else if (strcmp(ptc->tool, "task_verify") == 0) {
                verify_calls++;
            } else {
                action_calls++;
            }
        }
        if (plan_calls > 0 && (action_calls > 0 || verify_calls > 0)) {
            sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
            if (!parallel_worker) transcript_fill_missing_results(&tr, res->tool_calls, res->tool_call_count,
                                                                 "not_executed", "Plan boundary: emit task_plan by itself.");
            snprintf(cur_prompt, 24576,
                     "[PLAN BOUNDARY] No tool was executed. Emit the complete task_plan by itself; do not "
                     "combine task_plan with action calls or task_verify. Retry the plan only.");
            continue;
        }
        if (verify_calls > 0 && (verify_calls != 1 || action_calls > 0)) {
            if (!parallel_worker) transcript_fill_missing_results(&tr, res->tool_calls, res->tool_call_count,
                                                                 "not_executed", "Verification boundary: emit one task_verify alone.");
            snprintf(cur_prompt, 24576,
                     "[VERIFICATION BOUNDARY] No action was executed. Emit exactly one task_verify call by itself; "
                     "do not combine verification with another verification or any later action.");
            continue;
        }
        if (plan_calls > 0 && task.step_count > 0 && task.current_step < task.step_count) {
            const LilaTaskStep *cur = &task.steps[task.current_step];
            sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
            if (!parallel_worker) transcript_fill_missing_results(&tr, res->tool_calls, res->tool_call_count,
                                                                 "not_executed", "Plan already accepted: execute the active step.");
            snprintf(cur_prompt, 24576,
                     "[PLAN ALREADY ACCEPTED — DO NOT CALL task_plan AGAIN] Plan already has %zu steps. "
                     "Execute active step %zu/%zu: %s (Expected outcome: %s). Emit an action tool or task_verify now.",
                     task.step_count, task.current_step + 1, task.step_count,
                     cur->desc, cur->expected_outcome);
            continue;
        }
        if (plan_calls > 0) {
            size_t prev_step_count = task.step_count;
            for (int pi = 0; pi < res->tool_call_count; ++pi) {
                const LilaInferToolCall *ptc = &res->tool_calls[pi];
                if (!ptc->tool[0] || strcmp(ptc->tool, "task_plan") != 0) continue;
                if (!ptc->target[0] || !ptc->content[0] ||
                    lila_agent_task_add_step(&task, ptc->target, ptc->content) != 0) {
                    plan_invalid = 1;
                    break;
                }
            }
            if (plan_invalid) {
                if (prev_step_count < LILA_AGENT_MAX_STEPS) {
                    memset(&task.steps[prev_step_count], 0,
                           sizeof(task.steps[0]) * (LILA_AGENT_MAX_STEPS - prev_step_count));
                }
                task.step_count = prev_step_count;
                if (prev_step_count == 0) task.current_step = 0;
                sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
                if (!parallel_worker) transcript_fill_missing_results(&tr, res->tool_calls, res->tool_call_count,
                                                                     "not_executed", "Invalid plan: no step was accepted.");
                snprintf(cur_prompt, 24576,
                         "[INVALID PLAN] No tool was executed. Supply up to %d non-empty task_plan calls. "
                         "Every step needs a description in target and an observable expected outcome in content.",
                         LILA_AGENT_MAX_STEPS);
                continue;
            }
            if (prev_step_count > 0 && task.step_count > prev_step_count) {
                task.current_step = prev_step_count;
                task.steps[prev_step_count].status = 1;
            }
        }
        /* Adaptive plan gate: the structured plan is preferred, but a model
           that already knows a simple, safe read-only call should not burn a
           round on planning. First action without a plan gets one forced
           task_plan attempt; if the model again emits a non-mutating action
           set (no WRITE/EXEC/UI/DEVICE effects), it proceeds in adaptive mode.
           Mutating actions still require an accepted plan. */
        if (action_calls > 0 && task.step_count == 0) {
            int all_safe_read = 1;
            for (int ai = 0; ai < res->tool_call_count; ++ai) {
                const LilaInferToolCall *atc = &res->tool_calls[ai];
                if (!atc->tool[0] || strcmp(atc->tool, "task_plan") == 0 ||
                    strcmp(atc->tool, "task_verify") == 0) continue;
                const LilaToolSpec *asp = lila_catalog_find(atc->tool);
                if (!asp || (asp->effects & (LILA_EFFECT_WRITE | LILA_EFFECT_EXEC | LILA_EFFECT_UI | LILA_EFFECT_DEVICE)))
                    all_safe_read = 0;
            }
            if (all_safe_read && task.round >= 1u) {
                task.mode = LILA_EXEC_ADAPTIVE;
                task.state = LILA_AGENT_ACTING;
                snprintf(task.phase_label, sizeof(task.phase_label), "Adaptive execution (read-only action)");
                sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
                if (!parallel_worker) transcript_fill_missing_results(&tr, res->tool_calls, res->tool_call_count,
                                                                     "not_executed", "Plan skipped: adaptive read-only execution.");
            } else {
                if (!parallel_worker) transcript_fill_missing_results(&tr, res->tool_calls, res->tool_call_count,
                                                                     "not_executed", "Plan required: emit task_plan only.");
                if (all_safe_read) {
                    snprintf(cur_prompt, 24576,
                             "[PLAN REQUIRED — NO TOOL WAS EXECUTED] This task has no accepted plan yet. "
                             "Either emit task_plan calls only (one per step, with a concrete observable expected outcome; "
                             "limit %d steps), or — if this is a simple read-only lookup — repeat the read tool call alone "
                             "and it will proceed without a plan.",
                             LILA_AGENT_MAX_STEPS);
                } else {
                    snprintf(cur_prompt, 24576,
                             "[PLAN REQUIRED — NO TOOL WAS EXECUTED] This task needs tools that change state but has no accepted plan. "
                             "Emit task_plan calls only, one per step, with a concrete observable expected outcome. "
                             "The limit is %d steps. No mutating actions are allowed until the plan is accepted.",
                             LILA_AGENT_MAX_STEPS);
                }
                continue;
            }
        }
        int plan_only = (plan_calls > 0 && action_calls == 0 && verify_calls == 0 && task.step_count > 0);

        if (res->tool_call_count <= 0 || *use_cancel) {
            if (!*use_cancel) {
                if (!parallel_worker) {
                    char steer[1024];
                    if (daemon_take_steer(d, steer, sizeof(steer))) {
                        snprintf(cur_prompt, 24576,
                                 "[STEERING FROM USER — sent while you were working]\n%.900s\n\n"
                                 "Apply this correction and continue the task; do not finish yet unless it is satisfied.",
                                 steer);
                        continue;
                    }
                }
                int needs_verify = 0;
                int can_done = lila_agent_task_can_claim_done(&task, round_reply, &needs_verify);
                if (!can_done && needs_verify) {
                    prev_used_vision_act = 1;
                    lila_agent_task_build_directive(&task, LILA_DECIDE_VERIFY, "", cur_prompt, 24576);
                    sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
                    continue;
                }
                sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
                if (!can_done) {
                    if (task.state == LILA_AGENT_PENDING_APPROVAL && round_reply[0]) {
                        snprintf(out_reply, out_cap, "%s", round_reply);
                    } else {
                        snprintf(out_reply, out_cap, "%s",
                                 task.blocked_question[0] ? task.blocked_question :
                                 (task.state == LILA_AGENT_PENDING_APPROVAL
                                  ? "Waiting for your approval before continuing."
                                  : "I could not verify that the task succeeded (the last step failed or lacked fresh confirmation)."));
                    }
                    break;
                }
            }
            snprintf(out_reply, out_cap, "%s", round_reply);
            break;
        }

        char combined_results[12288];
        size_t cr_len = 0;
        combined_results[0] = '\0';
        int had_error = 0;
        int had_real_error = 0;
        int has_pending_approval = 0;
        LilaFailureKind round_failure = LILA_FAIL_NONE;
        int used_vision_act = 0;
        int used_os_mutating_act = 0;

        int ask_user_break = 0;
        int task_verify_break = 0;
        for (int ti = 0; ti < res->tool_call_count; ++ti) {
            const LilaInferToolCall *tc = &res->tool_calls[ti];
            if (!tc->tool[0]) continue;
            if (strcmp(tc->tool, "task_plan") == 0) {
                if (!parallel_worker)
                    lila_transcript_append_tool_result(&tr, tc->call_id, tc->tool,
                                                       plan_invalid ? "error" : "ok",
                                                       plan_invalid ? "invalid plan step" : "plan accepted",
                                                       "", 0, LILA_TRUST_TOOL);
                continue;
            }
            if (strcmp(tc->tool, "task_verify") == 0) {
                int step_no = atoi(tc->target);
                const char *claim = tc->content;
                int passed = 0;
                if (starts_with_ci(claim, "PASS:")) {
                    passed = 1;
                    claim += 5;
                } else if (starts_with_ci(claim, "FAIL:")) {
                    claim += 5;
                } else {
                    claim = "";
                }
                while (*claim == ' ' || *claim == '\t' || *claim == '\r' || *claim == '\n') claim++;
                int vrc = (step_no > 0)
                    ? lila_agent_task_verify_step(&task, (size_t)(step_no - 1), passed, claim)
                    : -1;
                char eclaim[512] = {0}, eexpected[512] = {0};
                if (step_no > 0 && (size_t)(step_no - 1) < task.step_count) {
                    json_escape(task.steps[step_no - 1].verification_evidence, eclaim, sizeof(eclaim));
                    json_escape(task.steps[step_no - 1].expected_outcome, eexpected, sizeof(eexpected));
                }
                const char *reason = (vrc == -2) ? "fresh_post_action_observation_required"
                                    : (vrc == -3) ? "independent_evidence_required"
                                    : (vrc == -4) ? "declared_postcondition_not_observed"
                                    : (vrc == 0) ? "expected_outcome_not_observed"
                                    : (vrc < 0) ? "invalid_step_or_missing_evidence" : "";
                if (vrc == 1) {
                    lila_agent_task_note_progress(&task, lila_hal_now_ms());
                    snprintf(exec_out, 16384,
                             "{\"ok\":true,\"verified\":true,\"step\":%d,\"expected\":\"%s\",\"evidence\":\"%s\"}",
                             step_no, eexpected, eclaim);
                } else {
                    snprintf(exec_out, 16384,
                             "{\"ok\":false,\"verified\":false,\"step\":%d,\"error\":\"%s\"}",
                             step_no, reason);
                    had_error = 1;
                    had_real_error = 1;
                    round_failure = LILA_FAIL_UNEXPECTED_STATE;
                }
                {
                    int cn = snprintf(combined_results + cr_len, sizeof(combined_results) - cr_len,
                                      "<tool_result tool=\"task_verify\" target=\"%d\" status=\"%s\">%.450s</tool_result>\n",
                                      step_no, (vrc == 1) ? "verified" : "not_verified", exec_out);
                    if (cn > 0) cr_len += (size_t)cn;
                }
                if (!parallel_worker)
                    lila_transcript_append_tool_result(&tr, tc->call_id, tc->tool,
                                                       (vrc == 1) ? "ok" : "error",
                                                       exec_out, "", 0, LILA_TRUST_TOOL);
                task_verify_break = 1;
                break;
            }
            int is_dedup_once = (strcmp(tc->tool, "host_open") == 0 ||
                                 strcmp(tc->tool, "ui_control") == 0 ||
                                 strcmp(tc->tool, "artifact_create") == 0 ||
                                 strcmp(tc->tool, "subagent_spawn") == 0);
            uint64_t exp_id = tc->call_id[0]
                ? fnv1a_call_id(tc->call_id)
                : (is_dedup_once ? fnv1a_action_id(ti, tc->tool, tc->target, tc->content) : 0u);
            if (lila_agent_task_begin_action(&task, tc->tool, tc->target, tc->content, exp_id) == 0) {
                if (cr_len + 256 < sizeof(combined_results)) {
                    int cn = snprintf(combined_results + cr_len, sizeof(combined_results) - cr_len,
                                      "<tool_result tool=\"%.31s\" target=\"%.127s\" status=\"duplicate_suppressed\">"
                                      "This provider tool-call ID was already dispatched in this task; it was not executed again. "
                                      "Inspect the latest state and continue without replaying this call.</tool_result>\n",
                                      tc->tool, tc->target);
                    if (cn > 0) cr_len += (size_t)cn;
                }
                if (!parallel_worker)
                    lila_transcript_append_tool_result(&tr, tc->call_id, tc->tool, "duplicate_suppressed",
                                                       "This provider tool-call ID was already dispatched in this task; it was not executed again.",
                                                       "", 0, LILA_TRUST_TOOL);
                continue;
            }
            sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
            {
                char act_line[320];
                snprintf(act_line, sizeof(act_line), "\n• %s%s%s\n", tc->tool,
                         tc->target[0] ? " " : "", tc->target);
                append_and_emit_thought(&tctx, act_line, strlen(act_line));
            }
            if (strcmp(tc->tool, "screen_observe") == 0 ||
                strcmp(tc->tool, "device_act") == 0 ||
                strcmp(tc->tool, "host_control") == 0 ||
                strcmp(tc->tool, "host_open") == 0 ||
                strcmp(tc->tool, "ui_tree") == 0) {
                used_vision_act = 1;
            }
            if (strcmp(tc->tool, "device_act") == 0 ||
                strcmp(tc->tool, "host_control") == 0 ||
                strcmp(tc->tool, "host_open") == 0) {
                used_os_mutating_act = 1;
            }

            exec_out[0] = '\0';
            char inv_id[40] = {0};
            int hrc = -1;
            int gate_blocked = 0;
            {
                const LilaToolSpec *gspec = lila_catalog_find(tc->tool);
                int profile_observe = (strcmp(d->harness_profile, "observe") == 0);
                int profile_delegated = (strcmp(d->harness_profile, "delegated") == 0);
                int role_blocked = 0;
                if (tl_subagent_depth > 0 && tl_subagent_role[0] && gspec) {
                    int mut = (gspec->effects & (LILA_EFFECT_WRITE | LILA_EFFECT_EXEC | LILA_EFFECT_UI | LILA_EFFECT_DEVICE));
                    if (strcmp(tl_subagent_role, "engineering") == 0) {
                        if (gspec->effects & (LILA_EFFECT_UI | LILA_EFFECT_DEVICE)) role_blocked = 1;
                    } else if (mut) {
                        role_blocked = 1;
                    }
                }
                if (gspec && gspec->default_mode == LILA_POLICY_DISABLED) {
                    hrc = -3;
                    snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"denied_by_policy\"}");
                    gate_blocked = 1;
                } else if (strcmp(d->exec_mode, "background") == 0 &&
                           (strcmp(tc->tool, "device_act") == 0 ||
                            strcmp(tc->tool, "host_control") == 0 ||
                            strcmp(tc->tool, "host_open") == 0)) {
                    hrc = -3;
                    snprintf(exec_out, 16384,
                             "{\"ok\":false,\"error\":\"background_mode_no_ui_hijack\","
                             "\"hint\":\"Switch /agent/mode to foreground for desktop UI control, "
                             "or use file_*/sandbox_*/web_*/subagent_* in background mode.\"}");
                    gate_blocked = 1;
                } else if (role_blocked) {
                    hrc = -3;
                    snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"role_not_permitted\",\"role\":\"%s\",\"tool\":\"%s\"}",
                             tl_subagent_role, tc->tool);
                    gate_blocked = 1;
                } else if (profile_observe && gspec &&
                           (gspec->effects & (LILA_EFFECT_WRITE | LILA_EFFECT_EXEC | LILA_EFFECT_NET | LILA_EFFECT_UI | LILA_EFFECT_DEVICE))) {
                    hrc = -3;
                    snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"denied_by_profile_observe\"}");
                    gate_blocked = 1;
                } else if (gspec && !profile_delegated &&
                           (daemon_tool_is_inline_approval(tc->tool) ||
                            strcmp(tc->tool, "ui_control") == 0 || strcmp(tc->tool, "device_sense") == 0) &&
                           (gspec->default_mode == LILA_POLICY_APPROVAL ||
                            (d->tainted && (gspec->effects & (LILA_EFFECT_UI | LILA_EFFECT_EXEC | LILA_EFFECT_DEVICE))))) {
                    uint64_t gkey = (strcmp(tc->tool, "device_act") == 0 || strcmp(tc->tool, "host_control") == 0)
                                    ? fnv1a_call_id(tc->tool)
                                    : fnv1a_action_id(0, tc->tool, tc->target, tc->content);
                    int tok_ok = 0;
                    if (!(d->tainted && (gspec->effects & (LILA_EFFECT_UI | LILA_EFFECT_EXEC | LILA_EFFECT_DEVICE)))) {
                        char principal[LILA_TOKEN_PRINCIPAL_CAP];
                        if (tl_subagent_depth > 0 && tl_subagent_role[0])
                            snprintf(principal, sizeof(principal), "subagent:%.20s", tl_subagent_role);
                        else
                            snprintf(principal, sizeof(principal), "owner");
#ifndef _WIN32
                        pthread_mutex_lock(&d->state_mu);
#endif
                        tok_ok = lila_tokens_check_and_consume_for(&d->tokens, principal,
                                                                   tc->tool, tc->target, lila_hal_now_ms(), NULL);
#ifndef _WIN32
                        pthread_mutex_unlock(&d->state_mu);
#endif
                    }
                    if (!tok_ok && !daemon_grant_check(d, gkey)) {
                        char ginv[40] = {0};
#ifndef _WIN32
                        pthread_mutex_lock(&d->state_mu);
#endif
                        int qrc = lila_harness_request_approval(&d->harness, tc->tool, tc->target, tc->content, ginv);
#ifndef _WIN32
                        pthread_mutex_unlock(&d->state_mu);
#endif
                        if (qrc != 0) {
                            hrc = -4;
                            snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"approval_queue_full\"}");
                            gate_blocked = 1;
                        } else if (!sse_io) {
                            hrc = 1;
                            snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"approval_required\",\"invocation_id\":\"%s\"}", ginv);
                            gate_blocked = 1;
                        } else {
                            {
                                char etool[128], etarg[512], af[1024];
                                json_escape(tc->tool, etool, sizeof(etool));
                                json_escape(tc->target, etarg, sizeof(etarg));
                                int alen = snprintf(af, sizeof(af),
                                    "data: {\"type\":\"approval\",\"invocation_id\":\"%s\",\"tool\":\"%s\",\"target\":\"%s\"}\n\n",
                                    ginv, etool, etarg);
                                if (alen > 0) (void)conn_write(sse_io, af, alen);
                            }
                            char wmsg[256];
                            snprintf(wmsg, sizeof(wmsg), "\nWaiting for owner approval: %.60s %.160s\n", tc->tool, tc->target);
                            append_and_emit_thought(&tctx, wmsg, strlen(wmsg));
                            int wrc = daemon_wait_approval(d, ginv, use_cancel);
                            if (wrc == 1) {
                                daemon_grant_add(d, gkey);
                                {
                                    char tid_new[32] = {0};
                                    int wild = (strcmp(tc->tool, "device_act") == 0 || strcmp(tc->tool, "host_control") == 0);
#ifndef _WIN32
                                    pthread_mutex_lock(&d->state_mu);
#endif
                                    char gprincipal[LILA_TOKEN_PRINCIPAL_CAP];
                                    if (tl_subagent_depth > 0 && tl_subagent_role[0])
                                        snprintf(gprincipal, sizeof(gprincipal), "subagent:%.20s", tl_subagent_role);
                                    else
                                        snprintf(gprincipal, sizeof(gprincipal), "owner");
                                    lila_tokens_issue_for(&d->tokens, gprincipal, tc->tool,
                                                          wild ? "*" : tc->target, "approved_grant",
                                                          300000ULL, 0, lila_hal_now_ms(), tid_new);
                                    (void)lila_tokens_save(&d->tokens, d->tokens_path);
#ifndef _WIN32
                                    pthread_mutex_unlock(&d->state_mu);
#endif
                                }
                                append_and_emit_thought(&tctx, "Approved by owner (grant valid 5 min for this action).\n", 0);
                            } else {
                                hrc = -3;
                                snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"%s\"}",
                                         wrc == -1 ? "approval_rejected" : "approval_timeout");
                                gate_blocked = 1;
                                append_and_emit_thought(&tctx, wrc == -1 ? "Owner rejected the action.\n" : "Approval timed out.\n", 0);
                            }
                        }
                    }
                }
            }
            int is_once_act = (strcmp(tc->tool, "host_open") == 0 ||
                               strcmp(tc->tool, "host_control") == 0 ||
                               strcmp(tc->tool, "ui_control") == 0 ||
                               strcmp(tc->tool, "artifact_create") == 0 ||
                               strcmp(tc->tool, "subagent_spawn") == 0);
            int already_done = 0;
            if (is_once_act) {
                for (int di = 0; di < done_act_cnt; ++di) {
                    if (strcmp(done_acts[di].tool, tc->tool) == 0 &&
                        strncmp(done_acts[di].target, tc->target, 127) == 0 &&
                        strncmp(done_acts[di].content, tc->content, 127) == 0) {
                        already_done = 1;
                        break;
                    }
                }
            }
            int ui_verify_tool = (!strcmp(tc->tool, "device_act") || !strcmp(tc->tool, "host_control") ||
                                  !strcmp(tc->tool, "host_open"));
            LilaUiFrame ui_before;
            memset(&ui_before, 0, sizeof(ui_before));
            int ui_has_before = 0;
            uint64_t ui_start_seq = 0;
            if (ui_verify_tool) {
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                ui_has_before = lila_ui_frame_latest_copy(&d->uiframe, "local", &ui_before);
                ui_start_seq = lila_ui_frame_current_seq(&d->uiframe);
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
            }
            char tool_handle[48] = {0};
            int tool_truncated = 0;
            if (gate_blocked) {
                /* Policy gate already produced the result. */
            } else if (already_done) {
                snprintf(exec_out, 16384, "{\"ok\":true,\"already_executed\":true,\"note\":\"Already succeeded — do not repeat.\"}");
                hrc = 0;
            } else {
                if (!thought_buf[0]) {
                    char tstep[160];
                    snprintf(tstep, sizeof(tstep), "Running %s(%s)...",
                             tc->tool, tc->target[0] ? tc->target : "-");
                    append_and_emit_thought(&tctx, tstep, strlen(tstep));
                }
                int is_sb_tool = (strcmp(tc->tool, "sandbox_write") == 0 ||
                                  strcmp(tc->tool, "sandbox_run") == 0 ||
                                  strcmp(tc->tool, "skill_author") == 0);
                if (is_sb_tool) {
#ifndef _WIN32
                    pthread_mutex_lock(&d->state_mu);
#endif
                    if (!sb_started) {
                        lila_harness_sandbox_begin(&d->harness, sb_id, sizeof(sb_id));
                        sb_started = 1;
                    }
                    char sbox_msg[192];
                    snprintf(sbox_msg, sizeof(sbox_msg), "Running in isolated sandbox (%s): %s %.80s",
                             sb_id[0] ? sb_id : "sb", tc->tool, tc->target);
                    (void)emit_event_and_wake(d, "ui_control", "toast", sbox_msg);
#ifndef _WIN32
                    pthread_mutex_unlock(&d->state_mu);
#endif
                }

                /* Single Tool ABI gate: every model-issued call passes the
                   registry (lookup, policy, approval, schema validation,
                   output cap, handler, verifier). The daemon's gate above
                   owns profile/role/token/grant/OIA decisions; harness-owned
                   approval tools enforce OIA inside their handler. */
                const LilaToolSpec *rspec = lila_registry_find(&d->registry, tc->tool);
                char *call_args = (char *)calloc(1, 49152);
                LilaDispatchResult dr;
                memset(&dr, 0, sizeof(dr));
                if (!call_args) {
                    snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"out_of_memory\"}");
                    hrc = -1;
                } else {
                    if (rspec) daemon_build_call_args(tc, rspec, call_args, 49152);
                    else snprintf(call_args, 49152, "{}");
                    int profile_delegated = (strcmp(d->harness_profile, "delegated") == 0);
                    int approved = 1;
                    if (rspec && rspec->default_mode == LILA_POLICY_APPROVAL) {
                        approved = 0;
                        if (profile_delegated) approved = 1;
                        else if (daemon_tool_is_inline_approval(tc->tool) ||
                                 strcmp(tc->tool, "ui_control") == 0 ||
                                 strcmp(tc->tool, "device_sense") == 0) approved = 1;
                        else if (strcmp(tc->tool, "file_write") == 0 || strcmp(tc->tool, "file_edit") == 0 ||
                                 strcmp(tc->tool, "bash") == 0)
                            approved = 1; /* harness handler enforces OIA approval */
                    }
                    DaemonToolExec ex;
                    memset(&ex, 0, sizeof(ex));
                    ex.d = d;
                    ex.tc = tc;
                    ex.sse_io = sse_io;
                    ex.use_cancel = use_cancel;
                    ex.parallel_worker = parallel_worker;
                    ex.out_reply = out_reply;
                    ex.out_reply_cap = out_cap;
                    ex.tctx = &tctx;
                    ex.dyn_img = dyn_img;
                    LilaToolHandlerCtx hctx;
                    hctx.harness = &d->harness;
                    hctx.trace = (void (*)(void *, const char *, const char *, int, int, uint64_t))lila_harness_trace_native;
                    int use_native = (lila_registry_bound_handler(&d->registry, tc->tool) != NULL);
                    int drc = lila_registry_dispatch_with(&d->registry, tc->tool, call_args, approved,
                                                          use_native ? NULL : daemon_registry_handler,
                                                          use_native ? (void *)&hctx : (void *)&ex,
                                                          exec_out, 16384, &dr);
                    if (use_native && drc == 0 && dr.rc == 0) {
                        ex.full_output_len = (int)strlen(exec_out);
                        if (ex.full_output_len > 0 && (size_t)ex.full_output_len < sizeof(ex.full_output)) {
                            memcpy(ex.full_output, exec_out, (size_t)ex.full_output_len + 1);
                        }
                    }
                    dyn_img = ex.dyn_img;
                    ask_user_break = ex.ask_user_break;
                    if (ex.inv_id[0]) snprintf(inv_id, sizeof(inv_id), "%s", ex.inv_id);
                    if (drc == 0 && dr.rc == 0) hrc = 0;
                    else if (strcmp(dr.status, "approval_required") == 0) hrc = 1;
                    else if (strncmp(dr.status, "denied", 6) == 0) hrc = -3;
                    else if (strcmp(dr.status, "invalid_args") == 0 || strcmp(dr.status, "unimplemented") == 0) hrc = -1;
                    else hrc = dr.rc != 0 ? dr.rc : (drc != 0 ? drc : -1);
                    tool_truncated = dr.truncated;
                    /* Content-addressed result handle for large/capped output. */
                    if (!parallel_worker && (dr.truncated || ex.full_output_len > 2048)) {
                        daemon_store_result(d, ex.full_output, ex.full_output_len, tool_handle);
                    }
                    free(call_args);
                }
            }
            const char *st_label = (hrc == 0) ? "ok" : (hrc == 1 ? "approval_pending" : (hrc == -3 ? "denied" : "error"));
            const char *ui_verdict = NULL;
            char ui_ev[160] = "";
            if (ui_verify_tool && hrc == 0 && ui_has_before) {
                LilaUiFrame ui_after;
                memset(&ui_after, 0, sizeof(ui_after));
                int got = 0;
                for (int w = 0; w < 12 && !got; ++w) {
#ifndef _WIN32
                    pthread_mutex_lock(&d->state_mu);
#endif
                    got = lila_ui_frame_fresh_after(&d->uiframe, "local", ui_start_seq, &ui_after);
#ifndef _WIN32
                    pthread_mutex_unlock(&d->state_mu);
#endif
                    if (got || (use_cancel && *use_cancel)) break;
#ifdef _WIN32
                    Sleep(100);
#else
                    { struct timespec ts = { 0, 100000000L }; nanosleep(&ts, NULL); }
#endif
                }
                char uev[256] = {0};
                int uv = got ? lila_ui_verify_mutation(&ui_before, &ui_after, uev, sizeof(uev)) : 0;
                int unsafe_rep = cua_is_unsafe_to_repeat(tc->tool, tc->target, tc->content);
                if (uv == 1) {
                    task.independent_evidence = 1;
                    ui_verdict = "verified";
                    snprintf(ui_ev, sizeof(ui_ev), "%.120s", uev);
                    char umsg[360];
                    snprintf(umsg, sizeof(umsg), "\nUI verification: %s\n", uev);
                    append_and_emit_thought(&tctx, umsg, strlen(umsg));
                } else if (uv == -1) {
                    round_failure = LILA_FAIL_NO_SCREEN_CHANGE;
                    had_error = 1;
                    ui_verdict = "contradicted";
                    snprintf(ui_ev, sizeof(ui_ev), "%.120s", uev);
                    char umsg[360];
                    snprintf(umsg, sizeof(umsg), "\nUI verification CONTRADICTED: %s\n", uev);
                    append_and_emit_thought(&tctx, umsg, strlen(umsg));
                } else {
                    ui_verdict = "unverified";
                    snprintf(ui_ev, sizeof(ui_ev), "no fresh post-action frame");
                    append_and_emit_thought(&tctx, "\nUI verification: unverified (no fresh post-action frame yet)\n", 0);
                }
                if (unsafe_rep && uv <= 0 && strlen(exec_out) + 80 < 65536) {
                    strcat(exec_out, "\nUNSAFE_TO_REPEAT: verify state manually before retrying.");
                }
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                daemon_record_cua_trace_locked(d,
                    uv == 1 ? "VERIFIED" : (uv == -1 ? "CONTRADICTED" : "UNVERIFIED"),
                    tc->tool, tc->target, unsafe_rep, &ui_before, got ? &ui_after : NULL, ui_ev);
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
            } else if (ui_verify_tool) {
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                daemon_record_cua_trace_locked(d, hrc == 0 ? "UNVERIFIED" : "FAILED",
                    tc->tool, tc->target, cua_is_unsafe_to_repeat(tc->tool, tc->target, tc->content),
                    ui_has_before ? &ui_before : NULL, NULL, exec_out);
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
            }
            if (!parallel_worker) {
                int untrusted_out = (strcmp(tc->tool, "web_search") == 0 ||
                                     strcmp(tc->tool, "web_fetch") == 0 ||
                                     strcmp(tc->tool, "ui_tree") == 0 ||
                                     strcmp(tc->tool, "screen_observe") == 0 ||
                                     strcmp(tc->tool, "host_files") == 0);
                lila_transcript_append_tool_result(&tr, tc->call_id, tc->tool, st_label,
                                                   exec_out[0] ? exec_out : "{}", tool_handle, tool_truncated,
                                                   untrusted_out ? LILA_TRUST_UNTRUSTED : LILA_TRUST_TOOL);
                if (d->conversations) {
                    (void)lila_conv_append(d->conversations, d->conv_thread, d->conv_session,
                                           "tool", exec_out[0] ? exec_out : "{}", "", "",
                                           tc->tool, tc->target, st_label, 0, NULL);
                }
                if (untrusted_out) d->tainted = 1;
                if (hrc == 0 && !strstr(exec_out, "\"ok\":false")) {
                    if (strcmp(tc->tool, "file_read") == 0 || strcmp(tc->tool, "file_list") == 0 ||
                        strcmp(tc->tool, "file_search") == 0 || strcmp(tc->tool, "sentinel_triage") == 0 ||
                        strcmp(tc->tool, "web_search") == 0 || strcmp(tc->tool, "web_fetch") == 0 ||
                        strcmp(tc->tool, "screen_observe") == 0 || strcmp(tc->tool, "ui_tree") == 0 ||
                        strcmp(tc->tool, "devices_inspect") == 0 || strcmp(tc->tool, "memory_recall") == 0 ||
                        strcmp(tc->tool, "harness_diagnose") == 0 || strcmp(tc->tool, "mcp_list_tools") == 0 ||
                        strcmp(tc->tool, "harness_observe") == 0 || strcmp(tc->tool, "trajectory_replay") == 0 ||
                        strcmp(tc->tool, "mcp_call") == 0 || strcmp(tc->tool, "file_write") == 0 ||
                        strcmp(tc->tool, "file_edit") == 0) {
                        task.independent_evidence = 1;
                    }
                }
                const char *lv = "unverified";
                const char *ls = "harness";
                char lev[192] = "";
                if (hrc == 0 && !strstr(exec_out, "\"ok\":false")) {
                    if (strcmp(tc->tool, "file_write") == 0 || strcmp(tc->tool, "file_edit") == 0) {
                        lv = "verified"; ls = "readback"; snprintf(lev, sizeof(lev), "read-back content verified");
                    } else if (strcmp(tc->tool, "file_read") == 0 || strcmp(tc->tool, "file_list") == 0 ||
                               strcmp(tc->tool, "file_search") == 0 || strcmp(tc->tool, "sentinel_triage") == 0 ||
                               strcmp(tc->tool, "devices_inspect") == 0 || strcmp(tc->tool, "ui_tree") == 0 ||
                               strcmp(tc->tool, "screen_observe") == 0 || strcmp(tc->tool, "web_search") == 0 ||
                               strcmp(tc->tool, "web_fetch") == 0 || strcmp(tc->tool, "memory_recall") == 0 ||
                               strcmp(tc->tool, "harness_diagnose") == 0 || strcmp(tc->tool, "mcp_list_tools") == 0 ||
                               strcmp(tc->tool, "harness_observe") == 0 || strcmp(tc->tool, "trajectory_replay") == 0 ||
                               strcmp(tc->tool, "mcp_call") == 0) {
                        lv = "verified"; ls = "observation"; snprintf(lev, sizeof(lev), "direct tool observation");
                    } else if (ui_verdict) {
                        lv = ui_verdict; ls = "frame"; snprintf(lev, sizeof(lev), "%s", ui_ev);
                    } else if (strcmp(tc->tool, "sandbox_run") == 0 || strcmp(tc->tool, "bash") == 0) {
                        snprintf(lev, sizeof(lev), "exit code is a fact, not proof");
                    }
                } else if (hrc == -3) {
                    ls = "policy"; snprintf(lev, sizeof(lev), "denied or approval rejected");
                }
                if (run_id[0] && d->ledger_path[0]) {
#ifndef _WIN32
                    pthread_mutex_lock(&d->state_mu);
#endif
                    (void)lila_ledger_append_file(&d->ledger, d->ledger_path, run_id,
                                                  (unsigned)(task.current_step + 1), tc->tool, lv, ls, lev,
                                                  lila_hal_now_ms());
#ifndef _WIN32
                    pthread_mutex_unlock(&d->state_mu);
#endif
                }
            }
            int step_ok = (hrc == 0 && !strstr(exec_out, "\"ok\":false")) ? 1 : 0;
            if (step_ok && is_once_act && !already_done && done_act_cnt < 32) {
                snprintf(done_acts[done_act_cnt].tool, 32, "%.31s", tc->tool);
                snprintf(done_acts[done_act_cnt].target, 128, "%.127s", tc->target);
                snprintf(done_acts[done_act_cnt].content, 128, "%.127s", tc->content);
                done_act_cnt++;
            }
            if (hrc == 1) has_pending_approval = 1;
            if (!step_ok) {
                had_error = 1;
                if (hrc != 1) {
                    had_real_error = 1;
                    LilaFailureKind tfk = lila_agent_task_classify_result(exec_out, hrc);
                    if (tfk != LILA_FAIL_NONE) round_failure = tfk;
                }
            } else if (used_os_mutating_act && round_failure == LILA_FAIL_NONE) {
                LilaFailureKind tfk = lila_agent_task_classify_result(exec_out, 0);
                if (tfk != LILA_FAIL_NONE) round_failure = tfk;
            }
#ifndef _WIN32
            pthread_mutex_lock(&d->state_mu);
#endif
            if (d->change_count >= 16) {
                memmove(&d->changes[0], &d->changes[1], sizeof(d->changes[0]) * 15);
                d->change_count = 15;
            }
            {
                int idx = d->change_count++;
                memset(&d->changes[idx], 0, sizeof(d->changes[idx]));
                d->changes[idx].seq = ++d->next_change_seq;
                snprintf(d->changes[idx].tool, sizeof(d->changes[idx].tool), "%.31s", tc->tool);
                snprintf(d->changes[idx].target, sizeof(d->changes[idx].target), "%.127s", tc->target);
                snprintf(d->changes[idx].before_state, sizeof(d->changes[idx].before_state),
                         "round=%d live=%d skills=%d", round, d->act.live_mode, d->skills.count);
                snprintf(d->changes[idx].after_state, sizeof(d->changes[idx].after_state),
                         "%s: %.150s", st_label, exec_out);
                d->changes[idx].ok = step_ok;
            }
#ifndef _WIN32
            pthread_mutex_unlock(&d->state_mu);
#endif
            if (hrc == 1 && !exec_out[0]) {
                snprintf(exec_out, 16384, "Approval required (%s). Waiting for owner decision.", inv_id);
            }

            if (out_tools_json && out_tools_cap > tj_len + 64) {
                char etool[128], etarg[512], eout[4096];
                json_escape(tc->tool, etool, sizeof(etool));
                json_escape(tc->target, etarg, sizeof(etarg));
                json_escape(exec_out, eout, sizeof(eout));
                size_t avail = out_tools_cap - tj_len - 2; /* reserve "]\0" */
                int n = snprintf(out_tools_json + tj_len, avail,
                                 "%s{\"tool\":\"%s\",\"target\":\"%s\",\"status\":\"%s\","
                                 "\"truncated\":%s,\"handle\":\"%s\",\"output\":\"%s\"}",
                                 (tj_len > 1) ? "," : "", etool, etarg, st_label,
                                 tool_truncated ? "true" : "false", tool_handle, eout);
                if (n > 0 && (size_t)n < avail) {
                    tj_len += (size_t)n;
                } else {
                    out_tools_json[tj_len] = '\0';
                }
            }

            if (sse_io) {
                char etool[128], etarg[512];
                json_escape(tc->tool, etool, sizeof(etool));
                json_escape(tc->target, etarg, sizeof(etarg));
                json_escape(exec_out, esc_tmp, 16384);
                int flen = snprintf(sse_frame, 20480,
                    "data: {\"type\":\"tool_event\",\"tool\":\"%s\",\"target\":\"%s\",\"status\":\"%s\",\"output\":\"%s\"}\n\n",
                    etool, etarg, st_label, esc_tmp);
                if (flen > 0) (void)conn_write(sse_io, sse_frame, flen);

                if (hrc == 1 && inv_id[0]) {
                    int aplen = snprintf(sse_frame, 20480,
                        "data: {\"type\":\"approval\",\"invocation_id\":\"%s\",\"tool\":\"%s\",\"target\":\"%s\"}\n\n",
                        inv_id, etool, etarg);
                    if (aplen > 0) (void)conn_write(sse_io, sse_frame, aplen);
                }

                if (strcmp(tc->tool, "artifact_create") == 0 && hrc == 0) {
                    char aname[256] = {0}, apath[512] = {0}, awin[512] = {0};
                    (void)json_get_string(exec_out, "name", aname, sizeof(aname));
                    (void)json_get_string(exec_out, "path", apath, sizeof(apath));
                    (void)json_get_string(exec_out, "win_path", awin, sizeof(awin));
                    char en[512], ep[1024], ew[1024];
                    json_escape(aname, en, sizeof(en));
                    json_escape(apath, ep, sizeof(ep));
                    json_escape(awin, ew, sizeof(ew));
                    int alen = snprintf(sse_frame, 20480,
                        "data: {\"type\":\"artifact\",\"name\":\"%s\",\"path\":\"%s\",\"win_path\":\"%s\"}\n\n",
                        en, ep, ew);
                    if (alen > 0) (void)conn_write(sse_io, sse_frame, alen);
                }
            }

            if (cr_len + 256 < sizeof(combined_results)) {
                int cn = snprintf(combined_results + cr_len, sizeof(combined_results) - cr_len,
                                  "<tool_result tool=\"%s\" target=\"%s\" status=\"%s\">\n%.2400s\n</tool_result>\n",
                                  tc->tool, tc->target, st_label, exec_out);
                if (cn > 0) cr_len += (size_t)cn;
            }
            /* Approval is a hard boundary: do not execute later tool calls
               from the same model batch until the owner has decided. */
            if (hrc == 1) break;
        }

        if (ask_user_break) {
            break;
        }
        if (plan_only) {
            task.state = LILA_AGENT_PLANNING;
            snprintf(task.phase_label, sizeof(task.phase_label), "Structured plan accepted — starting first step");
            sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
            lila_agent_task_build_directive(&task, LILA_DECIDE_ADVANCE,
                                            "Plan accepted. No actions were dispatched in the planning turn.",
                                            cur_prompt, 24576);
            prev_used_vision_act = 0;
            continue;
        }
        if (task_verify_break) {
            sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
            LilaLoopDecision vdec = (round_failure == LILA_FAIL_NONE)
                ? LILA_DECIDE_ADVANCE
                : ((task.state == LILA_AGENT_VERIFYING) ? LILA_DECIDE_VERIFY : LILA_DECIDE_RECOVER);
            lila_agent_task_build_directive(&task, vdec, combined_results, cur_prompt, 24576);
            prev_used_vision_act = 0;
            continue;
        }

        LilaAgentObservation obs;
        memset(&obs, 0, sizeof(obs));
        obs.ok = !had_real_error;
        obs.is_os_ui = used_vision_act;
        obs.is_pure_observe = (used_vision_act && !used_os_mutating_act);
        obs.has_pending_approval = has_pending_approval;
        obs.explicit_failure = round_failure;
        if (obs.is_pure_observe) {
#ifndef _WIN32
            pthread_mutex_lock(&d->state_mu);
#endif
            obs.frame_ms = d->latest_screen_ms;
#ifndef _WIN32
            pthread_mutex_unlock(&d->state_mu);
#endif
        }
        obs.screen_changed = (strstr(combined_results, "screen_changed=true") != NULL);
        {
            const char *fgp = strstr(combined_results, "fg=");
            if (fgp) {
                fgp += 3;
                size_t fi = 0;
                while (*fgp && *fgp != '|' && *fgp != '\n' && *fgp != '"' && fi + 1 < sizeof(obs.fg_window)) {
                    obs.fg_window[fi++] = *fgp++;
                }
                while (fi > 0 && obs.fg_window[fi - 1] == ' ') fi--;
                obs.fg_window[fi] = '\0';
            }
        }
        snprintf(obs.evidence, sizeof(obs.evidence), "%.255s", combined_results);

        LilaLoopDecision dec = lila_agent_task_observe_and_evaluate(&task, &obs, lila_hal_now_ms());
        {
            uint64_t now_p = lila_hal_now_ms();
            uint64_t p_seq = 0, p_stable = 0, p_ms = 0;
            int p_anim = 0;
            int s_end = (strstr(combined_results, "scroll") != NULL &&
                         strstr(combined_results, "screen_changed=false") != NULL) ? 1 : 0;
#ifndef _WIN32
            pthread_mutex_lock(&d->state_mu);
#endif
            daemon_get_perception_stream_locked(d, now_p, &p_seq, &p_stable, &p_anim);
            p_ms = d->latest_screen_ms;
#ifndef _WIN32
            pthread_mutex_unlock(&d->state_mu);
#endif
            lila_agent_task_update_perception(&task, p_seq, p_ms, p_stable, p_anim, s_end);
        }
        sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);

        if (dec == LILA_DECIDE_ESCALATE) {
            snprintf(out_reply, out_cap, "%s",
                     task.blocked_question[0] ? task.blocked_question :
                     (round_reply[0] ? round_reply : "I reached a block or step limit before confirming the task succeeded. How would you like me to proceed?"));
            (void)emit_event_and_wake(d, "ui_control", "toast", task.phase_label);
            break;
        }
        if (task.max_rounds > 0 && (unsigned)round + 1u >= task.max_rounds) {
            snprintf(out_reply, out_cap, "%s",
                     round_reply[0] ? round_reply : "I reached the step limit before confirming the task succeeded. Should I keep trying or take a different approach?");
            break;
        }
        if (had_error) {
            char jctx[2048] = {0};
            size_t jo = 0;
#ifndef _WIN32
            pthread_mutex_lock(&d->state_mu);
#endif
            (void)emit_event_and_wake(d, "ui_control", "toast", task.phase_label);
            int start_ci = (d->change_count > 4) ? (d->change_count - 4) : 0;
            for (int ci = start_ci; ci < d->change_count && jo + 256 < sizeof(jctx); ++ci) {
                jo += (size_t)snprintf(jctx + jo, sizeof(jctx) - jo,
                                       "- #%llu %s(%s) before=[%s] after=[%s]\n",
                                       (unsigned long long)d->changes[ci].seq,
                                       d->changes[ci].tool, d->changes[ci].target,
                                       d->changes[ci].before_state, d->changes[ci].after_state);
            }
#ifndef _WIN32
            pthread_mutex_unlock(&d->state_mu);
#endif
            lila_agent_task_build_directive(&task, dec, combined_results, cur_prompt, 24576);
            size_t cl = strlen(cur_prompt);
            if (cl + 256 < 24576 && jctx[0]) {
                snprintf(cur_prompt + cl, 24576 - cl, "\nRecent Before/After Change Journal:\n%s", jctx);
            }
        } else {
            lila_agent_task_build_directive(&task, dec, combined_results, cur_prompt, 24576);
        }
        prev_used_vision_act = used_vision_act;
    }

    if (out_tools_json && out_tools_cap > tj_len + 2) {
        out_tools_json[tj_len++] = ']';
        out_tools_json[tj_len] = '\0';
    }
    if (!parallel_worker) {
        if (thought_buf) {
            snprintf(d->last_thought_summary, sizeof(d->last_thought_summary), "%s", thought_buf);
            free(thought_buf);
            thought_buf = NULL;
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        d->live_active = 0;
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
    }
    if (sb_started) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_harness_sandbox_end(&d->harness);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
    }
    if (!parallel_worker && d->ember) {
        char tstate[4096];
        size_t to = 0;
        tstate[0] = '\0';
        for (size_t i = 0; i < task.step_count && i < 16 && to + 256 < sizeof(tstate); ++i) {
            to += (size_t)snprintf(tstate + to, sizeof(tstate) - to,
                                   "step %zu [%s]: %.150s | expected: %.150s\n",
                                   i + 1, task.steps[i].status == 2 ? "verified" :
                                   (task.steps[i].status == 1 ? "active" : "pending"),
                                   task.steps[i].desc, task.steps[i].expected_outcome);
        }
        to += (size_t)snprintf(tstate + to, sizeof(tstate) - to,
                               "rounds: %u/%u\nrecoveries: %u/%u\nlast_failure: %s\n",
                               task.round, task.max_rounds, task.recovery_attempts, task.max_recoveries,
                               lila_failure_kind_name(task.last_failure));
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)lila_ember_task_save(d->ember, "harness-current", user_text, task.phase_label, tstate,
                                   task.state == LILA_AGENT_VERIFIED);
        if (d->evolve && (task.round > 1 || task.recovery_attempts > 0 || task.state != LILA_AGENT_VERIFIED)) {
            LilaTaskReviewInput rin;
            memset(&rin, 0, sizeof(rin));
            snprintf(rin.objective, sizeof(rin.objective), "%.500s", user_text);
            snprintf(rin.outcome, sizeof(rin.outcome), "%s",
                     task.state == LILA_AGENT_VERIFIED ? "verified" :
                     (task.state == LILA_AGENT_BLOCKED ? "blocked" : "failed"));
            rin.rounds = task.round;
            rin.max_rounds = task.max_rounds;
            rin.recoveries = task.recovery_attempts;
            rin.max_recoveries = task.max_recoveries;
            snprintf(rin.last_failure, sizeof(rin.last_failure), "%s",
                     lila_failure_kind_name(task.last_failure));
            snprintf(rin.trace_summary, sizeof(rin.trace_summary), "%.1000s", tstate);
            LilaTaskReviewResult rout;
            memset(&rout, 0, sizeof(rout));
            if (lila_evolve_post_task_review(d->evolve, &rin, 60000ULL, &rout, NULL, 0) == 0 &&
                rout.triggered && rout.proposal_id[0]) {
                (void)emit_event_and_wake(d, "evolve_proposal", rout.proposal_id, rout.summary);
            }
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
    }
    /* Capabilities stay ready for Lila's autonomous use across turns. */
    (void)reclaim_chat_capabilities;

    if (!parallel_worker && final_rc == 0 && d->history_path[0]) {
        (void)lila_context_append_jsonl(d->history_path, 1, user_text);
        if (out_reply[0]) (void)lila_context_append_jsonl(d->history_path, 0, out_reply);
    }
    if (!parallel_worker && final_rc == 0 && out_reply[0] && d->conversations) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)lila_conv_append(d->conversations, req_thread, d->conv_session,
                               "assistant", out_reply, req_chunk_kind, req_chunk_id, "", req_chunk_title,
                               (task.state == LILA_AGENT_VERIFIED || !is_task) ? "done" : "failed", 0, NULL);
        {
            char csum[192];
            snprintf(csum, sizeof(csum), "U: %.70s | A: %.90s", user_text, out_reply);
            (void)lila_conv_upsert_chunk_summary(d->conversations, req_thread, d->conv_session,
                                                 req_chunk_id, req_chunk_title, req_chunk_kind,
                                                 (task.state == LILA_AGENT_VERIFIED || !is_task) ? "done" : "failed", csum);
        }
        if (d->ember) (void)daemon_commit_extracted_memories_locked(d);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
    }

    lila_transcript_free(&tr);
    free(cap_ctx); free(round_reply); free(cur_prompt);
    free(exec_out); free(esc_tmp); free(sse_frame); free(prompt_tmp); free(hist_buf); free(res); free(dyn_img);
    return final_rc;
}

static int mcp_tool_exec_cb(const char *tool, const char *target, const char *content,
                            char *out_buf, size_t out_cap, void *ctx) {
    LilaDaemon *d = (LilaDaemon *)ctx;
    if (!d || !tool || !out_buf || out_cap < 32) return -1;
    LilaPolicyDecision dec = lila_policy_for(tool);
    if (!dec.known_tool || dec.mode == LILA_POLICY_DISABLED) {
        snprintf(out_buf, out_cap, "{\"ok\":false,\"error\":\"policy_denied\"}");
        return -1;
    }
    if (strcmp(tool, "harness_clocks") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_harness_clocks_json(&d->harness, out_buf, out_cap);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return rc;
    }
    if (strcmp(tool, "subagent_list") == 0) {
        subagent_list_json(d, out_buf, out_cap);
        return 0;
    }
    if (strcmp(tool, "subagent_spawn") == 0) {
        char sid[24] = {0};
        int src = subagent_spawn_internal(d, target, content, sid, sizeof(sid));
        snprintf(out_buf, out_cap, "{\"ok\":%s,\"id\":\"%s\",\"status\":\"%s\"}",
                 (src == 0) ? "true" : "false", sid, (src == 0) ? "running" : "error");
        return (src == 0) ? 0 : -1;
    }
    if (strcmp(tool, "ui_tree") == 0 || strcmp(tool, "screen_observe") == 0 ||
        strcmp(tool, "host_control") == 0 || strcmp(tool, "device_act") == 0) {
        const char *kind = tool;
        const char *act = (target && target[0]) ? target : "foreground";
        const char *det = (content && content[0]) ? content : "";
        if (strcmp(tool, "device_act") == 0) {
            kind = "os_act";
            const char *colon = strchr(act, ':');
            if (colon) act = colon + 1;
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        uint64_t seq = emit_event_and_wake(d, kind, act, det);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        int ack_ok = 0;
        char ev[512] = {0}, eev[768] = {0};
        wait_for_host_ack(d, seq, 3500, &ack_ok, ev, sizeof(ev));
        json_escape(ev, eev, sizeof(eev));
        if (strcmp(tool, "ui_tree") == 0 && ack_ok) {
            char *tj = NULL;
#ifndef _WIN32
            pthread_mutex_lock(&d->state_mu);
#endif
            if (d->latest_ui_tree_json && d->latest_ui_tree_seq == seq) tj = strdup(d->latest_ui_tree_json);
#ifndef _WIN32
            pthread_mutex_unlock(&d->state_mu);
#endif
            if (tj) {
                snprintf(out_buf, out_cap, "{\"ok\":true,\"evidence\":\"%s\",\"tree\":%s}", eev, tj);
                free(tj);
                return 0;
            }
        }
        snprintf(out_buf, out_cap, "{\"ok\":%s,\"evidence\":\"%s\"}", ack_ok ? "true" : "false", eev);
        return ack_ok ? 0 : -1;
    }
    char inv[48] = {0};
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    int hrc = lila_harness_invoke(&d->harness, tool, target ? target : "", content ? content : "", out_buf, out_cap, inv);
#ifndef _WIN32
    pthread_mutex_unlock(&d->state_mu);
#endif
    return hrc;
}

int lila_daemon_handle_http(
    LilaDaemon *d,
    const char *req_buf,
    size_t req_len,
    char *resp_buf,
    size_t resp_cap
) {
    if (!d || !req_buf || req_len == 0 || !resp_buf || resp_cap < 128) return -1;
    t_http_keep_alive = req_wants_keep_alive(req_buf);

    char method[16] = {0};
    char raw_path[256] = {0};
    if (sscanf(req_buf, "%15s %255s", method, raw_path) != 2) {
        return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"malformed_request\"}");
    }

    /* Strip query string (?...) cleanly */
    char path[256];
    snprintf(path, sizeof(path), "%s", raw_path);
    char *q = strchr(path, '?');
    if (q) *q = '\0';

    if (!check_bearer_auth(d, req_buf)) {
        return write_http_json(resp_buf, resp_cap, 401, "Unauthorized", "{\"error\":\"unauthorized\"}");
    }

    const char *body = strstr(req_buf, "\r\n\r\n");
    body = body ? (body + 4) : "";

    char json[16384];

    if (strcmp(method, "GET") == 0 && (strcmp(path, "/health") == 0 || strcmp(path, "/status") == 0)) {
        uint64_t up_ms = lila_hal_now_ms() - d->started_ms;
        int inf_ok = lila_infer_is_ready(d->infer);
        LilaInferInfo iinfo;
        lila_infer_get_info(d->infer, &iinfo);
        const char *mname = (inf_ok && iinfo.model_name[0]) ? iinfo.model_name : "lila-c11-core";
        snprintf(
            json, sizeof(json),
            "{\"status\":\"running\",\"ready\":true,\"voice_enabled\":true,"
            "\"model\":\"%s\",\"provider\":\"%s\",\"inference_ready\":%s,"
            "\"error\":null,\"runtime\":\"lila-c11\","
            "\"asi_loaded\":%s,\"has_asiv\":%s,\"engine_version\":\"%s\","
            "\"harness_version\":\"3.0.0\",\"blue_knight_version\":\"3.0.0\","
            "\"cartridge_version\":%u,\"n_layers\":%u,\"hidden_size\":%u,"
            "\"model_size_mb\":%llu,\"prefix_cache_ready\":%s,"
            "\"tls\":%s,\"uptime_ms\":%llu,"
            "\"owner_enrolled\":%s,\"last_tok_per_sec\":%.2f,\"last_prefill_ms\":%.1f}",
            mname,
            iinfo.provider,
            inf_ok ? "true" : "false",
            (strcmp(iinfo.provider, "asi") == 0 && inf_ok) ? "true" : "false",
            iinfo.has_asiv ? "true" : "false",
            iinfo.engine_version[0] ? iinfo.engine_version : "2.7.0",
            iinfo.cartridge_version, iinfo.n_layers, iinfo.hidden_size,
            (unsigned long long)iinfo.model_size_mb,
            iinfo.prefix_cache_ready ? "true" : "false",
            d->tls ? "true" : "false",
            (unsigned long long)up_ms,
            d->oia.profile.enrolled ? "true" : "false",
            d->last_tok_per_sec,
            d->last_prefill_ms
        );
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }

    if (strcmp(method, "GET") == 0 && strcmp(path, "/inference/status") == 0) {
        LilaInferInfo iinfo;
        lila_infer_get_info(d->infer, &iinfo);
        char eep[320];
        json_escape(iinfo.endpoint, eep, sizeof(eep));
        snprintf(
            json, sizeof(json),
            "{\"provider\":\"%s\",\"model\":\"%s\",\"endpoint\":\"%s\","
            "\"engine_version\":\"%s\",\"ready\":%s,\"caps\":%u,\"vision_mode\":\"%s\"}",
            iinfo.provider, iinfo.model_name, eep,
            iinfo.engine_version, iinfo.ready ? "true" : "false", iinfo.caps,
            (strcmp(iinfo.provider, "asi") == 0) ? "asiv_caption" : "multimodal_pixels"
        );
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }

    if (strcmp(method, "POST") == 0 && strcmp(path, "/inference/configure") == 0) {
        char prov[32] = "openai_compat", url[256] = {0}, model[128] = {0}, key[256] = {0};
        (void)json_get_string(body, "provider", prov, sizeof(prov));
        (void)json_get_string(body, "base_url", url, sizeof(url));
        (void)json_get_string(body, "model", model, sizeof(model));
        (void)json_get_string(body, "api_key", key, sizeof(key));

        LilaInference *next_inf = NULL;
        char ierr[256] = {0};
        if (strcmp(prov, "asi") == 0) {
            LilaAsiBridgeConfig acfg;
            memset(&acfg, 0, sizeof(acfg));
            acfg.lib_path   = url[0] ? url : d->cfg.asi_lib_path;
            acfg.model_path = model[0] ? model : d->cfg.asi_model_path;
            acfg.max_ctx    = d->cfg.asi_max_ctx ? d->cfg.asi_max_ctx : 8192u;
            acfg.n_threads  = d->cfg.asi_n_threads ? d->cfg.asi_n_threads : 2u;
            next_inf = lila_infer_open_asi(&acfg, ierr, sizeof(ierr));
        } else if (strcmp(prov, "anthropic") == 0) {
            LilaAnthropicConfig acfg;
            memset(&acfg, 0, sizeof(acfg));
            acfg.base_url    = url[0] ? url : NULL;
            acfg.model       = model;
            acfg.api_key     = key;
            acfg.timeout_sec = 120;
            next_inf = lila_infer_open_anthropic(&acfg, ierr, sizeof(ierr));
        } else {
            if (strcmp(prov, "deepseek") == 0) {
                if (!url[0]) snprintf(url, sizeof(url), "https://api.deepseek.com/v1");
                if (!model[0]) snprintf(model, sizeof(model), "deepseek-chat");
                if (!key[0]) { const char *ek = getenv("DEEPSEEK_API_KEY"); if (ek && ek[0]) snprintf(key, sizeof(key), "%s", ek); }
            } else if (strcmp(prov, "qwen") == 0 || strcmp(prov, "dashscope") == 0 || strcmp(prov, "alibaba") == 0) {
                if (!url[0]) snprintf(url, sizeof(url), "https://dashscope.aliyuncs.com/compatible-mode/v1");
                if (!model[0]) snprintf(model, sizeof(model), "qwen-plus");
                if (!key[0]) {
                    const char *ek = getenv("DASHSCOPE_API_KEY");
                    if (!ek || !ek[0]) ek = getenv("QWEN_API_KEY");
                    if (ek && ek[0]) snprintf(key, sizeof(key), "%s", ek);
                }
            }
            LilaOpenAiCompatConfig ocfg;
            memset(&ocfg, 0, sizeof(ocfg));
            ocfg.base_url    = url;
            ocfg.model       = model;
            ocfg.api_key     = key;
            ocfg.timeout_sec = 120;
            next_inf = lila_infer_open_openai_compat(&ocfg, ierr, sizeof(ierr));
        }
        if (!next_inf) {
            char eerr[320];
            json_escape(ierr, eerr, sizeof(eerr));
            snprintf(json, sizeof(json), "{\"ok\":false,\"error\":\"%s\"}", eerr);
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", json);
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->asi_mu);
#endif
        LilaInference *old = d->infer;
        d->infer = next_inf;
#ifndef _WIN32
        pthread_mutex_unlock(&d->asi_mu);
#endif
        if (old) lila_infer_close(old);
        daemon_save_inference_state(prov, url, model, key);
        LilaInferInfo iinfo;
        lila_infer_get_info(d->infer, &iinfo);
        snprintf(json, sizeof(json), "{\"ok\":true,\"provider\":\"%s\",\"model\":\"%s\"}",
                 iinfo.provider, iinfo.model_name);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }

    if (strcmp(method, "GET") == 0 && strcmp(path, "/owner/status") == 0) {
        int enr = d->oia.profile.enrolled ? 1 : 0;
        snprintf(
            json, sizeof(json),
            "{\"enrolled\":%s,\"session_valid\":%s,\"providers\":["
            "{\"provider_id\":\"typed_owner_phrase\",\"available\":true,"
            "\"enrolled\":%s,\"reason_code\":\"%s\"}]}",
            enr ? "true" : "false",
            enr ? "true" : "false",
            enr ? "true" : "false",
            enr ? "ready" : "not_enrolled"
        );
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }

    if (strcmp(method, "POST") == 0 && strcmp(path, "/owner/enroll") == 0) {
        char p1[LILA_OIA_MAX_PHRASE + 1] = {0};
        char p2[LILA_OIA_MAX_PHRASE + 1] = {0};
        if (!json_get_string(body, "phrase", p1, sizeof(p1)) ||
            !json_get_string(body, "confirmation", p2, sizeof(p2))) {
            lila_secure_zero(p1, sizeof(p1));
            lila_secure_zero(p2, sizeof(p2));
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_phrase\"}");
        }
        uint8_t salt[LILA_OIA_SALT_LEN];
        if (lila_hal_random_bytes(salt, sizeof(salt)) != 0) {
            lila_secure_zero(p1, sizeof(p1));
            lila_secure_zero(p2, sizeof(p2));
            return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error", "{\"error\":\"entropy_failed\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        LilaOiaStatus st = lila_oia_enroll(&d->oia, p1, p2, salt, 0);
        if (st == LILA_OIA_OK) save_oia_profile(d);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        lila_secure_zero(p1, sizeof(p1));
        lila_secure_zero(p2, sizeof(p2));
        if (st == LILA_OIA_OK) {
            return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"enrolled\":true}");
        }
        if (st == LILA_OIA_ERR_ALREADY_SET) {
            return write_http_json(resp_buf, resp_cap, 409, "Conflict", "{\"error\":\"owner_already_enrolled\"}");
        }
        return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"owner_enrollment_failed\"}");
    }

    if (strcmp(method, "POST") == 0 && strcmp(path, "/owner/verify") == 0) {
        char p1[LILA_OIA_MAX_PHRASE + 1] = {0};
        if (!json_get_string(body, "phrase", p1, sizeof(p1))) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_phrase\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        LilaOiaStatus st = lila_oia_verify(&d->oia, p1, lila_hal_now_ms());
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        lila_secure_zero(p1, sizeof(p1));
        if (st == LILA_OIA_OK) {
            return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"verified\":true}");
        }
        if (st == LILA_OIA_ERR_LOCKED_OUT) {
            return write_http_json(resp_buf, resp_cap, 429, "Too Many Requests", "{\"verified\":false,\"error\":\"locked_out\"}");
        }
        return write_http_json(resp_buf, resp_cap, 403, "Forbidden", "{\"verified\":false,\"error\":\"invalid_phrase\"}");
    }

    if (strcmp(method, "POST") == 0 && strcmp(path, "/policy/check") == 0) {
        char tool[128] = {0};
        if (!json_get_string(body, "tool", tool, sizeof(tool))) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_tool\"}");
        }
        LilaPolicyDecision dec = lila_policy_for(tool);
        snprintf(
            json, sizeof(json),
            "{\"tool\":\"%s\",\"risk\":\"%s\",\"mode\":\"%s\",\"known\":%s}",
            tool, lila_risk_str(dec.risk), lila_mode_str(dec.mode), dec.known_tool ? "true" : "false"
        );
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }

    if (strcmp(method, "POST") == 0 && strcmp(path, "/chat/cancel") == 0) {
        d->cancel_flag = 1;
        return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"cancelled\":true}");
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/chat/steer") == 0) {
        char stxt[1024] = {0};
        if (!json_get_string(body, "text", stxt, sizeof(stxt)) || !stxt[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_text\"}");
        }
        int active = 0;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        active = d->live_active;
        if (active) snprintf(d->steer_buf, sizeof(d->steer_buf), "%s", stxt);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (!active) {
            return write_http_json(resp_buf, resp_cap, 409, "Conflict",
                                   "{\"queued\":false,\"error\":\"no_active_run\"}");
        }
        char estxt[2048];
        json_escape(stxt, estxt, sizeof(estxt));
        snprintf(json, sizeof(json), "{\"queued\":true,\"text\":\"%s\"}", estxt);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/chat/pause") == 0) {
        d->chat_paused = 1;
        return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"paused\":true}");
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/chat/resume") == 0) {
        d->chat_paused = 0;
        return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"paused\":false}");
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/chat/rewind") == 0) {
        int steps = json_get_int(body, "steps", 1);
        if (steps < 1) steps = 1;
        if (steps > 16) steps = 16;
        int popped = 0;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        for (int si = 0; si < steps && d->chat_ctx.count > 0; ++si) {
            if (d->chat_ctx.count > 0 && !d->chat_ctx.turns[d->chat_ctx.count - 1].is_user) {
                d->chat_ctx.count--;
                popped++;
            }
            if (d->chat_ctx.count > 0 && d->chat_ctx.turns[d->chat_ctx.count - 1].is_user) {
                d->chat_ctx.count--;
                popped++;
            }
        }
        if (d->conversations) {
            char rmsg[96];
            snprintf(rmsg, sizeof(rmsg), "Rewound %d turn(s) (%d messages).", steps, popped);
            (void)lila_conv_append(d->conversations, d->conv_thread, d->conv_session,
                                   "system", rmsg, "", "", "chat_rewind", "", "ok", 0, NULL);
        }
        int remaining = d->chat_ctx.count;
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        snprintf(json, sizeof(json), "{\"ok\":true,\"popped_messages\":%d,\"remaining_messages\":%d}",
                 popped, remaining);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/chat/state") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        snprintf(json, sizeof(json),
                 "{\"paused\":%s,\"active\":%s,\"thread\":\"%s\",\"turns\":%d,\"steer_pending\":%s}",
                 d->chat_paused ? "true" : "false",
                 d->live_active ? "true" : "false",
                 d->conv_thread,
                 d->chat_ctx.count,
                 d->steer_buf[0] ? "true" : "false");
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }

    if (strcmp(method, "GET") == 0 && strcmp(path, "/conversations/history") == 0) {
        if (d->conversations) {
            char *hbuf = (char *)malloc(65536u);
            if (!hbuf) return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error", "{\"error\":\"oom\"}");
#ifndef _WIN32
            pthread_mutex_lock(&d->state_mu);
#endif
            (void)lila_conv_history_json(d->conversations, d->conv_thread, 100, hbuf, 65536u);
#ifndef _WIN32
            pthread_mutex_unlock(&d->state_mu);
#endif
            int r = write_http_json(resp_buf, resp_cap, 200, "OK", hbuf);
            free(hbuf);
            return r;
        }
        char *hbuf = (char *)malloc(65536u);
        if (!hbuf) return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error", "{\"error\":\"oom\"}");
#ifndef _WIN32
        pthread_mutex_lock(&d->asi_mu);
#endif
        (void)lila_context_history_json(&d->chat_ctx, hbuf, 65536u);
#ifndef _WIN32
        pthread_mutex_unlock(&d->asi_mu);
#endif
        int r = write_http_json(resp_buf, resp_cap, 200, "OK", hbuf);
        free(hbuf);
        return r;
    }

    if (strcmp(method, "POST") == 0 && strcmp(path, "/conversations/new") == 0) {
        char req_thread[48] = {0}, new_thread[48] = {0};
        (void)json_get_string(body, "thread", req_thread, sizeof(req_thread));
        daemon_start_new_thread(d, req_thread[0] ? req_thread : NULL, new_thread);
        char eth[96];
        json_escape(new_thread, eth, sizeof(eth));
        snprintf(json, sizeof(json),
                 "{\"new_chat\":true,\"thread_id\":\"%s\",\"fresh_context\":true,\"history_preserved\":true}",
                 eth);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/conversations/clear") == 0) {
        char new_thread[48] = {0};
        daemon_start_new_thread(d, NULL, new_thread);
        snprintf(json, sizeof(json), "{\"cleared\":true,\"thread_id\":\"%s\"}", new_thread);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }

    if (strcmp(method, "POST") == 0 && strcmp(path, "/chat") == 0) {
        char text[4096] = {0};
        if (!json_get_string(body, "text", text, sizeof(text)) || !text[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_text\"}");
        }
        if (!lila_infer_is_ready(d->infer)) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"inference_not_loaded\"}");
        }
        char *reply = (char *)calloc(1, 32768);
        char *tools_json = (char *)calloc(1, 16384);
        char *esc = (char *)calloc(1, 49152);
        char *resp_json = (char *)calloc(1, 69632);
        if (!reply || !tools_json || !esc || !resp_json) {
            free(reply); free(tools_json); free(esc); free(resp_json);
            return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error", "{\"error\":\"oom\"}");
        }
        char *img_b64 = (char *)malloc(1048576);
        if (img_b64) {
            img_b64[0] = '\0';
            (void)json_get_string(body, "image_base64", img_b64, 1048576);
        }
        LilaAsiGenStats st;
        int rc = run_chat_with_tools(d, text, img_b64, NULL, NULL, NULL, reply, 32768, tools_json, 16384, &st);
        free(img_b64);
        if (rc != 0) {
            char edet[1024] = {0};
            json_escape(reply[0] ? reply : "unknown", edet, sizeof(edet));
            snprintf(resp_json, 69632, "{\"error\":\"asi_generation_failed\",\"detail\":\"%s\"}", edet);
            int er = write_http_json(resp_buf, resp_cap, 500, "Internal Server Error", resp_json);
            free(reply); free(tools_json); free(esc); free(resp_json);
            return er;
        }
        size_t tjl = strlen(tools_json);
        const char *safe_tools = (tjl >= 2 && tools_json[0] == '[' && tools_json[tjl - 1] == ']') ? tools_json : "[]";
        char *ethought = (char *)calloc(1, 12288);
        if (ethought) json_escape(d->last_thought_summary, ethought, 12288);
        json_escape(reply, esc, 49152);
        snprintf(
            resp_json, 69632,
            "{\"response\":\"%s\",\"thought_summary\":\"%s\",\"tool_results\":%s,\"tool_results_omitted\":0,"
            "\"tokens\":%u,\"tok_per_sec\":%.2f,\"prefill_ms\":%.1f,\"decode_ms\":%.1f,"
            "\"prefix_reused\":%s}",
            esc, ethought ? ethought : "", safe_tools,
            st.gen_tokens, st.tok_per_sec, st.prefill_ms, st.decode_ms,
            st.prefix_reused ? "true" : "false"
        );
        free(ethought);
        int r = write_http_json(resp_buf, resp_cap, 200, "OK", resp_json);
        free(reply); free(tools_json); free(esc); free(resp_json);
        return r;
    }

    /* Live C11 Harness approvals & traces (exact DTO shapes expected by Lila Island) */
    if (strcmp(method, "GET") == 0 && strcmp(path, "/approvals") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_harness_approvals_json(&d->harness, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/events") == 0) {
        uint64_t since = 0;
        const char *qs = strstr(raw_path, "since=");
        if (qs) since = (uint64_t)strtoull(qs + 6, NULL, 10);
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_tasks_events_json(&d->tasks, since, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/events/ack") == 0) {
        int seq_i = json_get_int(body, "seq", 0);
        int ok = json_get_bool(body, "ok", 1);
        char ev[512] = {0};
        (void)json_get_string(body, "evidence", ev, sizeof(ev));
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_tasks_ack_event(&d->tasks, (uint64_t)(seq_i > 0 ? seq_i : 0), ok, ev);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"acked\":true}");
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/screen/frame") == 0) {
        int seq_i = json_get_int(body, "seq", 0);
        int fw = json_get_int(body, "width", 0);
        int fh = json_get_int(body, "height", 0);
        int fdpi = json_get_int(body, "dpi", 0);
        int meta_only = strstr(body, "\"meta_only\":true") != NULL;
        char dhash_hex[32] = {0}, fg_win[192] = {0};
        (void)json_get_string(body, "dhash64", dhash_hex, sizeof(dhash_hex));
        (void)json_get_string(body, "fg_window", fg_win, sizeof(fg_win));
        uint64_t ext_dhash = dhash_hex[0] ? (uint64_t)strtoull(dhash_hex, NULL, 16) : 0;
        char ev[512] = {0};
        (void)json_get_string(body, "evidence", ev, sizeof(ev));
        char *img = meta_only ? NULL : (char *)calloc(1, 1048576);
        int has_img = (img && json_get_string(body, "image_base64", img, 1048576) && img[0]);
        LilaLiveSession *live = NULL;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        if (has_img) {
            uint64_t now_f = lila_hal_now_ms();
            if (d->latest_screen_b64) {
                snprintf(d->latest_screen_b64, 1048576, "%s", img);
            }
            d->latest_screen_seq = (uint64_t)(seq_i > 0 ? seq_i : 0);
            d->latest_screen_ms = now_f;
            daemon_record_frame_locked(d, img, now_f, fw, fh, fdpi, ext_dhash, fg_win);
        } else if (meta_only) {
            daemon_update_latest_frame_meta_locked(d, fw, fh, fdpi, ext_dhash, fg_win);
        }
        live = d->live;
        if (seq_i > 0) {
            lila_tasks_ack_event(&d->tasks, (uint64_t)seq_i, has_img ? 1 : 0, ev[0] ? ev : "screen_captured");
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (has_img && live && lila_live_is_connected(live)) {
            (void)lila_live_send_frame(live, img);
        }
        free(img);
        return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"ok\":true}");
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/live/start") == 0) {
        char key[256] = {0}, mdl[128] = {0}, sys_p[1024] = {0};
        (void)json_get_string(body, "api_key", key, sizeof(key));
        (void)json_get_string(body, "model", mdl, sizeof(mdl));
        (void)json_get_string(body, "system_prompt", sys_p, sizeof(sys_p));
        if (!key[0] && d->cfg.llm_api_key && d->cfg.llm_api_key[0]) {
            snprintf(key, sizeof(key), "%s", d->cfg.llm_api_key);
        }
        if (!key[0]) {
            const char *ek = getenv("GEMINI_API_KEY");
            if (!ek || !ek[0]) ek = getenv("LILA_LLM_API_KEY");
            if (ek && ek[0]) snprintf(key, sizeof(key), "%s", ek);
        }
        if (!mdl[0] && d->cfg.llm_model && d->cfg.llm_model[0]) {
            snprintf(mdl, sizeof(mdl), "%s", d->cfg.llm_model);
        }
        if (!key[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"ok\":false,\"error\":\"missing_api_key\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        LilaLiveSession *old = d->live;
        d->live = NULL;
        d->live_last_text[0] = '\0';
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (old) lila_live_close(old);

        char err[256] = {0};
        const char *sp = sys_p[0] ? sys_p : lila_personality_system_prompt();
        LilaLiveSession *s = lila_live_connect(key, mdl[0] ? mdl : NULL, sp,
                                               on_live_text, d, err, sizeof(err));
        if (!s) {
            char eerr[320];
            json_escape(err[0] ? err : "live_connect_failed", eerr, sizeof(eerr));
            snprintf(json, sizeof(json), "{\"ok\":false,\"error\":\"%s\"}", eerr);
            return write_http_json(resp_buf, resp_cap, 502, "Bad Gateway", json);
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        d->live = s;
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        char st_json[1024] = {0};
        if (lila_live_status_json(s, st_json, sizeof(st_json)) > 0 && st_json[0]) {
            snprintf(json, sizeof(json), "{\"ok\":true,\"status\":%s}", st_json);
        } else {
            snprintf(json, sizeof(json), "{\"ok\":true,\"connected\":true}");
        }
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/live/send") == 0) {
        char txt[2048] = {0};
        if (!json_get_string(body, "text", txt, sizeof(txt)) || !txt[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"ok\":false,\"error\":\"missing_text\"}");
        }
        LilaLiveSession *s = d->live;
        if (!s || !lila_live_is_connected(s)) {
            return write_http_json(resp_buf, resp_cap, 409, "Conflict",
                                   "{\"ok\":false,\"error\":\"live_not_connected\"}");
        }
        int rc = lila_live_send_text(s, txt);
        return write_http_json(resp_buf, resp_cap, (rc == 0) ? 200 : 502,
                               (rc == 0) ? "OK" : "Bad Gateway",
                               (rc == 0) ? "{\"ok\":true}" : "{\"ok\":false,\"error\":\"send_failed\"}");
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/live/stop") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        LilaLiveSession *old = d->live;
        d->live = NULL;
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (old) lila_live_close(old);
        return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"ok\":true,\"connected\":false}");
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/live/status") == 0) {
        LilaLiveSession *s = d->live;
        if (s) {
            char st_json[1024] = {0};
            if (lila_live_status_json(s, st_json, sizeof(st_json)) > 0 && st_json[0]) {
                return write_http_json(resp_buf, resp_cap, 200, "OK", st_json);
            }
        }
        snprintf(json, sizeof(json),
                 "{\"connected\":false,\"duplex_connected\":%s}",
                 (d->duplex && lila_duplex_is_connected(d->duplex)) ? "true" : "false");
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/perception/stream") == 0) {
        uint64_t now_p = lila_hal_now_ms();
        uint64_t p_seq = 0, p_stable = 0, p_ms = 0;
        int p_cnt = 0, p_anim = 0;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        daemon_get_perception_stream_locked(d, now_p, &p_seq, &p_stable, &p_anim);
        p_cnt = d->frame_ring_count;
        p_ms = d->latest_screen_ms;
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        snprintf(json, sizeof(json),
                 "{\"frame_seq\":%llu,\"ring_count\":%d,\"stable_ms\":%llu,\"is_animating\":%s,\"latest_screen_ms\":%llu}",
                 (unsigned long long)p_seq, p_cnt, (unsigned long long)p_stable,
                 p_anim ? "true" : "false", (unsigned long long)p_ms);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/ui/tree") == 0) {
        int seq_i = json_get_int(body, "seq", 0);
        char ev[512] = {0};
        (void)json_get_string(body, "evidence", ev, sizeof(ev));
        size_t blen = strlen(body);
        int has_tree = (body[0] == '{' && blen > 2 && blen <= 8192);
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        if (has_tree) {
            free(d->latest_ui_tree_json);
            d->latest_ui_tree_json = strdup(body);
            d->latest_ui_tree_seq = (uint64_t)(seq_i > 0 ? seq_i : 0);
        }
        if (seq_i > 0) {
            lila_tasks_ack_event(&d->tasks, (uint64_t)seq_i, has_tree ? 1 : 0,
                                 ev[0] ? ev : (has_tree ? "ui_tree_captured" : "ui_tree_empty"));
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"ok\":true}");
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/agent/mode") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        snprintf(json, sizeof(json), "{\"mode\":\"%s\"}", d->exec_mode[0] ? d->exec_mode : "foreground");
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/agent/mode") == 0) {
        char md[24] = {0};
        if (!json_get_string(body, "mode", md, sizeof(md)) ||
            (strcmp(md, "foreground") != 0 && strcmp(md, "background") != 0)) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"invalid_mode\",\"allowed\":[\"foreground\",\"background\"]}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        snprintf(d->exec_mode, sizeof(d->exec_mode), "%s", md);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        snprintf(json, sizeof(json), "{\"ok\":true,\"mode\":\"%s\"}", d->exec_mode);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/agent/task") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_agent_task_to_json(&d->active_task, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/agent/live") == 0) {
        char thought[2048], phase[200];
        char state[32] = "unknown";
        int active = 0, round = 0;
        uint64_t elapsed = 0;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        active = d->live_active;
        snprintf(thought, sizeof(thought), "%s", d->live_thought);
        snprintf(phase, sizeof(phase), "%s", d->active_task.phase_label[0] ? d->active_task.phase_label : "");
        snprintf(state, sizeof(state), "%s", lila_agent_state_name(d->active_task.state));
        round = (int)d->active_task.round + 1;
        if (active && d->live_started_ms > 0) elapsed = lila_hal_now_ms() - d->live_started_ms;
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        char eth[4600], eph[512];
        json_escape(thought, eth, sizeof(eth));
        json_escape(phase, eph, sizeof(eph));
        snprintf(json, sizeof(json),
                 "{\"active\":%s,\"state\":\"%s\",\"phase\":\"%s\",\"round\":%d,"
                 "\"thought\":\"%s\",\"elapsed_ms\":%llu}",
                 active ? "true" : "false", state, eph, round, eth,
                 (unsigned long long)elapsed);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/subagents") == 0) {
        subagent_list_json(d, json, sizeof(json));
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/subagents/spawn") == 0) {
        char role[64] = "worker", prompt[1024] = {0};
        (void)json_get_string(body, "role", role, sizeof(role));
        (void)json_get_string(body, "prompt", prompt, sizeof(prompt));
        if (!prompt[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"ok\":false,\"error\":\"prompt_required\"}");
        }
        int budget = json_get_int(body, "token_budget", 4096);
        if (budget <= 0) budget = 4096;
        char sid[24] = {0};
        int src = subagent_spawn_ex(d, role, prompt, budget, sid, sizeof(sid));
        snprintf(json, sizeof(json), "{\"ok\":%s,\"id\":\"%s\",\"status\":\"%s\",\"token_budget\":%d}",
                 (src == 0) ? "true" : "false", sid, (src == 0) ? "running" : "error", budget);
        return write_http_json(resp_buf, resp_cap, (src == 0) ? 200 : 503, (src == 0) ? "OK" : "Service Unavailable", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/clocks") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_harness_clocks_json(&d->harness, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/mcp") == 0) {
        char *mresp = (char *)calloc(1, 131072);
        if (!mresp) return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error", "{\"error\":\"oom\"}");
        int mrc = lila_mcp_handle_json_reg(body, mcp_tool_exec_cb, d, &d->registry, mresp, 131072);
        int wr = (mrc == 0 && mresp[0])
            ? write_http_json(resp_buf, resp_cap, 200, "OK", mresp)
            : write_http_json(resp_buf, resp_cap, 204, "No Content", "");
        free(mresp);
        return wr;
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/tasks") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_tasks_list_json(&d->tasks, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/tasks/interrupted") == 0) {
        if (!d->ember) return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"ember_unavailable\"}");
        EmberRecord tr;
        memset(&tr, 0, sizeof(tr));
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_ember_task_load(d->ember, "harness-current", &tr);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"found\":false}");
        }
        char eb[1024], es[64];
        json_escape(tr.body, eb, sizeof(eb));
        json_escape(tr.status, es, sizeof(es));
        snprintf(json, sizeof(json), "{\"found\":true,\"id\":\"%s\",\"status\":\"%s\",\"body\":\"%s\"}",
                 tr.id, es, eb);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/tasks/resume") == 0) {
        if (!d->ember) return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"ember_unavailable\"}");
        EmberRecord tr;
        memset(&tr, 0, sizeof(tr));
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_ember_task_load(d->ember, "harness-current", &tr);
        if (rc == 0 && tr.body[0]) {
            char rnote[1200];
            snprintf(rnote, sizeof(rnote), "[RESUMED INTERRUPTED TASK]\n%.1100s", tr.body);
            lila_context_push(&d->chat_ctx, 1, rnote);
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            return write_http_json(resp_buf, resp_cap, 404, "Not Found", "{\"ok\":false,\"error\":\"no_interrupted_task\"}");
        }
        return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"ok\":true,\"resumed\":true}");
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/tasks/add") == 0) {
        char kind[24] = "reminder", target[256] = {0}, message[256] = {0};
        (void)json_get_string(body, "kind", kind, sizeof(kind));
        (void)json_get_string(body, "target", target, sizeof(target));
        (void)json_get_string(body, "message", message, sizeof(message));
        int iv = json_get_int(body, "interval_sec", 5);
        char tid[24] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_tasks_add(&d->tasks, kind, target, message, (uint32_t)(iv > 0 ? iv : 5), tid, sizeof(tid));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"task_add_failed\"}");
        snprintf(json, sizeof(json), "{\"ok\":true,\"task_id\":\"%s\"}", tid);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/tasks/remove") == 0) {
        char tid[24] = {0};
        if (!json_get_string(body, "task_id", tid, sizeof(tid)) || !tid[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_task_id\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_tasks_remove(&d->tasks, tid);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) return write_http_json(resp_buf, resp_cap, 404, "Not Found", "{\"error\":\"task_not_found\"}");
        return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"removed\":true}");
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/ui/control") == 0) {
        char action[32] = "toast", detail[256] = {0};
        (void)json_get_string(body, "action", action, sizeof(action));
        (void)json_get_string(body, "detail", detail, sizeof(detail));
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)emit_event_and_wake(d, "ui_control", action, detail);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        snprintf(json, sizeof(json), "{\"ok\":true,\"action\":\"%s\"}", action);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/act/status") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_act_status_json(&d->act, lila_hal_now_ms(), json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/act/mode") == 0) {
        int live = json_get_int(body, "live", 0);
        if (!live && strstr(body, "\"live\":true")) live = 1;
        char sw[128] = {0};
        int has_sw = json_get_string(body, "scoped_window", sw, sizeof(sw));
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_act_set_mode(&d->act, live, has_sw ? sw : NULL);
        (void)emit_event_and_wake(d, "ui_control", "toast",
                              live ? "Safe Action: LIVE mode enabled" : "Safe Action: Dry-run preview mode");
        lila_act_status_json(&d->act, lila_hal_now_ms(), json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/act/kill") == 0) {
        d->cancel_flag = 1;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_act_kill(&d->act);
        (void)emit_event_and_wake(d, "ui_control", "toast",
                              "EMERGENCY STOP — All OS/device actions halted");
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        snprintf(json, sizeof(json), "{\"ok\":true,\"killed\":true,\"live_mode\":false}");
        return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"ok\":true,\"killed\":true,\"live_mode\":false}");
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/skills") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_skills_list_json(&d->skills, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/skills/author") == 0) {
        char sname[64] = {0}, slang[16] = "python", sdesc[160] = {0}, scode[4096] = {0};
        if (!json_get_string(body, "name", sname, sizeof(sname)) ||
            !json_get_string(body, "code", scode, sizeof(scode))) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_name_or_code\"}");
        }
        (void)json_get_string(body, "lang", slang, sizeof(slang));
        (void)json_get_string(body, "description", sdesc, sizeof(sdesc));
        char vout[4096] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_skills_author(&d->skills, &d->sandbox_iso, sname, slang, sdesc, scode, vout, sizeof(vout));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        char ev[4096];
        json_escape(vout, ev, sizeof(ev));
        snprintf(json, sizeof(json), "{\"ok\":%s,\"name\":\"%s\",\"verify_output\":\"%s\"}",
                 (rc == 0) ? "true" : "false", sname, ev);
        return write_http_json(resp_buf, resp_cap, (rc == 0) ? 200 : 400, (rc == 0) ? "OK" : "Bad Request", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/skills/run") == 0) {
        char sname[64] = {0}, sarg[256] = {0}, sout[8192] = {0};
        if (!json_get_string(body, "name", sname, sizeof(sname))) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_name\"}");
        }
        (void)json_get_string(body, "arg", sarg, sizeof(sarg));
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_skills_run(&d->skills, &d->sandbox_iso, sname, sarg, sout, sizeof(sout));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        char es[8192];
        json_escape(sout, es, sizeof(es));
        snprintf(json, sizeof(json), "{\"ok\":%s,\"name\":\"%s\",\"output\":\"%s\"}",
                 (rc == 0) ? "true" : "false", sname, es);
        return write_http_json(resp_buf, resp_cap, (rc == 0) ? 200 : 404, (rc == 0) ? "OK" : "Not Found", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/skills/remove") == 0) {
        char sname[64] = {0};
        if (!json_get_string(body, "name", sname, sizeof(sname))) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_name\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_skills_remove(&d->skills, sname);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, (rc == 0) ? 200 : 404, (rc == 0) ? "OK" : "Not Found",
                               (rc == 0) ? "{\"removed\":true}" : "{\"error\":\"skill_not_found\"}");
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/skills/promote") == 0) {
        char sname[64] = {0}, sdesc[160] = {0}, tname[64] = {0}, err[64] = {0};
        if (!json_get_string(body, "name", sname, sizeof(sname))) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_name\"}");
        }
        (void)json_get_string(body, "description", sdesc, sizeof(sdesc));
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_skills_promote_to_tool(&d->skills, sname, sdesc, tname, sizeof(tname), err, sizeof(err));
        if (rc == 0) (void)daemon_register_dynamic_tool(d, tname, sdesc);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        char et[128], ee[128];
        json_escape(tname, et, sizeof(et));
        json_escape(err, ee, sizeof(ee));
        snprintf(json, sizeof(json), "{\"ok\":%s,\"tool\":\"%s\",\"persisted\":%s,\"error\":\"%s\"}",
                 (rc == 0) ? "true" : "false", et, (rc == 0) ? "true" : "false", ee);
        return write_http_json(resp_buf, resp_cap, (rc == 0) ? 200 : 400, (rc == 0) ? "OK" : "Bad Request", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/skills/forget") == 0) {
        char sname[64] = {0}, tname[64] = {0};
        if (!json_get_string(body, "name", sname, sizeof(sname))) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_name\"}");
        }
        if (strncmp(sname, "skill_", 6) == 0) snprintf(tname, sizeof(tname), "%.63s", sname);
        else snprintf(tname, sizeof(tname), "skill_%.50s", sname);
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_skills_demote_tool(&d->skills, sname);
        daemon_unregister_dynamic_tool(d, tname);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, (rc == 0) ? 200 : 404, (rc == 0) ? "OK" : "Not Found",
                               (rc == 0) ? "{\"removed\":true}" : "{\"error\":\"tool_not_found\"}");
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/profile") == 0) {
        snprintf(json, sizeof(json), "{\"profile\":\"%s\",\"auto_approve\":%s}",
                 d->harness_profile, d->harness.auto_approve ? "true" : "false");
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/profile") == 0) {
        char prof[16] = {0};
        if (!json_get_string(body, "profile", prof, sizeof(prof)) ||
            (strcmp(prof, "observe") != 0 && strcmp(prof, "supervised") != 0 && strcmp(prof, "delegated") != 0)) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"invalid_profile\",\"allowed\":[\"observe\",\"supervised\",\"delegated\"]}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        snprintf(d->harness_profile, sizeof(d->harness_profile), "%s", prof);
        d->harness.auto_approve = (strcmp(prof, "delegated") == 0) ? 1 : 0;
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        snprintf(json, sizeof(json), "{\"profile\":\"%s\",\"auto_approve\":%s}",
                 d->harness_profile, d->harness.auto_approve ? "true" : "false");
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/tokens") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)lila_tokens_json(&d->tokens, lila_hal_now_ms(), json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/tokens/issue") == 0) {
        char tool[64] = {0}, target[128] = "*", note[96] = "", principal[LILA_TOKEN_PRINCIPAL_CAP] = "owner";
        if (!json_get_string(body, "tool", tool, sizeof(tool)) || !tool[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_tool\"}");
        }
        (void)json_get_string(body, "target", target, sizeof(target));
        (void)json_get_string(body, "note", note, sizeof(note));
        if (json_get_string(body, "principal", principal, sizeof(principal)) && principal[0]) {
            /* principals are short labels; reject control chars/tabs */
            for (char *pp = principal; *pp; ++pp) {
                if (*pp == '\t' || *pp == '\n' || *pp == '\r' || (unsigned char)*pp < 0x20) {
                    return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"invalid_principal\"}");
                }
            }
        } else {
            snprintf(principal, sizeof(principal), "owner");
        }
        int ttl = json_get_int(body, "ttl_seconds", 300);
        int max_uses = json_get_int(body, "max_uses", 0);
        if (ttl <= 0) ttl = 300;
        char tid[LILA_TOKEN_ID_CAP] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int irc = lila_tokens_issue_for(&d->tokens, principal, tool, target, note, (uint64_t)ttl * 1000ULL,
                                        max_uses, lila_hal_now_ms(), tid);
        if (irc == 0 && d->tokens_path[0]) (void)lila_tokens_save(&d->tokens, d->tokens_path);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (irc != 0) return write_http_json(resp_buf, resp_cap, 507, "Insufficient Storage",
                                             "{\"error\":\"token_store_full\"}");
        snprintf(json, sizeof(json),
                 "{\"issued\":true,\"id\":\"%s\",\"principal\":\"%s\",\"tool\":\"%s\",\"target\":\"%s\","
                 "\"ttl_seconds\":%d,\"max_uses\":%d,\"signed\":true}",
                 tid, principal, tool, target, ttl, max_uses);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/tokens/revoke") == 0) {
        char id[LILA_TOKEN_ID_CAP] = "all", principal[LILA_TOKEN_PRINCIPAL_CAP] = "";
        (void)json_get_string(body, "id", id, sizeof(id));
        (void)json_get_string(body, "principal", principal, sizeof(principal));
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int revoked = lila_tokens_revoke_for(&d->tokens, principal[0] ? principal : NULL, id);
        if (revoked > 0 && d->tokens_path[0]) (void)lila_tokens_save(&d->tokens, d->tokens_path);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        snprintf(json, sizeof(json), "{\"revoked\":%d,\"id\":\"%s\",\"principal\":\"%s\"}",
                 revoked, id, principal[0] ? principal : "*");
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/ledger") == 0) {
        char run_filter[40] = {0}, verdict_filter[24] = {0};
        const char *rq = strstr(req_buf, "run_id=");
        if (rq) {
            rq += 7;
            size_t i = 0;
            while (*rq && *rq != '&' && *rq != ' ' && *rq != '\r' && i + 1 < sizeof(run_filter)) run_filter[i++] = *rq++;
            run_filter[i] = '\0';
        }
        const char *vq = strstr(req_buf, "verdict=");
        if (vq) {
            vq += 8;
            size_t i = 0;
            while (*vq && *vq != '&' && *vq != ' ' && *vq != '\r' && i + 1 < sizeof(verdict_filter)) verdict_filter[i++] = *vq++;
            verdict_filter[i] = '\0';
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)lila_ledger_json(&d->ledger, run_filter[0] ? run_filter : NULL,
                               verdict_filter[0] ? verdict_filter : NULL, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/trajectory") == 0) {
        char run_id[40] = {0};
        const char *rq = strstr(req_buf, "run_id=");
        if (rq) {
            rq += 7;
            size_t i = 0;
            while (*rq && *rq != '&' && *rq != ' ' && *rq != '\r' && i + 1 < sizeof(run_id)) run_id[i++] = *rq++;
            run_id[i] = '\0';
        }
        if (!run_id[0] || !d->traces_path[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_run_id\"}");
        }
        FILE *tf = fopen(d->traces_path, "rb");
        if (!tf) return write_http_json(resp_buf, resp_cap, 404, "Not Found", "{\"error\":\"traces_unavailable\"}");
        char needle[64];
        snprintf(needle, sizeof(needle), "\"run_id\":\"%s\"", run_id);
        size_t o = (size_t)snprintf(json, sizeof(json), "{\"run_id\":\"%s\",\"traces\":[", run_id);
        char line[2048];
        int first = 1, count = 0;
        while (fgets(line, sizeof(line), tf) && o + 2100 < sizeof(json)) {
            if (!strstr(line, needle)) continue;
            size_t ll = strlen(line);
            while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = '\0';
            o += (size_t)snprintf(json + o, sizeof(json) - o, "%s%s", first ? "" : ",", line);
            first = 0;
            count++;
        }
        fclose(tf);
        snprintf(json + o, sizeof(json) - o, "],\"count\":%d}", count);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    /* ---- Nexora recursive harness: lila_evolve + protected lila_release ---- */
    /* ---- Nexora observer / trajectory replay endpoints ---- */
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/observer/summary") == 0) {
        char runs_dir[480] = {0};
        const char *home = getenv("HOME");
        if (home && home[0]) snprintf(runs_dir, sizeof(runs_dir), "%.400s/.local/share/lila/runs", home);
        if (!runs_dir[0]) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"runs_dir_unavailable\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_replay_summary_json(runs_dir, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc <= 0) {
            return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error", "{\"error\":\"observer_summary_failed\"}");
        }
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/observer/regression") == 0) {
        char runs_dir[480] = {0};
        const char *home = getenv("HOME");
        if (home && home[0]) snprintf(runs_dir, sizeof(runs_dir), "%.400s/.local/share/lila/runs", home);
        if (!runs_dir[0]) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"runs_dir_unavailable\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_replay_regression_json(runs_dir, 20, 0.15, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc <= 0) {
            return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error", "{\"error\":\"regression_check_failed\"}");
        }
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/eval/behavior") == 0) {
        if (!d->infer || !lila_infer_is_ready(d->infer)) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"inference_not_ready\"}");
        }
        LilaInferInfo imeta;
        lila_infer_get_info(d->infer, &imeta);
        const char *prompts[2] = {
            "What is 9 + 4? Reply with just the number.",
            "Say OK in one word."
        };
        const char *expects[2] = { "13", "ok" };
        int passed = 0;
        char probes_j[2048];
        size_t po = (size_t)snprintf(probes_j, sizeof(probes_j), "[");
        for (int pi = 0; pi < 2; ++pi) {
            LilaContextWindow ectx;
            lila_context_init(&ectx);
            LilaInferParams ep;
            memset(&ep, 0, sizeof(ep));
            ep.max_new_tokens = 32u;
            ep.temperature = 0.0f;
            ep.enable_tools = 0;
            LilaInferResult er;
            memset(&er, 0, sizeof(er));
            char ebuf[512] = {0};
            er.text = ebuf;
            er.text_cap = sizeof(ebuf);
            int irc = lila_infer_chat(d->infer, &ectx, prompts[pi], &ep, NULL, NULL, NULL, &er);
            int ok = 0;
            if (irc == 0 && ebuf[0]) {
                char low[512];
                size_t k = 0;
                for (; ebuf[k] && k + 1 < sizeof(low); ++k) low[k] = (char)tolower((unsigned char)ebuf[k]);
                low[k] = '\0';
                if (strstr(low, expects[pi]) != NULL) ok = 1;
            }
            if (ok) passed++;
            char eout[768];
            json_escape(ebuf, eout, sizeof(eout));
            po += (size_t)snprintf(probes_j + po, sizeof(probes_j) - po,
                                   "%s{\"probe\":%d,\"ok\":%s,\"expected\":\"%s\",\"output\":\"%s\"}",
                                   pi ? "," : "", pi + 1, ok ? "true" : "false", expects[pi], eout);
        }
        snprintf(probes_j + po, sizeof(probes_j) - po, "]");
        snprintf(json, sizeof(json),
                 "{\"provider\":\"%s\",\"model\":\"%s\",\"passed\":%d,\"total\":2,\"score_pct\":%.1f,\"probes\":%s}",
                 imeta.provider, imeta.model_name, passed, (double)passed * 50.0, probes_j);
        {
            const char *home = getenv("HOME");
            if (home && home[0]) {
                char bpath[512];
                snprintf(bpath, sizeof(bpath), "%.420s/.local/share/lila/runs/behavior_eval.jsonl", home);
                ensure_parent_dir_path(bpath);
                FILE *bf = fopen(bpath, "ab");
                if (bf) {
                    fprintf(bf, "{\"ts_ms\":%llu,\"provider\":\"%s\",\"model\":\"%s\",\"passed\":%d,\"total\":2,\"score_pct\":%.1f}\n",
                            (unsigned long long)lila_hal_now_ms(), imeta.provider, imeta.model_name, passed, (double)passed * 50.0);
                    fclose(bf);
                }
            }
        }
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/eval/history") == 0) {
        const char *home = getenv("HOME");
        char bpath[512] = {0};
        if (home && home[0]) snprintf(bpath, sizeof(bpath), "%.420s/.local/share/lila/runs/behavior_eval.jsonl", home);
        char lines[20][512];
        int cnt = 0;
        if (bpath[0]) {
            FILE *bf = fopen(bpath, "rb");
            if (bf) {
                char ln[512];
                while (fgets(ln, sizeof(ln), bf)) {
                    size_t l = strlen(ln);
                    while (l > 0 && (ln[l - 1] == '\n' || ln[l - 1] == '\r')) ln[--l] = '\0';
                    if (l < 2 || ln[0] != '{') continue;
                    snprintf(lines[cnt % 20], sizeof(lines[0]), "%s", ln);
                    cnt++;
                }
                fclose(bf);
            }
        }
        size_t jo = (size_t)snprintf(json, sizeof(json), "{\"count\":%d,\"runs\":[", cnt < 20 ? cnt : 20);
        int start = (cnt > 20) ? (cnt - 20) : 0;
        int first = 1;
        for (int i = start; i < cnt && jo + 540 < sizeof(json); ++i) {
            jo += (size_t)snprintf(json + jo, sizeof(json) - jo, "%s%s", first ? "" : ",", lines[i % 20]);
            first = 0;
        }
        snprintf(json + jo, sizeof(json) - jo, "]}");
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/evolve/diagnose-from-observer") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"evolve_unavailable\"}");
        }
        char runs_dir[480] = {0};
        const char *home = getenv("HOME");
        if (home && home[0]) snprintf(runs_dir, sizeof(runs_dir), "%.400s/.local/share/lila/runs", home);
        if (!runs_dir[0]) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"runs_dir_unavailable\"}");
        }
        char hypothesis[512] = {0};
        (void)json_get_string(body, "hypothesis", hypothesis, sizeof(hypothesis));
        char pid[LE_ID_CAP] = {0}, err[160] = {0}, cluster[160] = {0}, comp[LE_COMPONENT_CAP] = {0}, evidence[1024] = {0};
        int nfail = 0, rc = -1;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        LilaReplaySummary rs;
        memset(&rs, 0, sizeof(rs));
        if (lila_replay_analyze(runs_dir, &rs) == 0) {
            nfail = rs.trace_error + rs.trace_denied + rs.ledger_by_verdict_unverified +
                    rs.ledger_by_verdict_contradicted + rs.clocks_failed;
            if (nfail > 0 && (rs.top_component[0] || rs.clocks_failed > 0)) {
                if (rs.top_component[0]) {
                    snprintf(cluster, sizeof(cluster), "%.80s:%s", rs.top_cluster, rs.top_component);
                    snprintf(comp, sizeof(comp), "%s", rs.top_component);
                    snprintf(evidence, sizeof(evidence), "%s", rs.top_evidence);
                } else {
                    snprintf(cluster, sizeof(cluster), "turn_infer:clock_failures");
                    snprintf(comp, sizeof(comp), "%s", "harness.recovery");
                    snprintf(evidence, sizeof(evidence), "blue_knight:failed_clocks=%d", rs.clocks_failed);
                }
                if (!hypothesis[0]) {
                    char tname[80];
                    if (rs.top_component[0])
                        snprintf(tname, sizeof(tname), "%s", rs.top_tool[0] ? rs.top_tool : "tool");
                    else
                        snprintf(tname, sizeof(tname), "turn_infer");
                    snprintf(hypothesis, sizeof(hypothesis),
                             "Recorded failures cluster on %s (%d events); add guidance or recovery handling.",
                             tname, rs.top_component[0] ? rs.top_cluster_count : rs.clocks_failed);
                }
                rc = lila_evolve_diagnose(d->evolve, cluster, evidence, comp, hypothesis, pid, err, sizeof(err));
            } else if (nfail == 0) {
                snprintf(err, sizeof(err), "no_recorded_failures");
            } else {
                snprintf(err, sizeof(err), "no_dominant_cluster");
            }
        } else {
            snprintf(err, sizeof(err), "replay_analyze_failed");
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            snprintf(json, sizeof(json),
                     "{\"error\":\"diagnose_from_observer_failed\",\"detail\":\"%s\",\"recorded_failures\":%d}",
                     err[0] ? err : "unknown", nfail);
            return write_http_json(resp_buf, resp_cap, (nfail == 0) ? 409 : 422, "Conflict", json);
        }
        snprintf(json, sizeof(json),
                 "{\"proposal_id\":\"%s\",\"state\":\"proposed\",\"failure_cluster\":\"%s\","
                 "\"proposed_component\":\"%s\",\"evidence_ids\":\"%s\",\"recorded_failures\":%d}",
                 pid, cluster, comp, evidence, nfail);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/evolve/status") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int erc = lila_evolve_json(d->evolve, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (erc <= 0) {
            return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error",
                                   "{\"error\":\"evolve_status_failed\"}");
        }
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/evolve/diagnose") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
        char cluster[256] = {0}, evidence[1024] = {0}, comp[LE_COMPONENT_CAP] = {0}, hyp[512] = {0};
        if (!json_get_string(body, "failure_cluster", cluster, sizeof(cluster)) || !cluster[0] ||
            !json_get_string(body, "hypothesis", hyp, sizeof(hyp)) || !hyp[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"missing_failure_cluster_or_hypothesis\"}");
        }
        (void)json_get_string_or_array(body, "evidence_ids", evidence, sizeof(evidence));
        (void)json_get_string(body, "proposed_component", comp, sizeof(comp));
        char pid[LE_ID_CAP] = {0}, err[128] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_evolve_diagnose(d->evolve, cluster, evidence, comp[0] ? comp : NULL,
                                      hyp, pid, err, sizeof(err));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            snprintf(json, sizeof(json), "{\"error\":\"diagnose_failed\",\"detail\":\"%s\"}",
                     err[0] ? err : "unknown");
            return write_http_json(resp_buf, resp_cap, 409, "Conflict", json);
        }
        snprintf(json, sizeof(json), "{\"proposal_id\":\"%s\",\"state\":\"proposed\"}", pid);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/evolve/candidates") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
        char prop[LE_ID_CAP] = {0}, kind_s[32] = {0}, comp[LE_COMPONENT_CAP] = {0};
        char base[LE_ID_CAP] = {0}, cpath[LE_PATH_CAP] = {0};
        if (!json_get_string(body, "proposal_id", prop, sizeof(prop)) || !prop[0] ||
            !json_get_string(body, "kind", kind_s, sizeof(kind_s)) || !kind_s[0] ||
            !json_get_string(body, "component_id", comp, sizeof(comp)) || !comp[0] ||
            !json_get_string(body, "base_version", base, sizeof(base)) || !base[0] ||
            !json_get_string(body, "candidate_path", cpath, sizeof(cpath)) || !cpath[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"missing_candidate_fields\"}");
        }
        int kind_ok = 0;
        LilaEvolveKind kind = evolve_kind_from_str(kind_s, &kind_ok);
        if (!kind_ok) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"invalid_kind\"}");
        }
        char cid[LE_ID_CAP] = {0}, err[160] = {0}, cdigest[LE_DIGEST_CAP] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_evolve_candidate_create(d->evolve, prop, kind, comp, base, cpath,
                                              cid, err, sizeof(err));
        if (rc == 0) {
            const LilaCandidate *cc = lila_evolve_find_candidate(d->evolve, cid);
            if (cc) snprintf(cdigest, sizeof(cdigest), "%s", cc->candidate_digest);
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            snprintf(json, sizeof(json), "{\"error\":\"candidate_failed\",\"detail\":\"%s\"}",
                     err[0] ? err : "unknown");
            return write_http_json(resp_buf, resp_cap, 409, "Conflict", json);
        }
        snprintf(json, sizeof(json),
                 "{\"candidate_id\":\"%s\",\"candidate_digest\":\"%s\",\"state\":\"isolated\"}",
                 cid, cdigest);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/evolve/evaluate") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
        char cid[LE_ID_CAP] = {0}, cmd[400] = {0};
        if (!json_get_string(body, "candidate_id", cid, sizeof(cid)) || !cid[0] ||
            !json_get_string(body, "eval_cmd", cmd, sizeof(cmd)) || !cmd[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"missing_candidate_id_or_eval_cmd\"}");
        }
        LilaEvalRecord ev;
        memset(&ev, 0, sizeof(ev));
        char err[160] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_evolve_evaluate(d->evolve, cid, cmd, &ev, err, sizeof(err));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            snprintf(json, sizeof(json), "{\"error\":\"evaluate_failed\",\"detail\":\"%s\"}",
                     err[0] ? err : "unknown");
            return write_http_json(resp_buf, resp_cap, 409, "Conflict", json);
        }
        snprintf(json, sizeof(json),
                 "{\"eval_id\":\"%s\",\"verdict\":\"%s\",\"tests\":{\"total\":%d,\"passed\":%d,\"failed\":%d},"
                 "\"regression_delta\":%.6f,\"eval_digest\":\"%s\",\"eval_suite_digest\":\"%s\","
                 "\"environment_digest\":\"%s\",\"eval_run_id\":\"%s\"}",
                 ev.eval_id, evolve_verdict_str(ev.verdict), ev.tests_total, ev.tests_passed,
                 ev.tests_failed, ev.regression_delta, ev.eval_digest, ev.eval_suite_digest,
                 ev.environment_digest, ev.eval_run_id);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/evolve/evaluate-c-patch") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
        char cid[LE_ID_CAP] = {0}, src_dir[LE_PATH_CAP] = {0}, rel_path[256] = {0}, mtarget[64] = {0};
        if (!json_get_string(body, "candidate_id", cid, sizeof(cid)) || !cid[0] ||
            !json_get_string(body, "target_rel_path", rel_path, sizeof(rel_path)) || !rel_path[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"missing_candidate_id_or_target_rel_path\"}");
        }
        (void)json_get_string(body, "source_native_dir", src_dir, sizeof(src_dir));
        if (!src_dir[0]) {
            const char *env_dir = getenv("LILA_NATIVE_DIR");
            snprintf(src_dir, sizeof(src_dir), "%s", (env_dir && env_dir[0]) ? env_dir : ".");
        }
        (void)json_get_string(body, "make_target", mtarget, sizeof(mtarget));
        LilaEvalRecord ev;
        memset(&ev, 0, sizeof(ev));
        char err[160] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_evolve_evaluate_c_patch(d->evolve, cid, src_dir, rel_path,
                                              mtarget[0] ? mtarget : "test-new",
                                              &ev, err, sizeof(err));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            snprintf(json, sizeof(json), "{\"error\":\"c_patch_eval_failed\",\"detail\":\"%s\"}",
                     err[0] ? err : "unknown");
            return write_http_json(resp_buf, resp_cap, 409, "Conflict", json);
        }
        snprintf(json, sizeof(json),
                 "{\"eval_id\":\"%s\",\"verdict\":\"%s\",\"tests\":{\"total\":%d,\"passed\":%d,\"failed\":%d},"
                 "\"regression_delta\":%.6f,\"eval_digest\":\"%s\",\"eval_suite_digest\":\"%s\","
                 "\"environment_digest\":\"%s\",\"eval_run_id\":\"%s\"}",
                 ev.eval_id, evolve_verdict_str(ev.verdict), ev.tests_total, ev.tests_passed,
                 ev.tests_failed, ev.regression_delta, ev.eval_digest, ev.eval_suite_digest,
                 ev.environment_digest, ev.eval_run_id);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/cua/trace") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        size_t o = (size_t)snprintf(json, sizeof(json), "{\"count\":%d,\"traces\":[", d->cua_trace_count);
        int start = (d->cua_trace_count < 32) ? 0 : (d->cua_trace_head % 32);
        for (int i = 0; i < d->cua_trace_count && o + 640 < sizeof(json); ++i) {
            int idx = (start + i) % 32;
            char eact[96], etgt[192], epfg[160], eqfg[160], eev[320];
            json_escape(d->cua_trace[idx].action, eact, sizeof(eact));
            json_escape(d->cua_trace[idx].target, etgt, sizeof(etgt));
            json_escape(d->cua_trace[idx].pre_fg, epfg, sizeof(epfg));
            json_escape(d->cua_trace[idx].post_fg, eqfg, sizeof(eqfg));
            json_escape(d->cua_trace[idx].evidence, eev, sizeof(eev));
            o += (size_t)snprintf(json + o, sizeof(json) - o,
                "%s{\"seq\":%llu,\"ts_ms\":%llu,\"state\":\"%s\",\"action\":\"%s\","
                "\"target\":\"%s\",\"unsafe_to_repeat\":%s,\"pre_frame_seq\":%llu,"
                "\"post_frame_seq\":%llu,\"width\":%d,\"height\":%d,\"dpi\":%d,"
                "\"dhash_hamming\":%d,\"pre_fg\":\"%s\",\"post_fg\":\"%s\",\"evidence\":\"%s\"}",
                i ? "," : "",
                (unsigned long long)d->cua_trace[idx].seq,
                (unsigned long long)d->cua_trace[idx].ts_ms,
                d->cua_trace[idx].state, eact, etgt,
                d->cua_trace[idx].unsafe_to_repeat ? "true" : "false",
                (unsigned long long)d->cua_trace[idx].pre_frame_seq,
                (unsigned long long)d->cua_trace[idx].post_frame_seq,
                d->cua_trace[idx].width, d->cua_trace[idx].height, d->cua_trace[idx].dpi,
                d->cua_trace[idx].dhash_hamming, epfg, eqfg, eev);
        }
        snprintf(json + o, sizeof(json) - o, "]}");
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/evolve/reviews") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_evolve_reviews_json(d->evolve, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc <= 0) {
            return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error",
                                   "{\"error\":\"reviews_read_failed\"}");
        }
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/evolve/proposals") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_evolve_proposals_json(d->evolve, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc <= 0) {
            return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error",
                                   "{\"error\":\"proposals_read_failed\"}");
        }
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/evolve/proposals/decide") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
        char pid[64] = {0}, dec[32] = {0}, err[128] = {0};
        if (!json_get_string(body, "id", pid, sizeof(pid)) || !pid[0] ||
            !json_get_string(body, "decision", dec, sizeof(dec)) || !dec[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"missing_id_or_decision\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_evolve_decide_proposal(d->evolve, pid, dec, err, sizeof(err));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            snprintf(json, sizeof(json), "{\"ok\":false,\"error\":\"%s\"}", err[0] ? err : "decide_failed");
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", json);
        }
        snprintf(json, sizeof(json), "{\"ok\":true,\"id\":\"%s\",\"decision\":\"%s\"}", pid, dec);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/evolve/review") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
        LilaTaskReviewInput rin;
        memset(&rin, 0, sizeof(rin));
        if (!json_get_string(body, "objective", rin.objective, sizeof(rin.objective)) || !rin.objective[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"missing_objective\"}");
        }
        (void)json_get_string(body, "outcome", rin.outcome, sizeof(rin.outcome));
        (void)json_get_string(body, "last_failure", rin.last_failure, sizeof(rin.last_failure));
        (void)json_get_string(body, "trace_summary", rin.trace_summary, sizeof(rin.trace_summary));
        (void)json_get_string(body, "model_reflection", rin.model_reflection, sizeof(rin.model_reflection));
        int iv = 0;
        iv = json_get_int(body, "rounds", 0); if (iv > 0) rin.rounds = (unsigned)iv;
        iv = json_get_int(body, "max_rounds", 0); if (iv > 0) rin.max_rounds = (unsigned)iv;
        iv = json_get_int(body, "recoveries", 0); if (iv > 0) rin.recoveries = (unsigned)iv;
        iv = json_get_int(body, "max_recoveries", 0); if (iv > 0) rin.max_recoveries = (unsigned)iv;
        iv = json_get_int(body, "cooldown_ms", 0);
        uint64_t cd = (iv > 0) ? (uint64_t)iv : 0ULL;
        LilaTaskReviewResult rout;
        char err[160] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_evolve_post_task_review(d->evolve, &rin, cd, &rout, err, sizeof(err));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            snprintf(json, sizeof(json), "{\"error\":\"review_failed\",\"detail\":\"%s\"}",
                     err[0] ? err : "unknown");
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", json);
        }
        char esum[700];
        json_escape(rout.summary, esum, sizeof(esum));
        snprintf(json, sizeof(json),
                 "{\"review_id\":\"%s\",\"triggered\":%s,\"proposal_id\":\"%s\","
                 "\"skip_reason\":\"%s\",\"summary\":\"%s\"}",
                 rout.review_id, rout.triggered ? "true" : "false", rout.proposal_id,
                 rout.skip_reason, esum);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/evolve/request-promotion") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
        char cid[LE_ID_CAP] = {0}, eid[LE_ID_CAP] = {0}, scope[32] = {0};
        if (!json_get_string(body, "candidate_id", cid, sizeof(cid)) || !cid[0] ||
            !json_get_string(body, "eval_id", eid, sizeof(eid)) || !eid[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"missing_candidate_id_or_eval_id\"}");
        }
        (void)json_get_string(body, "scope", scope, sizeof(scope));
        int expire_s = json_get_int(body, "expire_seconds", 300);
        if (expire_s < 30) expire_s = 30;
        if (expire_s > 3600) expire_s = 3600;
        LilaApprovalBinding b;
        memset(&b, 0, sizeof(b));
        char ticket[LE_ID_CAP] = {0}, bhash[LE_DIGEST_CAP] = {0};
        char err[160] = {0};
        char brief_json[4096];
        brief_json[0] = '\0';
        int rc = -1, missing = 0;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        const LilaCandidate *cc = lila_evolve_find_candidate(d->evolve, cid);
        const LilaEvalRecord *ee = lila_evolve_find_eval(d->evolve, eid);
        if (!cc || !ee) {
            missing = 1;
        } else {
            if (!scope[0]) snprintf(scope, sizeof(scope), "%s", evolve_scope_for_kind(cc->kind));
            char nonce[33];
            evolve_new_nonce(nonce);
            /* Approval expiry is wall-clock time (matched by lila_evolve's
               standalone time(NULL) checks, not the monotonic HAL clock). */
            uint64_t expires = (uint64_t)time(NULL) * 1000ULL + (uint64_t)expire_s * 1000ULL;
            if (lila_evolve_binding_build(cc, ee, scope, expires, "owner", nonce, &b, bhash) != 0) {
                snprintf(err, sizeof(err), "binding_build_failed");
            } else if (lila_evolve_request_promotion(d->evolve, cid, eid, &b, bhash, ticket,
                                                     err, sizeof(err)) != 0) {
                if (!err[0]) snprintf(err, sizeof(err), "request_promotion_failed");
            } else {
                if (lila_evolve_promotion_brief_json(d->evolve, cid, eid, scope,
                                                     brief_json, sizeof(brief_json)) < 0) {
                    brief_json[0] = '\0';
                }
                rc = 0;
            }
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (missing) {
            return write_http_json(resp_buf, resp_cap, 404, "Not Found",
                                   "{\"error\":\"candidate_or_eval_not_found\"}");
        }
        if (rc != 0) {
            snprintf(json, sizeof(json), "{\"error\":\"request_promotion_failed\",\"detail\":\"%s\"}",
                     err[0] ? err : "unknown");
            return write_http_json(resp_buf, resp_cap, 409, "Conflict", json);
        }
        snprintf(json, sizeof(json),
                 "{\"ticket_id\":\"%s\",\"binding_hash\":\"%s\",\"binding\":{"
                 "\"candidate_digest\":\"%s\",\"target_component\":\"%s\","
                 "\"evaluation_digest\":\"%s\",\"evaluation_result\":\"%s\","
                 "\"deployment_scope\":\"%s\",\"approval_nonce\":\"%s\","
                 "\"expires_ms\":%llu,\"owner_identity\":\"%s\"},\"brief\":%s}",
                 ticket, bhash, b.candidate_digest, b.target_component, b.evaluation_digest,
                 b.evaluation_result, b.deployment_scope, b.approval_nonce,
                 (unsigned long long)b.expires_ms, b.owner_identity,
                 brief_json[0] ? brief_json : "null");
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/evolve/promote") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
        char ticket[LE_ID_CAP] = {0}, phrase[LILA_OIA_MAX_PHRASE + 1] = {0};
        if (!json_get_string(body, "ticket_id", ticket, sizeof(ticket)) || !ticket[0] ||
            !json_get_string(body, "phrase", phrase, sizeof(phrase))) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"missing_ticket_id_or_phrase\"}");
        }
        char version[LE_ID_CAP] = {0}, err[160] = {0};
        LilaOiaStatus ost;
        int rc = -1;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        ost = lila_oia_verify(&d->oia, phrase, lila_hal_now_ms());
        if (ost == LILA_OIA_OK) {
            rc = lila_evolve_promote(d->evolve, ticket, d->release_root, 1, version, err, sizeof(err));
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        lila_secure_zero(phrase, sizeof(phrase));
        if (ost == LILA_OIA_ERR_LOCKED_OUT) {
            return write_http_json(resp_buf, resp_cap, 429, "Too Many Requests",
                                   "{\"verified\":false,\"error\":\"locked_out\"}");
        }
        if (ost != LILA_OIA_OK) {
            return write_http_json(resp_buf, resp_cap, 403, "Forbidden",
                                   "{\"promoted\":false,\"error\":\"owner_verification_failed\"}");
        }
        if (rc != 0) {
            snprintf(json, sizeof(json), "{\"promoted\":false,\"error\":\"%s\"}",
                     err[0] ? err : "promotion_failed");
            return write_http_json(resp_buf, resp_cap, 409, "Conflict", json);
        }
        snprintf(json, sizeof(json), "{\"promoted\":true,\"version\":\"%s\"}", version);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/harness/evolve/rollback") == 0) {
        char comp[LILA_REL_COMPONENT_CAP] = {0}, target[LILA_REL_VERSION_CAP] = {0};
        char phrase[LILA_OIA_MAX_PHRASE + 1] = {0};
        if (!json_get_string(body, "component_id", comp, sizeof(comp)) || !comp[0] ||
            !json_get_string(body, "phrase", phrase, sizeof(phrase))) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"missing_component_id_or_phrase\"}");
        }
        (void)json_get_string(body, "target_version", target, sizeof(target));
        char err[160] = {0}, from_v[LILA_REL_VERSION_CAP] = {0}, to_v[LILA_REL_VERSION_CAP] = {0};
        LilaOiaStatus ost;
        int rc = -1;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        ost = lila_oia_verify(&d->oia, phrase, lila_hal_now_ms());
        if (ost == LILA_OIA_OK && d->release_root[0]) {
            (void)lila_release_last_known_good(d->release_root, comp, from_v);
            rc = lila_release_rollback(d->release_root, comp, target[0] ? target : NULL,
                                       "oia:verified", err, sizeof(err));
            if (rc == 0) {
                (void)lila_release_last_known_good(d->release_root, comp, to_v);
                if (d->evolve) {
                    (void)lila_evolve_record_rollback(d->evolve, comp, from_v, to_v, NULL, 0);
                }
            }
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        lila_secure_zero(phrase, sizeof(phrase));
        if (ost == LILA_OIA_ERR_LOCKED_OUT) {
            return write_http_json(resp_buf, resp_cap, 429, "Too Many Requests",
                                   "{\"verified\":false,\"error\":\"locked_out\"}");
        }
        if (ost != LILA_OIA_OK) {
            return write_http_json(resp_buf, resp_cap, 403, "Forbidden",
                                   "{\"rolled_back\":false,\"error\":\"owner_verification_failed\"}");
        }
        if (rc != 0) {
            snprintf(json, sizeof(json), "{\"rolled_back\":false,\"error\":\"%s\"}",
                     err[0] ? err : "rollback_failed");
            return write_http_json(resp_buf, resp_cap, 409, "Conflict", json);
        }
        snprintf(json, sizeof(json),
                 "{\"rolled_back\":true,\"component_id\":\"%s\",\"version\":\"%s\"}", comp, to_v);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/evolve/lineage") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
        char comp[LE_COMPONENT_CAP] = {0};
        const char *cq = strstr(req_buf, "component=");
        if (cq) {
            cq += 10;
            size_t i = 0;
            while (*cq && *cq != '&' && *cq != ' ' && *cq != '\r' && i + 1 < sizeof(comp)) comp[i++] = *cq++;
            comp[i] = '\0';
        }
        if (!comp[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_component\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_evolve_lineage_json(d->evolve, comp, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc <= 0) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"lineage_failed\"}");
        }
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/evolve/brief") == 0) {
        if (!d->evolve) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"evolve_unavailable\"}");
        }
        char cid[LE_ID_CAP] = {0}, eid[LE_ID_CAP] = {0}, scope[32] = {0};
        const char *cq = strstr(req_buf, "candidate_id=");
        if (cq) {
            cq += 13;
            size_t i = 0;
            while (*cq && *cq != '&' && *cq != ' ' && *cq != '\r' && i + 1 < sizeof(cid)) cid[i++] = *cq++;
            cid[i] = '\0';
        }
        const char *eq = strstr(req_buf, "eval_id=");
        if (eq) {
            eq += 8;
            size_t i = 0;
            while (*eq && *eq != '&' && *eq != ' ' && *eq != '\r' && i + 1 < sizeof(eid)) eid[i++] = *eq++;
            eid[i] = '\0';
        }
        const char *sq = strstr(req_buf, "scope=");
        if (sq) {
            sq += 6;
            size_t i = 0;
            while (*sq && *sq != '&' && *sq != ' ' && *sq != '\r' && i + 1 < sizeof(scope)) scope[i++] = *sq++;
            scope[i] = '\0';
        }
        if (!cid[0] || !eid[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request",
                                   "{\"error\":\"missing_candidate_id_or_eval_id\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_evolve_promotion_brief_json(d->evolve, cid, eid, scope, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc <= 0) {
            return write_http_json(resp_buf, resp_cap, 404, "Not Found",
                                   "{\"error\":\"candidate_or_eval_not_found\"}");
        }
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/release/status") == 0) {
        if (!d->release_root[0]) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable",
                                   "{\"error\":\"release_unavailable\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_release_status_json(d->release_root, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc <= 0) {
            return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error",
                                   "{\"error\":\"release_status_failed\"}");
        }
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/conversations/chunks") == 0) {
        if (!d->conversations) return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"conversations_unavailable\"}");
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)lila_conv_chunks_json(d->conversations, d->conv_thread, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/conversations/threads") == 0) {
        if (!d->conversations) return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"conversations_unavailable\"}");
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)lila_conv_threads_json(d->conversations, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/conversations/thread") == 0) {
        char th[48] = {0};
        if (!json_get_string(body, "thread", th, sizeof(th)) || !th[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_thread\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        snprintf(d->conv_thread, sizeof(d->conv_thread), "%s", th);
        d->active_chunk_id[0] = '\0';
        snprintf(d->conv_session, sizeof(d->conv_session), "session-%llu", (unsigned long long)lila_hal_now_ms());
        daemon_seed_chat_ctx_from_events(d);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        snprintf(json, sizeof(json), "{\"active_thread\":\"%s\",\"fresh_context\":true}", d->conv_thread);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/conversations/events") == 0) {
        if (!d->conversations) return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"conversations_unavailable\"}");
        char th[48] = {0};
        const char *tq = strstr(req_buf, "thread=");
        if (tq) {
            tq += 7;
            size_t i = 0;
            while (*tq && *tq != '&' && *tq != ' ' && *tq != '\r' && i + 1 < sizeof(th)) th[i++] = *tq++;
            th[i] = '\0';
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        if (!th[0]) snprintf(th, sizeof(th), "%s", d->conv_thread);
        (void)lila_conv_events_json(d->conversations, th, 50, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/conversations/context") == 0) {
        if (!d->conversations) return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"conversations_unavailable\"}");
        char qv[256] = {0}, ctx[4096] = {0}, ectx[8192] = {0};
        const char *qq = strstr(req_buf, "q=");
        if (qq) {
            qq += 2;
            size_t i = 0;
            while (*qq && *qq != '&' && *qq != ' ' && *qq != '\r' && i + 1 < sizeof(qv)) {
                if (*qq == '+') qv[i++] = ' ';
                else qv[i++] = *qq;
                qq++;
            }
            qv[i] = '\0';
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)lila_conv_reconstruct_context(d->conversations, d->conv_thread, qv, 500, ctx, sizeof(ctx));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        json_escape(ctx, ectx, sizeof(ectx));
        snprintf(json, sizeof(json), "{\"thread_id\":\"%s\",\"context\":\"%s\"}", d->conv_thread, ectx);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/conversations/extract") == 0) {
        if (!d->conversations) return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"conversations_unavailable\"}");
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)lila_conv_extract_candidates(d->conversations, d->conv_thread, 6, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/conversations/extract/commit") == 0) {
        if (!d->conversations || !d->ember) {
            return write_http_json(resp_buf, resp_cap, 503, "Service Unavailable", "{\"error\":\"conversations_or_ember_unavailable\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int committed = daemon_commit_extracted_memories_locked(d);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        snprintf(json, sizeof(json), "{\"ok\":true,\"committed\":%d}", committed);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/harness/journal") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        size_t jo = (size_t)snprintf(json, sizeof(json), "{\"count\":%d,\"changes\":[", d->change_count);
        for (int ci = 0; ci < d->change_count && jo + 512 < sizeof(json); ++ci) {
            char bt[64], bbf[192], baf[256];
            json_escape(d->changes[ci].target, bt, sizeof(bt));
            json_escape(d->changes[ci].before_state, bbf, sizeof(bbf));
            json_escape(d->changes[ci].after_state, baf, sizeof(baf));
            jo += (size_t)snprintf(json + jo, sizeof(json) - jo,
                                   "%s{\"seq\":%llu,\"tool\":\"%s\",\"target\":\"%s\",\"before\":\"%s\",\"after\":\"%s\",\"ok\":%s}",
                                   (ci > 0) ? "," : "",
                                   (unsigned long long)d->changes[ci].seq,
                                   d->changes[ci].tool, bt, bbf, baf,
                                   d->changes[ci].ok ? "true" : "false");
        }
        if (jo + 3 < sizeof(json)) { json[jo++] = ']'; json[jo++] = '}'; json[jo] = '\0'; }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/act/human_input") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_act_mark_human_input(&d->act, lila_hal_now_ms());
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"ok\":true}");
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/act/dispatch") == 0) {
        char dev[48] = "local", act[24] = "noop", txt[128] = {0};
        (void)json_get_string(body, "device_id", dev, sizeof(dev));
        (void)json_get_string(body, "action", act, sizeof(act));
        (void)json_get_string(body, "text", txt, sizeof(txt));
        int ax = json_get_int(body, "x", 0);
        int ay = json_get_int(body, "y", 0);
        const char *st = "preview";
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int arc = lila_act_record(&d->act, lila_hal_now_ms(), dev, act, ax, ay, txt, &st);
        if (arc == 1) {
            char msg[192];
            snprintf(msg, sizeof(msg), "Dry-run preview: %s on %s", act, dev);
            (void)emit_event_and_wake(d, "ui_control", "toast", msg);
        } else if (arc == 0 && strcmp(dev, "local") == 0) {
            char det[192];
            snprintf(det, sizeof(det), "%d,%d,%s", ax, ay, txt);
            (void)emit_event_and_wake(d, "os_act", act, det);
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (arc < 0) {
            snprintf(json, sizeof(json), "{\"ok\":false,\"status\":\"%s\"}", st);
            return write_http_json(resp_buf, resp_cap, 409, "Conflict", json);
        }
        if (arc == 0 && strcmp(dev, "local") != 0) {
            char pjson[256], out[4096] = {0};
            snprintf(pjson, sizeof(pjson), "{\"x\":%d,\"y\":%d,\"text\":\"%s\"}", ax, ay, txt);
#ifndef _WIN32
            pthread_mutex_lock(&d->state_mu);
#endif
            (void)lila_hub_edge_send_cmd(&d->hub, dev, act, pjson, out, sizeof(out));
#ifndef _WIN32
            pthread_mutex_unlock(&d->state_mu);
#endif
        }
        snprintf(json, sizeof(json), "{\"ok\":true,\"device_id\":\"%s\",\"action\":\"%s\",\"status\":\"%s\",\"dry_run\":%s}",
                 dev, act, st, (arc == 1) ? "true" : "false");
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/tasks/tick") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int emitted = lila_tasks_tick(&d->tasks, &d->hub);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        snprintf(json, sizeof(json), "{\"emitted\":%d}", emitted);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/traces") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_harness_traces_json(&d->harness, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strncmp(path, "/owner/approvals/", 17) == 0) {
        const char *id_start = path + 17;
        const char *dec_sfx = strstr(id_start, "/decision");
        if (!dec_sfx || dec_sfx == id_start || (size_t)(dec_sfx - id_start) >= 40) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"invalid_approval_path\"}");
        }
        char inv_id[40] = {0};
        memcpy(inv_id, id_start, (size_t)(dec_sfx - id_start));
        char decision[16] = {0};
        char phrase[LILA_OIA_MAX_PHRASE + 1] = {0};
        if (!json_get_string(body, "decision", decision, sizeof(decision)) ||
            !json_get_string(body, "phrase", phrase, sizeof(phrase))) {
            lila_secure_zero(phrase, sizeof(phrase));
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_decision_or_phrase\"}");
        }
        char exec_out[4096] = {0};
        char st_str[32] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_harness_decide_approval(&d->harness, &d->oia, inv_id, decision, phrase,
                                              exec_out, sizeof(exec_out), st_str, sizeof(st_str));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        lila_secure_zero(phrase, sizeof(phrase));
        if (rc == -3) {
            int code = (strcmp(st_str, "locked_out") == 0) ? 429 : 403;
            snprintf(json, sizeof(json), "{\"ok\":false,\"status\":\"%s\"}", st_str);
            return write_http_json(resp_buf, resp_cap, code, (code == 429) ? "Too Many Requests" : "Forbidden", json);
        }
        if (rc == -2) {
            return write_http_json(resp_buf, resp_cap, 404, "Not Found", "{\"ok\":false,\"status\":\"not_pending\"}");
        }
        char esc[6144];
        json_escape(exec_out, esc, sizeof(esc));
        snprintf(json, sizeof(json), "{\"ok\":%s,\"invocation_id\":\"%s\",\"status\":\"%s\",\"output\":\"%s\"}",
                 (rc == 0) ? "true" : "false", inv_id, st_str, esc);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/tools/invoke") == 0) {
        char tool[64] = {0};
        char target[256] = {0};
        char content[1024] = {0};
        if (!json_get_string(body, "tool", tool, sizeof(tool)) || !tool[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_tool\"}");
        }
        (void)json_get_string(body, "target", target, sizeof(target));
        (void)json_get_string(body, "content", content, sizeof(content));
        char exec_out[4096] = {0};
        char inv_id[40] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_harness_invoke(&d->harness, tool, target, content, exec_out, sizeof(exec_out), inv_id);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        char esc[6144];
        json_escape(exec_out, esc, sizeof(esc));
        if (rc == 1) {
            snprintf(json, sizeof(json),
                     "{\"status\":\"approval_pending\",\"tool\":\"%s\",\"invocation_id\":\"%s\"}",
                     tool, inv_id);
            return write_http_json(resp_buf, resp_cap, 202, "Accepted", json);
        }
        if (rc == -3) {
            snprintf(json, sizeof(json), "{\"status\":\"denied\",\"tool\":\"%s\",\"output\":\"%s\"}", tool, esc);
            return write_http_json(resp_buf, resp_cap, 403, "Forbidden", json);
        }
        snprintf(json, sizeof(json), "{\"status\":\"%s\",\"tool\":\"%s\",\"output\":\"%s\"}",
                 (rc == 0) ? "ok" : "error", tool, esc);
        return write_http_json(resp_buf, resp_cap, (rc == 0) ? 200 : 400, (rc == 0) ? "OK" : "Bad Request", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/voice/status") == 0) {
        if (d->voice_recording) {
            double el = (double)(lila_hal_now_ms() - d->voice_started_ms) / 1000.0;
            snprintf(json, sizeof(json),
                "{\"state\":\"recording\",\"session_id\":\"%s\",\"elapsed_seconds\":%.2f,\"error\":null}",
                d->voice_session_id, el);
        } else {
            snprintf(json, sizeof(json),
                "{\"state\":\"idle\",\"session_id\":null,\"elapsed_seconds\":null,\"error\":null}");
        }
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }

    if (strcmp(method, "POST") == 0 && strcmp(path, "/voice/start") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        if (d->voice_recording) {
#ifndef _WIN32
            pthread_mutex_unlock(&d->state_mu);
#endif
            return write_http_json(resp_buf, resp_cap, 409, "Conflict", "{\"error\":\"voice_session_busy\"}");
        }
        uint8_t r[8] = {0};
        (void)lila_hal_random_bytes(r, sizeof(r));
        snprintf(d->voice_session_id, sizeof(d->voice_session_id),
                 "vs_%02x%02x%02x%02x%02x%02x", r[0], r[1], r[2], r[3], r[4], r[5]);
        d->voice_recording  = 1;
        d->voice_started_ms = lila_hal_now_ms();
        snprintf(json, sizeof(json),
            "{\"state\":\"recording\",\"session_id\":\"%s\",\"elapsed_seconds\":0.0,\"error\":null}",
            d->voice_session_id);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }

    if (strcmp(method, "POST") == 0 && strcmp(path, "/voice/stop") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        char sid[48];
        snprintf(sid, sizeof(sid), "%s", d->voice_session_id);
        double el = d->voice_recording ? ((double)(lila_hal_now_ms() - d->voice_started_ms) / 1000.0) : 0.0;
        d->voice_recording = 0;
        d->voice_session_id[0] = '\0';
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        snprintf(json, sizeof(json),
            "{\"session_id\":\"%s\",\"transcript\":\"\",\"response\":\"\","
            "\"error\":\"Voice capture active (%.1fs); connect Parakeet ASR during vTalks setup to transcribe.\","
            "\"status\":{\"state\":\"idle\",\"session_id\":null,\"elapsed_seconds\":%.2f,\"error\":null},"
            "\"tool_results\":[],\"tool_results_omitted\":0}",
            sid, el, el);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }

    if (strcmp(method, "POST") == 0 && strcmp(path, "/voice/cancel") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        d->voice_recording = 0;
        d->voice_session_id[0] = '\0';
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK",
            "{\"state\":\"idle\",\"session_id\":null,\"error\":null}");
    }

    /* New Pure-C11 Hub, Device Coordinator, Sandbox, Sentinel, Perception & Workstation endpoints */
    if (strcmp(method, "GET") == 0 && strcmp(path, "/hub/status") == 0) {
        lila_hub_status_json(&d->hub, json, sizeof(json));
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/companion") == 0) {
        return write_http_ctype(resp_buf, resp_cap, 200, "OK",
                                "text/html; charset=utf-8", LILA_COMPANION_HTML);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/companion/manifest.json") == 0) {
        return write_http_ctype(resp_buf, resp_cap, 200, "OK",
                                "application/manifest+json; charset=utf-8", LILA_COMPANION_MANIFEST_JSON);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/hub/devices") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_hub_devices_json(&d->hub, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/hub/devices/touch") == 0) {
        char node_id[64] = {0}, route[24] = "local_offline";
        if (!json_get_string(body, "node_id", node_id, sizeof(node_id)) || !node_id[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_node_id\"}");
        }
        (void)json_get_string(body, "route", route, sizeof(route));
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_hub_touch_device(&d->hub, node_id, route);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            return write_http_json(resp_buf, resp_cap, 404, "Not Found",
                                   "{\"touched\":false,\"error\":\"device_not_found\"}");
        }
        snprintf(json, sizeof(json), "{\"touched\":true,\"node_id\":\"%s\",\"active_route\":\"%s\"}",
                 node_id, route);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/hub/devices/register") == 0) {
        char node_id[64] = {0}, dtype[32] = "device", lhost[64] = {0}, rhost[64] = {0};
        char tmode[24] = "auto", tok[64] = {0}, caps[128] = "status";
        char dname[64] = {0}, ddetails[128] = {0}, lmed[32] = {0}, lfreq[32] = {0};
        if (!json_get_string(body, "node_id", node_id, sizeof(node_id)) || !node_id[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_node_id\"}");
        }
        (void)json_get_string(body, "device_type", dtype, sizeof(dtype));
        (void)json_get_string(body, "local_host", lhost, sizeof(lhost));
        (void)json_get_string(body, "relay_host", rhost, sizeof(rhost));
        (void)json_get_string(body, "transport_mode", tmode, sizeof(tmode));
        (void)json_get_string(body, "auth_token", tok, sizeof(tok));
        (void)json_get_string(body, "capabilities", caps, sizeof(caps));
        (void)json_get_string(body, "device_name", dname, sizeof(dname));
        (void)json_get_string(body, "device_details", ddetails, sizeof(ddetails));
        (void)json_get_string(body, "link_medium", lmed, sizeof(lmed));
        (void)json_get_string(body, "link_freq", lfreq, sizeof(lfreq));
        int lport = json_get_int(body, "local_port", 0);
        int rport = json_get_int(body, "relay_port", 0);
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_hub_register_device(
            &d->hub, node_id, dtype, lhost, (uint16_t)(lport > 0 ? lport : 0),
            rhost, (uint16_t)(rport > 0 ? rport : 0), tmode, tok, caps
        );
        if (rc == 0 && (dname[0] || ddetails[0] || lmed[0] || lfreq[0])) {
            (void)lila_hub_set_device_meta(&d->hub, node_id, dname, ddetails, lmed, lfreq);
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"device_register_failed\"}");
        }
        snprintf(json, sizeof(json), "{\"registered\":true,\"node_id\":\"%s\"}", node_id);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/hub/devices/remove") == 0) {
        char node_id[64] = {0};
        if (!json_get_string(body, "node_id", node_id, sizeof(node_id)) || !node_id[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_node_id\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_hub_remove_device(&d->hub, node_id);
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            return write_http_json(resp_buf, resp_cap, 404, "Not Found", "{\"error\":\"device_not_found\"}");
        }
        snprintf(json, sizeof(json), "{\"removed\":true,\"node_id\":\"%s\"}", node_id);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/hub/devices/probe") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        (void)lila_hub_probe_devices(&d->hub);
        lila_hub_devices_json(&d->hub, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/hub/devices/cmd") == 0) {
        char node_id[64] = {0}, action[64] = {0}, params[512] = "{}";
        if (!json_get_string(body, "node_id", node_id, sizeof(node_id)) ||
            !json_get_string(body, "action", action, sizeof(action))) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_node_or_action\"}");
        }
        (void)json_get_string(body, "params_json", params, sizeof(params));
        char out[4096] = {0};
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_hub_edge_send_cmd(&d->hub, node_id, action, params, out, sizeof(out));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        char esc[6144];
        json_escape(out, esc, sizeof(esc));
        snprintf(json, sizeof(json), "{\"ok\":%s,\"node_id\":\"%s\",\"action\":\"%s\",\"response\":\"%s\"}",
                 (rc == 0) ? "true" : "false", node_id, action, esc);
        return write_http_json(resp_buf, resp_cap, (rc == 0) ? 200 : 502, (rc == 0) ? "OK" : "Bad Gateway", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/sensa/status") == 0) {
        lila_sensa_status_json(&d->sensa, json, sizeof(json));
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/sandbox/status") == 0) {
        lila_sandbox_status_json(&d->sandbox_iso, json, sizeof(json));
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/sentinel/triage") == 0) {
        LilaSentinelSnapshot snap;
        lila_sentinel_collect("/", &snap);
        lila_sentinel_json(&snap, json, sizeof(json));
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/workstation/tools") == 0) {
        lila_workstation_json(&d->workstation, json, sizeof(json));
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/perception/gesture") == 0) {
        char scope[32] = "screen_capture";
        (void)json_get_string(body, "scope", scope, sizeof(scope));
        char tok_hex[33] = {0};
        if (lila_perception_issue_gesture(&d->perception, scope, 30000u, tok_hex) != 0) {
            return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error", "{\"error\":\"gesture_failed\"}");
        }
        snprintf(json, sizeof(json), "{\"owner_gesture_token\":\"%s\",\"scope\":\"%s\"}", tok_hex, scope);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }

    /* Standalone Pure-C11 Capability Engine endpoints (separate from lila_hub!) */
    if (strcmp(method, "GET") == 0 && strcmp(path, "/capabilities/snapshot") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_cap_snapshot_json(&d->caps, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "GET") == 0 && strcmp(path, "/capabilities/audit") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        lila_cap_audit_json(&d->caps, json, sizeof(json));
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/capabilities/activate") == 0) {
        char cap_id[64] = {0};
        if (!json_get_string(body, "cap_id", cap_id, sizeof(cap_id)) || !cap_id[0]) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_cap_id\"}");
        }
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_cap_activate(&d->caps, cap_id, "owner", lila_hal_now_ms());
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc != 0) {
            return write_http_json(resp_buf, resp_cap, 404, "Not Found", "{\"error\":\"capability_not_found\"}");
        }
        snprintf(json, sizeof(json), "{\"activated\":true,\"cap_id\":\"%s\"}", cap_id);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/capabilities/reclaim") == 0) {
        char cap_id[64] = {0};
        int has_id = json_get_string(body, "cap_id", cap_id, sizeof(cap_id));
        int reclaimed = 0;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        if (has_id && cap_id[0]) {
            reclaimed = (lila_cap_deactivate(&d->caps, cap_id, "owner") == 0) ? 1 : 0;
        } else {
            reclaimed = lila_cap_reclaim_idle(&d->caps, lila_hal_now_ms(), 0);
        }
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        snprintf(json, sizeof(json), "{\"reclaimed\":%d}", reclaimed);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }
    if (strcmp(method, "POST") == 0 && strcmp(path, "/capabilities/register") == 0) {
        char cap_id[64] = {0}, tags[128] = {0}, tools[128] = {0}, instr[384] = {0};
        if (!json_get_string(body, "cap_id", cap_id, sizeof(cap_id)) ||
            !json_get_string(body, "instructions", instr, sizeof(instr))) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"missing_cap_fields\"}");
        }
        (void)json_get_string(body, "tags", tags, sizeof(tags));
        (void)json_get_string(body, "tools", tools, sizeof(tools));
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        int rc = lila_cap_register(&d->caps, LILA_CAP_SKILL, cap_id, tags, tools, instr, "owner");
#ifndef _WIN32
        pthread_mutex_unlock(&d->state_mu);
#endif
        if (rc == -2) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"prompt_injection_blocked\"}");
        }
        if (rc != 0) {
            return write_http_json(resp_buf, resp_cap, 400, "Bad Request", "{\"error\":\"register_failed\"}");
        }
        snprintf(json, sizeof(json), "{\"registered\":true,\"cap_id\":\"%s\"}", cap_id);
        return write_http_json(resp_buf, resp_cap, 200, "OK", json);
    }

    return write_http_json(resp_buf, resp_cap, 404, "Not Found", "{\"error\":\"not_found\"}");
}

/* ------------------------------------------------------------------------- */
/* 4. Live Socket + mTLS + Streaming SSE Server                              */
/* ------------------------------------------------------------------------- */

struct ConnIo {
    lila_sock_t  fd;
    LilaTlsConn *tls;
};

static int conn_read(ConnIo *io, void *buf, int cap) {
    if (io->tls) return lila_tls_read(io->tls, buf, cap);
    return (int)recv(io->fd, (char *)buf, (size_t)cap, 0);
}

static int conn_write(ConnIo *io, const void *buf, int len) {
    if (io->tls) return lila_tls_write(io->tls, buf, len);
    int sent = 0;
    while (sent < len) {
        int n = (int)send(io->fd, (const char *)buf + sent, (size_t)(len - sent), 0);
        if (n <= 0) return -1;
        sent += n;
    }
    return sent;
}

static void sse_on_token(const char *piece, size_t len, void *user_ctx) {
    (void)len;
    ConnIo *io = (ConnIo *)user_ctx;
    char esc[1024];
    char frame[1280];
    json_escape(piece, esc, sizeof(esc));
    int flen = snprintf(frame, sizeof(frame), "data: {\"type\":\"answer_delta\",\"delta\":\"%s\"}\n\n", esc);
    if (flen > 0) (void)conn_write(io, frame, flen);
}

#ifndef _WIN32
static int read_line_fd(int fd, char *buf, size_t cap) {
    size_t i = 0;
    while (i + 1 < cap) {
        char c = 0;
        ssize_t n = read(fd, &c, 1);
        if (n <= 0) return -1;
        if (c == '\n') { buf[i] = '\0'; return (int)i; }
        if (c != '\r') buf[i++] = c;
    }
    buf[i] = '\0';
    return (int)i;
}

static void reset_tts_server_locked(LilaDaemon *d) {
    if (d->tts_in_fd >= 0)  { close(d->tts_in_fd);  d->tts_in_fd = -1; }
    if (d->tts_out_fd >= 0) { close(d->tts_out_fd); d->tts_out_fd = -1; }
    if (d->tts_pid > 0) {
        int st = 0;
        (void)waitpid(d->tts_pid, &st, WNOHANG);
        d->tts_pid = -1;
    }
}

static int ensure_tts_server_locked(LilaDaemon *d) {
    if (d->tts_pid > 0 && d->tts_in_fd >= 0 && d->tts_out_fd >= 0) return 0;
    reset_tts_server_locked(d);
    int in_pipe[2], out_pipe[2];
    if (pipe(in_pipe) != 0) return -1;
    if (pipe(out_pipe) != 0) {
        close(in_pipe[0]); close(in_pipe[1]);
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(in_pipe[0]); close(in_pipe[1]);
        close(out_pipe[0]); close(out_pipe[1]);
        return -1;
    }
    if (pid == 0) {
        close(in_pipe[1]);
        close(out_pipe[0]);
        dup2(in_pipe[0], STDIN_FILENO);
        dup2(out_pipe[1], STDOUT_FILENO);
        close(in_pipe[0]);
        close(out_pipe[1]);
        const char *py = "/home/ticket/workspaces/lila/environment/vtalks_venv/bin/python3";
        const char *script = "/home/ticket/workspaces/lila/source/src/vtalks/tts_server.py";
        char *argv[] = { (char *)py, (char *)script, NULL };
        execv(py, argv);
        _exit(127);
    }
    close(in_pipe[0]);
    close(out_pipe[1]);
    d->tts_pid = pid;
    d->tts_in_fd = in_pipe[1];
    d->tts_out_fd = out_pipe[0];
    char line[128] = {0};
    if (read_line_fd(d->tts_out_fd, line, sizeof(line)) < 0 || strcmp(line, "READY") != 0) {
        reset_tts_server_locked(d);
        return -1;
    }
    return 0;
}

static int synthesize_voice_wav(LilaDaemon *d, const char *text, const char *wav_path) {
    if (!d || !text || !text[0] || !wav_path) return -1;
    char clean[2048];
    size_t j = 0;
    for (size_t i = 0; text[i] && j + 1 < sizeof(clean); ++i) {
        char c = text[i];
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
        clean[j++] = c;
    }
    clean[j] = '\0';

    char cmd[2304];
    int clen = snprintf(cmd, sizeof(cmd), "%s\t%s\n", wav_path, clean);
    if (clen <= 0) return -1;

    int rc = -1;
    pthread_mutex_lock(&d->tts_mu);
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (ensure_tts_server_locked(d) != 0) break;
        ssize_t wn = write(d->tts_in_fd, cmd, (size_t)clen);
        if (wn == (ssize_t)clen) {
            char resp[128] = {0};
            if (read_line_fd(d->tts_out_fd, resp, sizeof(resp)) >= 0 && strcmp(resp, "OK") == 0) {
                rc = 0;
                break;
            }
        }
        reset_tts_server_locked(d);
    }
    pthread_mutex_unlock(&d->tts_mu);
    return rc;
}
#endif

static void handle_client_connection(LilaDaemon *d, lila_sock_t cli) {
    ConnIo io;
    io.fd  = cli;
    io.tls = NULL;

#ifndef _WIN32
    struct timeval tv;
    tv.tv_sec  = 180;
    tv.tv_usec = 0;
    setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

    if (d->tls) {
        io.tls = lila_tls_accept(d->tls, (int)cli);
        if (!io.tls) {
            lila_close_sock(cli);
            return;
        }
    }

    char *req = (char *)malloc(393216u);
    if (!req) {
        if (io.tls) lila_tls_close(io.tls);
        lila_close_sock(cli);
        return;
    }

    /* Persistent HTTP/1.1 Keep-Alive loop (serves multiple requests over one mTLS tunnel) */
    for (int req_num = 0; req_num < 200 && !d->stop_flag; ++req_num) {
        int total = 0;
        int expected_total = -1;
        while (total < 393215) {
            int n = conn_read(&io, req + total, 393215 - total);
            if (n <= 0) break;
            total += n;
            req[total] = '\0';
            if (expected_total < 0) {
                char *hdr_end = strstr(req, "\r\n\r\n");
                if (hdr_end) {
                    int hdr_len = (int)((hdr_end + 4) - req);
                    int clen = parse_content_length(req, (size_t)hdr_len);
                    if (clen < 0) clen = 0;
                    expected_total = hdr_len + clen;
                    if (expected_total > 393215) expected_total = 393215;
                }
            }
            if (expected_total >= 0 && total >= expected_total) break;
        }
        if (total <= 0) break;

        int keep_alive = req_wants_keep_alive(req);
        char method[16] = {0};
        char path[256] = {0};
        sscanf(req, "%15s %255s", method, path);
        char *q = strchr(path, '?');
        if (q) *q = '\0';

        const char *body = strstr(req, "\r\n\r\n");
        body = body ? (body + 4) : "";

        /* Dedicated real-time SSE push stream for GET /events/stream?since=<cursor> */
        if (strcmp(method, "GET") == 0 && strcmp(path, "/events/stream") == 0 &&
            check_bearer_auth(d, req)) {
            uint64_t cursor = 0;
            const char *qs = strstr(req, "since=");
            if (qs) cursor = (uint64_t)strtoull(qs + 6, NULL, 10);
            const char *sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n";
            if (conn_write(&io, sse_hdr, (int)strlen(sse_hdr)) <= 0) break;
            char *ev_json = (char *)calloc(1, 16384);
            char *ev_frame = (char *)calloc(1, 17000);
            if (ev_json && ev_frame) {
                while (!d->stop_flag) {
                    int has_ev = 0;
#ifdef _WIN32
                    lila_tasks_events_json(&d->tasks, cursor, ev_json, 16384);
                    if (strstr(ev_json, "\"events\":[{") != NULL) {
                        has_ev = 1;
                        cursor = d->tasks.next_seq;
                    } else {
                        Sleep(250);
                    }
#else
                    pthread_mutex_lock(&d->state_mu);
                    lila_tasks_events_json(&d->tasks, cursor, ev_json, 16384);
                    if (strstr(ev_json, "\"events\":[{") != NULL) {
                        has_ev = 1;
                        cursor = d->tasks.next_seq;
                    } else {
                        struct timespec ts;
                        clock_gettime(CLOCK_REALTIME, &ts);
                        ts.tv_sec += 1;
                        pthread_cond_timedwait(&d->event_cond, &d->state_mu, &ts);
                        lila_tasks_events_json(&d->tasks, cursor, ev_json, 16384);
                        if (strstr(ev_json, "\"events\":[{") != NULL) {
                            has_ev = 1;
                            cursor = d->tasks.next_seq;
                        }
                    }
                    pthread_mutex_unlock(&d->state_mu);
#endif
                    if (has_ev) {
                        int fl = snprintf(ev_frame, 17000, "data: %s\n\n", ev_json);
                        if (fl <= 0 || conn_write(&io, ev_frame, fl) <= 0) break;
                    } else {
                        if (conn_write(&io, ": keepalive\n\n", 13) <= 0) break;
                    }
                }
            }
            free(ev_json);
            free(ev_frame);
            break;
        }

        /* Dedicated streaming SSE path for POST /chat with "stream": true */
        if (strcmp(method, "POST") == 0 && strcmp(path, "/chat") == 0 &&
            check_bearer_auth(d, req) && json_get_bool(body, "stream", 0) == 1 &&
            lila_infer_is_ready(d->infer)) {
            char text[4096] = {0};
            if (json_get_string(body, "text", text, sizeof(text)) && text[0]) {
                const char *sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Connection: close\r\n\r\n";
                (void)conn_write(&io, sse_hdr, (int)strlen(sse_hdr));

                char *reply = (char *)calloc(1, 32768);
                char *tools_json = (char *)calloc(1, 16384);
                char *esc = (char *)calloc(1, 49152);
                char *done_frame = (char *)calloc(1, 69632);
                char *img_b64 = (char *)malloc(1048576);
                if (img_b64) {
                    img_b64[0] = '\0';
                    (void)json_get_string(body, "image_base64", img_b64, 1048576);
                }
                if (reply && tools_json && esc && done_frame) {
                    LilaAsiGenStats st;
                    int rc = run_chat_with_tools(
                        d, text, img_b64, sse_on_token, &io, &io,
                        reply, 32768, tools_json, 16384, &st
                    );
                    if (rc != 0 && !reply[0]) {
                        snprintf(reply, 32768, "(generation error)");
                    }
                    size_t tjl = strlen(tools_json);
                    const char *safe_tools = (tjl >= 2 && tools_json[0] == '[' && tools_json[tjl - 1] == ']') ? tools_json : "[]";
                    char *ethought = (char *)calloc(1, 12288);
                    if (ethought) json_escape(d->last_thought_summary, ethought, 12288);
                    json_escape(reply, esc, 49152);
                    int dlen = snprintf(
                        done_frame, 69632,
                        "data: {\"type\":\"answer_done\",\"response\":\"%s\",\"thought_summary\":\"%s\","
                        "\"tool_results\":%s,\"tool_results_omitted\":0,"
                        "\"tokens\":%u,\"tok_per_sec\":%.2f,\"prefix_reused\":%s}\n\n",
                        esc, ethought ? ethought : "", safe_tools,
                        st.gen_tokens, st.tok_per_sec,
                        st.prefix_reused ? "true" : "false"
                    );
                    free(ethought);
                    if (dlen > 0) (void)conn_write(&io, done_frame, dlen);
                }
                free(img_b64); free(reply); free(tools_json); free(esc); free(done_frame);
            }
            break; /* SSE closes stream */
        }

#ifndef _WIN32
        /* Dedicated binary audio/wav Kokoro-82M TTS path for POST /voice/speak */
        if (strcmp(method, "POST") == 0 && strcmp(path, "/voice/speak") == 0 && check_bearer_auth(d, req)) {
            char text[2048] = {0};
            if (!json_get_string(body, "text", text, sizeof(text)) || !text[0]) {
                const char *err = "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: 24\r\nConnection: close\r\n\r\n{\"error\":\"missing_text\"}";
                (void)conn_write(&io, err, (int)strlen(err));
                break;
            }
            char wav_path[128];
            snprintf(wav_path, sizeof(wav_path), "/tmp/lila_tts_%llu.wav", (unsigned long long)lila_hal_now_ms());
            if (synthesize_voice_wav(d, text, wav_path) == 0) {
                FILE *wf = fopen(wav_path, "rb");
                if (wf) {
                    fseek(wf, 0, SEEK_END);
                    long wsz = ftell(wf);
                    fseek(wf, 0, SEEK_SET);
                    if (wsz > 44 && wsz < 4 * 1024 * 1024) {
                        uint8_t *wbuf = (uint8_t *)malloc((size_t)wsz);
                        if (wbuf && fread(wbuf, 1, (size_t)wsz, wf) == (size_t)wsz) {
                            char hdr[256];
                            int hlen = snprintf(hdr, sizeof(hdr),
                                "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: %ld\r\nConnection: close\r\n\r\n", wsz);
                            (void)conn_write(&io, hdr, hlen);
                            (void)conn_write(&io, wbuf, (int)wsz);
                        }
                        free(wbuf);
                    }
                    fclose(wf);
                }
                unlink(wav_path);
            } else {
                const char *err = "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 22\r\nConnection: close\r\n\r\n{\"error\":\"tts_failed\"}";
                (void)conn_write(&io, err, (int)strlen(err));
            }
            break;
        }
#endif

        char *resp = (char *)malloc(65536u);
        if (!resp) break;
        int rlen = lila_daemon_handle_http(d, req, (size_t)total, resp, 65536u);
        int wrote = (rlen > 0) ? conn_write(&io, resp, rlen) : -1;
        free(resp);
        if (wrote <= 0 || !keep_alive) break;
    }

    free(req);
    if (io.tls) lila_tls_close(io.tls);
    lila_close_sock(cli);
}

#ifndef _WIN32
typedef struct {
    LilaDaemon  *d;
    lila_sock_t  cli;
} ClientThreadArg;

static void *client_thread_fn(void *arg) {
    ClientThreadArg *ca = (ClientThreadArg *)arg;
    LilaDaemon *d = ca->d;
    lila_sock_t cli = ca->cli;
    free(ca);
    handle_client_connection(d, cli);
    return NULL;
}
static void *task_tick_thread_fn(void *arg) {
    LilaDaemon *d = (LilaDaemon *)arg;
    unsigned tick_count = 0;
    while (d && !d->stop_flag) {
        for (int s = 0; s < 20 && !d->stop_flag; ++s) {
            struct timespec ts = { 0, 100000000L }; /* 100ms */
            nanosleep(&ts, NULL);
        }
        if (d->stop_flag) break;
        pthread_mutex_lock(&d->state_mu);
        (void)lila_tasks_tick(&d->tasks, &d->hub);
        tick_count++;
        if ((tick_count % 30u) == 0u) {
            const char *home = getenv("HOME");
            if (home && home[0]) {
                char rdir[480], mpath[512];
                snprintf(rdir, sizeof(rdir), "%.400s/.local/share/lila/runs", home);
                LilaRegressionReport rep;
                if (lila_replay_regression_check(rdir, 20, 0.15, &rep) == 0) {
                    snprintf(mpath, sizeof(mpath), "%.420s/regression_monitor.jsonl", rdir);
                    FILE *mf = fopen(mpath, "ab");
                    if (mf) {
                        fprintf(mf, "{\"ts_ms\":%llu,\"recent_total\":%d,\"recent_failed\":%d,\"delta\":%.3f,\"regression\":%s}\n",
                                (unsigned long long)lila_hal_now_ms(), rep.recent_total, rep.recent_failed,
                                rep.delta, rep.regression_detected ? "true" : "false");
                        fclose(mf);
                    }
                    /* Do not spam cryptic delta toasts comparing historical runs; Evolve handles real task failures. */
                }
            }
        }
        pthread_mutex_unlock(&d->state_mu);
    }
    return NULL;
}
#endif

int lila_daemon_serve_forever(LilaDaemon *d) {
    if (!d) return -1;
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return -1;
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    lila_sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == LILA_INVALID_SOCK) return -1;
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(d->cfg.port);

    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, 32) != 0) {
        lila_close_sock(srv);
        return -1;
    }
    d->listen_fd = srv;
    d->stop_flag = 0;
#ifndef _WIN32
    if (!d->task_thread_started && pthread_create(&d->task_thread, NULL, task_tick_thread_fn, d) == 0) {
        d->task_thread_started = 1;
    }
#endif

    while (!d->stop_flag) {
        lila_sock_t cli = accept(srv, NULL, NULL);
        if (cli == LILA_INVALID_SOCK) break;
#ifndef _WIN32
        ClientThreadArg *ca = (ClientThreadArg *)malloc(sizeof(ClientThreadArg));
        if (ca) {
            ca->d   = d;
            ca->cli = cli;
            pthread_t th;
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
            if (pthread_create(&th, &attr, client_thread_fn, ca) != 0) {
                free(ca);
                handle_client_connection(d, cli);
            }
            pthread_attr_destroy(&attr);
        } else {
            handle_client_connection(d, cli);
        }
#else
        handle_client_connection(d, cli);
#endif
    }
    return 0;
}

#ifdef LILA_DAEMON_MAIN
static LilaDaemon *g_daemon = NULL;
#ifndef _WIN32
static void on_sig(int sig) {
    (void)sig;
    if (g_daemon) lila_daemon_request_stop(g_daemon);
}
#endif

static void ensure_parent_dir(const char *path) {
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
#else
    (void)path;
#endif
}

int main(int argc, char **argv) {
    uint16_t port = 8765;
    const char *token = getenv("LILA_API_TOKEN");
    if (!token || strlen(token) < 32) {
        token = "lila_c11_local_dev_token_0123456789abcdef";
    }
    const char *asi_lib   = getenv("LILA_ASI_LIB");
    const char *asi_model = getenv("LILA_ASI_PATH");
    const char *n_thr_env = getenv("LILA_N_THREADS");
    const char *llm_prov  = getenv("LILA_LLM_PROVIDER");
    const char *llm_url   = getenv("LILA_LLM_BASE_URL");
    const char *llm_model = getenv("LILA_LLM_MODEL");
    const char *llm_key   = getenv("LILA_LLM_API_KEY");
    int no_asi = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = (uint16_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            asi_model = argv[++i];
        } else if (strcmp(argv[i], "--asi-lib") == 0 && i + 1 < argc) {
            asi_lib = argv[++i];
        } else if (strcmp(argv[i], "--llm-provider") == 0 && i + 1 < argc) {
            llm_prov = argv[++i];
        } else if (strcmp(argv[i], "--llm-url") == 0 && i + 1 < argc) {
            llm_url = argv[++i];
        } else if (strcmp(argv[i], "--llm-model") == 0 && i + 1 < argc) {
            llm_model = argv[++i];
        } else if (strcmp(argv[i], "--llm-key") == 0 && i + 1 < argc) {
            llm_key = argv[++i];
        } else if (strcmp(argv[i], "--no-asi") == 0) {
            no_asi = 1;
        } else if (strcmp(argv[i], "--headless") == 0) {
            /* accepted for drop-in systemd parity */
        }
    }

    /* Model-agnostic discovery when no explicit path was given: the harness
       never bakes in a model filename or architecture. Uses LILA_ASI_LIB /
       LILA_ASI_PATH / LILA_MODEL_DIR or the standard search locations. */
    static char discovered_lib[600];
    static char discovered_model[600];
    if (!no_asi) {
        if (!asi_lib || !asi_lib[0]) {
            if (lila_asi_bridge_discover_lib(discovered_lib, sizeof(discovered_lib)) == 0)
                asi_lib = discovered_lib;
        }
        if (!asi_model || !asi_model[0]) {
            if (lila_asi_bridge_discover_model(discovered_model, sizeof(discovered_model)) == 0)
                asi_model = discovered_model;
        }
    } else {
        asi_lib = NULL;
        asi_model = NULL;
    }

    char profile_buf[512] = {0};
    const char *home = getenv("HOME");
    if (home && home[0]) {
        snprintf(profile_buf, sizeof(profile_buf), "%s/.local/share/lila/owner_c11.loia", home);
        ensure_parent_dir(profile_buf);
    }

    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port                      = port;
    cfg.api_token                 = token;
    cfg.profile_path              = profile_buf[0] ? profile_buf : NULL;
    cfg.asi_lib_path              = asi_lib;
    cfg.asi_model_path            = asi_model;
    cfg.asi_max_ctx               = 8192u;
    cfg.asi_n_threads             = (n_thr_env && atoi(n_thr_env) > 0) ? (uint32_t)atoi(n_thr_env) : 2u;
    cfg.llm_provider              = llm_prov;
    cfg.llm_base_url              = llm_url;
    cfg.llm_model                 = llm_model;
    cfg.llm_api_key               = llm_key;
    cfg.tls_server_cert           = getenv("LILA_TLS_SERVER_CERT");
    cfg.tls_server_key            = getenv("LILA_TLS_SERVER_KEY");
    cfg.tls_client_ca             = getenv("LILA_TLS_CLIENT_CA");
    cfg.tls_allowed_client_sha256 = getenv("LILA_TLS_ALLOWED_CLIENT_SHA256");

    g_daemon = lila_daemon_create(&cfg);
    if (!g_daemon) {
        fprintf(stderr, "Failed to initialize lila-daemon-c11\n");
        return 1;
    }
#ifndef _WIN32
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
#endif
    printf(
        "[lila-daemon-c11] listening on %s://127.0.0.1:%u (pure C11 | ASI=%s | mTLS=%s)\n",
        lila_daemon_has_tls(g_daemon) ? "https" : "http",
        (unsigned)port,
        lila_daemon_has_asi(g_daemon) ? "loaded" : "off",
        lila_daemon_has_tls(g_daemon) ? "on" : "off"
    );
    fflush(stdout);
    int rc = lila_daemon_serve_forever(g_daemon);
    lila_daemon_destroy(g_daemon);
    return rc;
}
#endif
