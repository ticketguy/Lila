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
#include "lila_duplex.h"
#include "lila_live.h"
#include "lila_agent_loop.h"
#include "../lila_hub/lila_hub.h"
#include "../lila_sandbox/lila_sandbox.h"
#include "../lila_system/lila_system.h"
#include "../lila_capabilities/lila_capabilities.h"
#include "../lila_harness/lila_harness.h"
#include "../lila_sensa/lila_sensa.h"
#include "../lila_companion_web.h"
#include "../lila_hal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    LilaInference      *infer;
    LilaTlsContext     *tls;
    double              last_tok_per_sec;
    double              last_prefill_ms;
    char                last_thought_summary[1024];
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

static void ensure_parent_dir_path(const char *path) {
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
    lila_harness_init(&d->harness);
    (void)lila_sensa_init(&d->sensa, NULL);
    lila_tasks_init(&d->tasks);
    lila_act_init(&d->act);
    lila_context_init(&d->chat_ctx);
    d->latest_screen_b64 = (char *)calloc(1, 1048576);

    const char *home_dir = getenv("HOME");
    lila_skills_init(&d->skills, home_dir);
    if (home_dir && home_dir[0]) {
        snprintf(d->history_path, sizeof(d->history_path), "%s/.local/share/lila/conversations/history.jsonl", home_dir);
        ensure_parent_dir_path(d->history_path);
        if (lila_context_load_jsonl(&d->chat_ctx, d->history_path) <= 0) {
            (void)lila_context_import_legacy_interactions(
                &d->chat_ctx, "/home/ticket/workspaces/lila/logs/interactions.jsonl", d->history_path);
        }
        char dev_path[512];
        snprintf(dev_path, sizeof(dev_path), "%s/.local/share/lila/hub_devices.tsv", home_dir);
        ensure_parent_dir_path(dev_path);
        lila_hub_set_devices_file(&d->hub, dev_path);
        (void)lila_hub_load_devices(&d->hub);
    }

    /* Select inference backend: Anthropic, OpenAI-compat, or native ASI (default) */
    if (cfg->llm_provider && strcmp(cfg->llm_provider, "anthropic") == 0 &&
        cfg->llm_model && cfg->llm_model[0]) {
        LilaAnthropicConfig acfg;
        memset(&acfg, 0, sizeof(acfg));
        acfg.base_url    = cfg->llm_base_url;
        acfg.model       = cfg->llm_model;
        acfg.api_key     = cfg->llm_api_key;
        acfg.timeout_sec = 120;
        d->infer = lila_infer_open_anthropic(&acfg, d->asi_err, sizeof(d->asi_err));
        if (!d->infer) {
            fprintf(stderr, "[lila-daemon-c11] Anthropic init warning: %s\n", d->asi_err);
        }
    } else if (cfg->llm_base_url && cfg->llm_base_url[0] && cfg->llm_model && cfg->llm_model[0]) {
        LilaOpenAiCompatConfig ocfg;
        memset(&ocfg, 0, sizeof(ocfg));
        ocfg.base_url    = cfg->llm_base_url;
        ocfg.model       = cfg->llm_model;
        ocfg.api_key     = cfg->llm_api_key;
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
        acfg.max_ctx    = cfg->asi_max_ctx ? cfg->asi_max_ctx : 4096u;
        acfg.n_threads  = cfg->asi_n_threads ? cfg->asi_n_threads : 2u;
        d->infer = lila_infer_open_asi(&acfg, d->asi_err, sizeof(d->asi_err));
        if (!d->infer) {
            fprintf(stderr, "[lila-daemon-c11] ASI bridge warning: %s\n", d->asi_err);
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
    };
    d->subagents_cap = 16;
    d->subagents = (LilaSubagentSlot **)calloc((size_t)d->subagents_cap, sizeof(LilaSubagentSlot *));
    for (size_t i = 0; i < sizeof(builtin_mods) / sizeof(builtin_mods[0]); ++i) {
        lila_hub_register_static(&d->hub, &builtin_mods[i], "builtin-c11");
    }
    lila_hub_scan_plugins_dir(&d->hub, "/home/ticket/workspaces/lila/plugins");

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
    LilaContextWindow *sub_ctx = NULL;
    volatile int *sub_cancel = NULL;
    pthread_mutex_lock(&d->state_mu);
    if (d->subagents && idx >= 0 && idx < d->subagents_cap && d->subagents[idx]) {
        LilaSubagentSlot *s = d->subagents[idx];
        snprintf(prompt_copy, sizeof(prompt_copy), "%s", s->prompt);
        snprintf(id_copy, sizeof(id_copy), "%s", s->id);
        snprintf(role_copy, sizeof(role_copy), "%s", s->role);
        sub_ctx = &s->sub_ctx;
        sub_cancel = &s->cancel_flag;
    }
    pthread_mutex_unlock(&d->state_mu);

    char *reply = (char *)calloc(1, 16384);
    int rc = -1;
    if (reply && !d->stop_flag && sub_ctx) {
        LilaAsiGenStats st;
        memset(&st, 0, sizeof(st));
        rc = run_chat_with_tools_ex(d, prompt_copy, NULL, sub_ctx, sub_cancel, 1,
                                    NULL, NULL, NULL, reply, 16384, NULL, 0, &st);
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
    if (!d || !d->subagents || !prompt || !prompt[0]) return -1;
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
    lila_context_init(&s->sub_ctx);
    s->cancel_flag = 0;
    d->next_subagent_num++;
    snprintf(s->id, sizeof(s->id), "sa_%u", d->next_subagent_num);
    snprintf(s->role, sizeof(s->role), "%s", (role && role[0]) ? role : "worker");
    snprintf(s->prompt, sizeof(s->prompt), "%s", prompt);
    snprintf(s->status, sizeof(s->status), "running");
    s->started_ms = lila_hal_now_ms();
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
                "%s{\"id\":\"%s\",\"role\":\"%s\",\"status\":\"%s\",\"started_ms\":%llu,\"finished_ms\":%llu,\"question\":\"%s\",\"last_step\":\"%s\",\"result_preview\":\"%.240s\"}",
                first ? "" : ",", s->id, erole, s->status,
                (unsigned long long)s->started_ms, (unsigned long long)s->finished_ms, eq, els, eres);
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
                     "{\"ok\":true,\"id\":\"%s\",\"role\":\"%s\",\"status\":\"%s\",\"started_ms\":%llu,\"finished_ms\":%llu,\"question\":\"%s\",\"result\":\"%s\"}",
                     s->id, erole, s->status,
                     (unsigned long long)s->started_ms, (unsigned long long)s->finished_ms,
                     eq, eres ? eres : "");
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

static void on_duplex_frame(const char *b64_jpeg, const char *evidence, void *ctx) {
    LilaDaemon *d = (LilaDaemon *)ctx;
    (void)evidence;
    if (!d || !b64_jpeg || !b64_jpeg[0]) return;
    LilaLiveSession *live = NULL;
#ifndef _WIN32
    pthread_mutex_lock(&d->state_mu);
#endif
    if (d->latest_screen_b64) {
        snprintf(d->latest_screen_b64, 1048576, "%s", b64_jpeg);
    }
    d->latest_screen_ms = lila_hal_now_ms();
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

    char *cap_ctx = (char *)calloc(1, 2048);
    char *round_reply = (char *)calloc(1, 32768);
    char *cur_prompt = (char *)calloc(1, 24576);
    char *exec_out = (char *)calloc(1, 16384);
    char *esc_tmp = (char *)calloc(1, 16384);
    char *sse_frame = (char *)calloc(1, 20480);
    LilaInferResult *res = (LilaInferResult *)calloc(1, sizeof(LilaInferResult));
    if (!cap_ctx || !round_reply || !cur_prompt || !exec_out || !esc_tmp || !sse_frame || !res) {
        free(cap_ctx); free(round_reply); free(cur_prompt);
        free(exec_out); free(esc_tmp); free(sse_frame); free(res);
        return -1;
    }

    prepare_chat_capability_context(d, user_text, cap_ctx, 2048);
    snprintf(cur_prompt, 24576,
             "%s\n\n[EXECUTION CONTRACT] For tasks requiring tools, first emit a complete structured plan using "
             "one <tool_call>{\"tool\":\"task_plan\",\"target\":\"Step description\","
             "\"content\":\"Observable expected outcome\"}</tool_call> per step (up to 12). "
             "target is the action/step description; content is a concrete outcome observable in app state, "
             "UI Automation, a screenshot, API response, receipt or file state. Do not mix plan calls and actions "
             "in one response. After each step, inspect fresh evidence and call task_verify with target=<one-based step> "
             "and content='PASS: <specific observed evidence>' or 'FAIL: <what was not observed>'. "
             "Never mark a step complete from an input/tool acknowledgement alone; never put later actions in the "
             "same response as task_verify.",
             user_text);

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
    char thought_buf[1024] = {0};
    ThoughtAccCtx tctx = { sse_io, thought_buf, sizeof(thought_buf) };
    if (!parallel_worker) d->last_thought_summary[0] = '\0';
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
    sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);

    for (int round = 0; round < 24; ++round) {
        task.round = (unsigned)round;
        round_reply[0] = '\0';
        memset(res, 0, sizeof(*res));
        res->text = round_reply;
        res->text_cap = 32768;

        LilaInferParams ip;
        memset(&ip, 0, sizeof(ip));
        ip.max_new_tokens = 0u;
        ip.temperature = 0.55f;
        ip.enable_tools = 1;
        ip.parallel_worker = parallel_worker;
        ip.request_id = (task.task_id * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)round + 1u);
        ip.on_stream_action = NULL;
        ip.stream_action_ctx = NULL;
        ip.on_thought = parallel_worker ? NULL : on_thought_stream_cb;
        ip.thought_ctx = &tctx;
        uint64_t attached_frame_ms = 0;
        if (!dyn_img && ((round > 0 && prev_used_vision_act) || (round == 0 && (!image_b64 || !image_b64[0])))) {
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
        int rc = lila_infer_chat(
            d->infer, use_ctx, cur_prompt, &ip, use_cancel,
            on_token, token_ctx, res
        );
        if (rc == 0 && round > 0 && prev_used_vision_act && ip.image_base64 != NULL &&
            attached_frame_ms > task.last_action_ms) {
            task.post_act_frame_seen = 1;
            task.last_frame_ms = attached_frame_ms;
            task.last_obs.frame_ms = attached_frame_ms;
            task.last_obs.ok = 1;
            task.last_obs_fresh = 1;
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
        if (rc != 0) {
            if (!round_reply[0] && res->error[0]) snprintf(out_reply, out_cap, "Inference error: %s", res->error);
            final_rc = rc;
            break;
        }

#ifndef _WIN32
        fprintf(stderr, "[Lila test trace] round=%d calls=%d finish=%s error=%s\\n",
                round, res->tool_call_count, res->finish_reason, res->error);
        for (int di = 0; di < res->tool_call_count; ++di) {
            fprintf(stderr, "[Lila test trace] call[%d]=%s target=%s content=%.80s id=%s\\n",
                    di, res->tool_calls[di].tool, res->tool_calls[di].target,
                    res->tool_calls[di].content, res->tool_calls[di].call_id);
        }
#endif
                /* Planning is a separate phase: no actions dispatch in the same
           model batch as a plan, and verification is a single-call boundary. */
        int plan_calls = 0, action_calls = 0, verify_calls = 0, plan_invalid = 0;
        for (int pi = 0; pi < res->tool_call_count; ++pi) {
            const LilaInferToolCall *ptc = &res->tool_calls[pi];
            if (!ptc->tool[0]) continue;
            if (strcmp(ptc->tool, "task_plan") == 0) {
                plan_calls++;
                if (task.step_count == 0) {
                    if (!ptc->target[0] || !ptc->content[0] ||
                        lila_agent_task_add_step(&task, ptc->target, ptc->content) != 0) plan_invalid = 1;
                }
            } else if (strcmp(ptc->tool, "task_verify") == 0) {
                verify_calls++;
            } else {
                action_calls++;
            }
        }
        if (plan_invalid) {
            memset(task.steps, 0, sizeof(task.steps));
            task.step_count = 0;
            task.current_step = 0;
            sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
            snprintf(cur_prompt, 24576,
                     "[INVALID PLAN] No tool was executed. Supply up to %d non-empty task_plan calls. "
                     "Every step needs a description in target and an observable expected outcome in content.",
                     LILA_AGENT_MAX_STEPS);
            continue;
        }
        if (plan_calls > 0 && (action_calls > 0 || verify_calls > 0)) {
            sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
            snprintf(cur_prompt, 24576,
                     "[PLAN BOUNDARY] No tool was executed. Emit the complete task_plan by itself; do not "
                     "combine task_plan with action calls or task_verify. Retry the plan only.");
            continue;
        }
        if (verify_calls > 0 && (verify_calls != 1 || action_calls > 0)) {
            snprintf(cur_prompt, 24576,
                     "[VERIFICATION BOUNDARY] No action was executed. Emit exactly one task_verify call by itself; "
                     "do not combine verification with another verification or any later action.");
            continue;
        }
        if (action_calls > 0 && task.step_count == 0) {
            snprintf(cur_prompt, 24576,
                     "[PLAN REQUIRED — NO TOOL WAS EXECUTED] This task needs tools but has no accepted plan. "
                     "Emit task_plan calls only, one per step, with a concrete observable expected outcome. "
                     "The limit is %d steps. No actions are allowed until the plan is accepted.",
                     LILA_AGENT_MAX_STEPS);
            continue;
        }
        int plan_only = (plan_calls > 0 && action_calls == 0 && verify_calls == 0 && task.step_count > 0);

        if (res->tool_call_count <= 0 || *use_cancel) {
            if (!*use_cancel) {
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
            if (strcmp(tc->tool, "task_plan") == 0) continue;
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
                                    : (vrc == 0) ? "expected_outcome_not_observed"
                                    : (vrc < 0) ? "invalid_step_or_missing_evidence" : "";
                if (vrc == 1) {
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
                continue;
            }
            sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);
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
            if (already_done) {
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
            }
            if (already_done) {
                /* already populated */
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
                    snprintf(sname, sizeof(sname), "%s", tc->target);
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
                    char sname[64] = {0}, slang[16] = {0}, hpath[512] = {0};
                    size_t slen = tlen - 5;
                    if (slen >= sizeof(sname)) slen = sizeof(sname) - 1;
                    memcpy(sname, tc->target, slen);
                    sname[slen] = '\0';
#ifndef _WIN32
                    pthread_mutex_lock(&d->state_mu);
#endif
                    int grc = lila_skills_get_host_path(&d->skills, sname, slang, sizeof(slang), hpath, sizeof(hpath));
                    uint64_t hseq = 0;
                    if (grc == 0) {
                        char det[640];
                        snprintf(det, sizeof(det), "%s|%s", hpath, tc->content);
                        hseq = emit_event_and_wake(d, "host_skill_exec", slang, det);
                    }
#ifndef _WIN32
                    pthread_mutex_unlock(&d->state_mu);
#endif
                    if (grc == 0) {
                        int ack_ok = 0;
                        char ev[512] = {0}, eev[768] = {0}, ep[512] = {0};
                        wait_for_host_ack(d, hseq, 4000, &ack_ok, ev, sizeof(ev));
                        json_escape(hpath, ep, sizeof(ep));
                        json_escape(ev, eev, sizeof(eev));
                        snprintf(exec_out, 16384, "{\"ok\":%s,\"promoted_to_host\":true,\"skill\":\"%s\",\"host_path\":\"%s\",\"evidence\":\"%s\"}",
                                 ack_ok ? "true" : "false", sname, ep, eev);
                    } else {
                        snprintf(exec_out, 16384, "{\"ok\":false,\"error\":\"skill_not_found_or_unverified\",\"skill\":\"%s\"}", sname);
                    }
                    hrc = 0;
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
            } else if (strcmp(tc->tool, "skill_list") == 0) {
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                (void)lila_skills_list_json(&d->skills, exec_out, 16384);
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
                hrc = 0;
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
                    snprintf(act, sizeof(act), "%s", tc->target);
                }
                if (tc->content[0]) {
                    int is_coord = (strcmp(act, "click") == 0 || strcmp(act, "double_click") == 0 ||
                                    strcmp(act, "right_click") == 0 || strcmp(act, "move") == 0 ||
                                    strcmp(act, "drag") == 0 || strcmp(act, "scroll") == 0);
                    int n = is_coord ? sscanf(tc->content, "%d,%d,%1023[^\n]", &ax, &ay, txt) : 0;
                    if (n < 2) {
                        ax = 0; ay = 0;
                        snprintf(txt, sizeof(txt), "%s", tc->content);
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
#ifndef _WIN32
                pthread_mutex_lock(&d->state_mu);
#endif
                hrc = lila_harness_invoke(&d->harness, tc->tool, tc->target, tc->content, exec_out, 16384, inv_id);
#ifndef _WIN32
                pthread_mutex_unlock(&d->state_mu);
#endif
            }
            const char *st_label = (hrc == 0) ? "ok" : (hrc == 1 ? "approval_pending" : (hrc == -3 ? "denied" : "error"));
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
                    LilaFailureKind tfk = lila_agent_task_classify_failure(0, exec_out);
                    if (tfk != LILA_FAIL_NONE) round_failure = tfk;
                }
            } else if (used_os_mutating_act && round_failure == LILA_FAIL_NONE) {
                LilaFailureKind tfk = lila_agent_task_classify_failure(1, exec_out);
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
                int n = snprintf(out_tools_json + tj_len, out_tools_cap - tj_len,
                                 "%s{\"tool\":\"%s\",\"target\":\"%s\",\"status\":\"%s\",\"output\":\"%s\"}",
                                 (tj_len > 1) ? "," : "", etool, etarg, st_label, eout);
                if (n > 0) tj_len += (size_t)n;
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
        sync_agent_task_and_emit(d, &task, parallel_worker, sse_io);

        if (dec == LILA_DECIDE_ESCALATE) {
            snprintf(out_reply, out_cap, "%s",
                     task.blocked_question[0] ? task.blocked_question :
                     (round_reply[0] ? round_reply : "I reached a block or step limit before confirming the task succeeded. How would you like me to proceed?"));
            (void)emit_event_and_wake(d, "ui_control", "toast", task.phase_label);
            break;
        }
        if (round == 23) {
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
        snprintf(d->last_thought_summary, sizeof(d->last_thought_summary), "%s", thought_buf);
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
    if (cap_ctx[0]) reclaim_chat_capabilities(d);

    if (!parallel_worker && final_rc == 0 && d->history_path[0]) {
        (void)lila_context_append_jsonl(d->history_path, 1, user_text);
        if (out_reply[0]) (void)lila_context_append_jsonl(d->history_path, 0, out_reply);
    }

    free(cap_ctx); free(round_reply); free(cur_prompt);
    free(exec_out); free(esc_tmp); free(sse_frame); free(res); free(dyn_img);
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
            acfg.max_ctx    = d->cfg.asi_max_ctx ? d->cfg.asi_max_ctx : 4096u;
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

    if (strcmp(method, "GET") == 0 && strcmp(path, "/conversations/history") == 0) {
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

    if (strcmp(method, "POST") == 0 && strcmp(path, "/conversations/clear") == 0) {
#ifndef _WIN32
        pthread_mutex_lock(&d->asi_mu);
#endif
        (void)lila_context_clear_file(&d->chat_ctx, d->history_path);
#ifndef _WIN32
        pthread_mutex_unlock(&d->asi_mu);
#endif
        return write_http_json(resp_buf, resp_cap, 200, "OK", "{\"cleared\":true}");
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
        char *tools_json = (char *)calloc(1, 8192);
        char *esc = (char *)calloc(1, 49152);
        char *resp_json = (char *)calloc(1, 61440);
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
        int rc = run_chat_with_tools(d, text, img_b64, NULL, NULL, NULL, reply, 32768, tools_json, 8192, &st);
        free(img_b64);
        if (rc != 0) {
            free(reply); free(tools_json); free(esc); free(resp_json);
            return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error", "{\"error\":\"asi_generation_failed\"}");
        }
        char ethought[1536] = {0};
        json_escape(d->last_thought_summary, ethought, sizeof(ethought));
        json_escape(reply, esc, 49152);
        snprintf(
            resp_json, 61440,
            "{\"response\":\"%s\",\"thought_summary\":\"%s\",\"tool_results\":%s,\"tool_results_omitted\":0,"
            "\"tokens\":%u,\"tok_per_sec\":%.2f,\"prefill_ms\":%.1f,\"decode_ms\":%.1f,"
            "\"prefix_reused\":%s}",
            esc, ethought, tools_json[0] ? tools_json : "[]",
            st.gen_tokens, st.tok_per_sec, st.prefill_ms, st.decode_ms,
            st.prefix_reused ? "true" : "false"
        );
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
        char ev[512] = {0};
        (void)json_get_string(body, "evidence", ev, sizeof(ev));
        char *img = (char *)calloc(1, 1048576);
        int has_img = (img && json_get_string(body, "image_base64", img, 1048576) && img[0]);
        LilaLiveSession *live = NULL;
#ifndef _WIN32
        pthread_mutex_lock(&d->state_mu);
#endif
        if (has_img) {
            if (d->latest_screen_b64) {
                snprintf(d->latest_screen_b64, 1048576, "%s", img);
            }
            d->latest_screen_seq = (uint64_t)(seq_i > 0 ? seq_i : 0);
            d->latest_screen_ms = lila_hal_now_ms();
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
        char sid[24] = {0};
        int src = subagent_spawn_internal(d, role, prompt, sid, sizeof(sid));
        snprintf(json, sizeof(json), "{\"ok\":%s,\"id\":\"%s\",\"status\":\"%s\"}",
                 (src == 0) ? "true" : "false", sid, (src == 0) ? "running" : "error");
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
        char *mresp = (char *)calloc(1, 32768);
        if (!mresp) return write_http_json(resp_buf, resp_cap, 500, "Internal Server Error", "{\"error\":\"oom\"}");
        int mrc = lila_mcp_handle_json(body, mcp_tool_exec_cb, d, mresp, 32768);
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
                char *tools_json = (char *)calloc(1, 8192);
                char *esc = (char *)calloc(1, 49152);
                char *done_frame = (char *)calloc(1, 61440);
                char *img_b64 = (char *)malloc(1048576);
                if (img_b64) {
                    img_b64[0] = '\0';
                    (void)json_get_string(body, "image_base64", img_b64, 1048576);
                }
                if (reply && tools_json && esc && done_frame) {
                    LilaAsiGenStats st;
                    int rc = run_chat_with_tools(
                        d, text, img_b64, sse_on_token, &io, &io,
                        reply, 32768, tools_json, 8192, &st
                    );
                    if (rc != 0 && !reply[0]) {
                        snprintf(reply, 32768, "(generation error)");
                    }
                    char ethought[1536] = {0};
                    json_escape(d->last_thought_summary, ethought, sizeof(ethought));
                    json_escape(reply, esc, 49152);
                    int dlen = snprintf(
                        done_frame, 61440,
                        "data: {\"type\":\"answer_done\",\"response\":\"%s\",\"thought_summary\":\"%s\","
                        "\"tool_results\":%s,\"tool_results_omitted\":0,"
                        "\"tokens\":%u,\"tok_per_sec\":%.2f,\"prefix_reused\":%s}\n\n",
                        esc, ethought, tools_json[0] ? tools_json : "[]",
                        st.gen_tokens, st.tok_per_sec,
                        st.prefix_reused ? "true" : "false"
                    );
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
    while (d && !d->stop_flag) {
        for (int s = 0; s < 20 && !d->stop_flag; ++s) {
            struct timespec ts = { 0, 100000000L }; /* 100ms */
            nanosleep(&ts, NULL);
        }
        if (d->stop_flag) break;
        pthread_mutex_lock(&d->state_mu);
        (void)lila_tasks_tick(&d->tasks, &d->hub);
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

    /* Sensible workspace defaults when running in production without --no-asi */
    if (!no_asi) {
        if (!asi_lib || !asi_lib[0]) {
            const char *def_lib = "/home/ticket/workspaces/lila/source/engine/asi/liblila_asi.so";
            FILE *tf = fopen(def_lib, "rb");
            if (tf) { fclose(tf); asi_lib = def_lib; }
        }
        if (!asi_model || !asi_model[0]) {
            const char *def_m = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
            FILE *tf = fopen(def_m, "rb");
            if (tf) { fclose(tf); asi_model = def_m; }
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
    cfg.asi_max_ctx               = 4096u;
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
