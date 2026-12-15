/*
 * lila_system.c — Pure C11 Sentinel, Perception, and Workstation Core
 */

#include "lila_system.h"
#include "../lila_hal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <sys/statvfs.h>
#  include <sys/utsname.h>
#  include <unistd.h>
#endif

/* ------------------------------------------------------------------------- */
/* 1. Sentinel Read-Only Host Hardware, Performance & Health Triage          */
/* ------------------------------------------------------------------------- */

#ifndef _WIN32
static uint64_t g_prev_cpu_total = 0;
static uint64_t g_prev_cpu_idle  = 0;

static void sanitize_json_str(char *s) {
    if (!s) return;
    for (char *p = s; *p; ++p) {
        if (*p == '"' || *p == '\\' || *p == '\r' || *p == '\n' || *p == '\t') *p = ' ';
    }
    /* Trim trailing spaces */
    size_t n = strlen(s);
    while (n > 0 && s[n - 1] == ' ') s[--n] = '\0';
}
#endif

void lila_sentinel_collect(const char *disk_path, LilaSentinelSnapshot *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    snprintf(out->cpu_model, sizeof(out->cpu_model), "Unknown CPU");
    snprintf(out->arch,      sizeof(out->arch),      "unknown");
    snprintf(out->kernel,    sizeof(out->kernel),    "unknown");
    snprintf(out->gpu_hint,  sizeof(out->gpu_hint),  "CPU SIMD (AVX2)");

#ifdef _WIN32
    SYSTEM_INFO si; GetSystemInfo(&si);
    out->cpu_cores = (uint32_t)si.dwNumberOfProcessors;
    snprintf(out->arch, sizeof(out->arch), "x86_64");
    snprintf(out->kernel, sizeof(out->kernel), "Windows");
    MEMORYSTATUSEX ms; ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        out->mem_total_mb = (uint64_t)(ms.ullTotalPhys / (1024ULL * 1024ULL));
        out->mem_avail_mb = (uint64_t)(ms.ullAvailPhys / (1024ULL * 1024ULL));
    }
    out->uptime_sec = (uint64_t)(GetTickCount64() / 1000ULL);
    (void)disk_path;
#else
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    out->cpu_cores = (ncpu > 0) ? (uint32_t)ncpu : 1u;

    struct utsname un;
    if (uname(&un) == 0) {
        snprintf(out->arch, sizeof(out->arch), "%.23s", un.machine);
        snprintf(out->kernel, sizeof(out->kernel), "%.20s %.40s", un.sysname, un.release);
        sanitize_json_str(out->arch);
        sanitize_json_str(out->kernel);
    }

    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[256];
        int got_model = 0, got_mhz = 0;
        while (fgets(line, sizeof(line), f)) {
            if (!got_model && strncmp(line, "model name", 10) == 0) {
                const char *col = strchr(line, ':');
                if (col) {
                    col++;
                    while (*col == ' ' || *col == '\t') col++;
                    snprintf(out->cpu_model, sizeof(out->cpu_model), "%s", col);
                    sanitize_json_str(out->cpu_model);
                    got_model = 1;
                }
            }
            if (!got_mhz && strncmp(line, "cpu MHz", 7) == 0) {
                const char *col = strchr(line, ':');
                if (col) {
                    double mhz = atof(col + 1);
                    if (mhz > 10.0) { out->cpu_mhz = (uint32_t)mhz; got_mhz = 1; }
                }
            }
            if (got_model && got_mhz) break;
        }
        fclose(f);
    }

    /* Live CPU usage % from /proc/stat delta */
    f = fopen("/proc/stat", "r");
    if (f) {
        unsigned long long u=0, ni=0, sy=0, id=0, io=0, irq=0, sirq=0, st=0;
        if (fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu",
                   &u, &ni, &sy, &id, &io, &irq, &sirq, &st) >= 4) {
            uint64_t idle  = (uint64_t)(id + io);
            uint64_t total = (uint64_t)(u + ni + sy + id + io + irq + sirq + st);
            if (g_prev_cpu_total > 0 && total > g_prev_cpu_total) {
                uint64_t dt = total - g_prev_cpu_total;
                uint64_t di = (idle >= g_prev_cpu_idle) ? (idle - g_prev_cpu_idle) : 0;
                out->cpu_usage_pct = 100.0 * (double)(dt > di ? (dt - di) : 0) / (double)dt;
            }
            g_prev_cpu_total = total;
            g_prev_cpu_idle  = idle;
        }
        fclose(f);
    }

    f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[128];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (sscanf(line, "MemTotal: %llu kB", &kb) == 1)     out->mem_total_mb  = (uint64_t)(kb / 1024ULL);
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) out->mem_avail_mb  = (uint64_t)(kb / 1024ULL);
            if (sscanf(line, "SwapTotal: %llu kB", &kb) == 1)    out->swap_total_mb = (uint64_t)(kb / 1024ULL);
            if (sscanf(line, "SwapFree: %llu kB", &kb) == 1)     out->swap_free_mb  = (uint64_t)(kb / 1024ULL);
        }
        fclose(f);
    }

    f = fopen("/proc/self/status", "r");
    if (f) {
        char line[128];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (sscanf(line, "VmRSS: %llu kB", &kb) == 1) {
                out->daemon_rss_mb = (uint64_t)(kb / 1024ULL);
                break;
            }
        }
        fclose(f);
    }

    if (access("/dev/dxg", F_OK) == 0) {
        snprintf(out->gpu_hint, sizeof(out->gpu_hint), "WSL2 DirectX / CPU AVX2");
    } else if (access("/dev/dri/renderD128", F_OK) == 0) {
        snprintf(out->gpu_hint, sizeof(out->gpu_hint), "DRM GPU / CPU SIMD");
    }

    f = fopen("/proc/uptime", "r");
    if (f) {
        double up = 0.0;
        if (fscanf(f, "%lf", &up) == 1) out->uptime_sec = (uint64_t)up;
        fclose(f);
    }
    f = fopen("/proc/loadavg", "r");
    if (f) {
        double l1 = 0.0;
        if (fscanf(f, "%lf", &l1) == 1) out->load_1m = l1;
        fclose(f);
    }
    struct statvfs sv;
    if (statvfs((disk_path && disk_path[0]) ? disk_path : "/", &sv) == 0) {
        out->disk_total_mb = ((uint64_t)sv.f_blocks * (uint64_t)sv.f_frsize) / (1024ULL * 1024ULL);
        out->disk_free_mb  = ((uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize) / (1024ULL * 1024ULL);
    }
#endif

    if (out->mem_total_mb > 0 && (out->mem_avail_mb * 100ULL / out->mem_total_mb) < 10ULL) {
        snprintf(out->highest_tier, sizeof(out->highest_tier), "critical");
    } else if (out->mem_total_mb > 0 && (out->mem_avail_mb * 100ULL / out->mem_total_mb) < 25ULL) {
        snprintf(out->highest_tier, sizeof(out->highest_tier), "elevated");
    } else {
        snprintf(out->highest_tier, sizeof(out->highest_tier), "normal");
    }
}

int lila_sentinel_json(const LilaSentinelSnapshot *s, char *out_buf, size_t out_cap) {
    if (!s || !out_buf || out_cap < 256) return -1;
    return snprintf(
        out_buf, out_cap,
        "{\"highest_tier\":\"%s\",\"cpu_model\":\"%s\",\"cpu_cores\":%u,\"cpu_mhz\":%u,"
        "\"cpu_usage_pct\":%.1f,\"arch\":\"%s\",\"kernel\":\"%s\",\"gpu_hint\":\"%s\","
        "\"mem_total_mb\":%llu,\"mem_avail_mb\":%llu,\"swap_total_mb\":%llu,\"swap_free_mb\":%llu,"
        "\"disk_total_mb\":%llu,\"disk_free_mb\":%llu,\"daemon_rss_mb\":%llu,"
        "\"uptime_sec\":%llu,\"load_1m\":%.2f}",
        s->highest_tier, s->cpu_model, s->cpu_cores, s->cpu_mhz, s->cpu_usage_pct,
        s->arch, s->kernel, s->gpu_hint,
        (unsigned long long)s->mem_total_mb,
        (unsigned long long)s->mem_avail_mb,
        (unsigned long long)s->swap_total_mb,
        (unsigned long long)s->swap_free_mb,
        (unsigned long long)s->disk_total_mb,
        (unsigned long long)s->disk_free_mb,
        (unsigned long long)s->daemon_rss_mb,
        (unsigned long long)s->uptime_sec,
        s->load_1m
    );
}

/* ------------------------------------------------------------------------- */
/* 2. Perception One-Shot Owner Gesture Tokens                               */
/* ------------------------------------------------------------------------- */

void lila_perception_init(LilaPerceptionStore *st) {
    if (st) memset(st, 0, sizeof(*st));
}

int lila_perception_issue_gesture(LilaPerceptionStore *st, const char *scope, uint64_t ttl_ms,
                                  char out_token_hex[33]) {
    if (!st || !scope || !scope[0] || !out_token_hex) return -1;
    if (ttl_ms == 0 || ttl_ms > 300000u) ttl_ms = 30000u;

    uint8_t raw[16];
    if (lila_hal_random_bytes(raw, sizeof(raw)) != 0) return -2;

    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 16; ++i) {
        out_token_hex[i * 2]     = hex[raw[i] >> 4];
        out_token_hex[i * 2 + 1] = hex[raw[i] & 0x0F];
    }
    out_token_hex[32] = '\0';
    lila_secure_zero(raw, sizeof(raw));

    uint64_t now = lila_hal_now_ms();
    int pick = 0;
    for (int i = 0; i < LILA_PERCEPTION_MAX_TOKENS; ++i) {
        if (!st->slots[i].active || st->slots[i].expires_ms <= now) { pick = i; break; }
    }
    LilaGestureToken *g = &st->slots[pick];
    g->active = 1;
    memcpy(g->token_hex, out_token_hex, 33);
    snprintf(g->scope, sizeof(g->scope), "%s", scope);
    g->expires_ms = now + ttl_ms;
    return 0;
}

int lila_perception_consume_gesture(LilaPerceptionStore *st, const char *token_hex,
                                    const char *expected_scope) {
    if (!st || !token_hex || strlen(token_hex) != 32 || !expected_scope) return 0;
    uint64_t now = lila_hal_now_ms();
    for (int i = 0; i < LILA_PERCEPTION_MAX_TOKENS; ++i) {
        LilaGestureToken *g = &st->slots[i];
        if (!g->active) continue;
        if (g->expires_ms <= now) { lila_secure_zero(g, sizeof(*g)); continue; }
        if (lila_ct_equal((const uint8_t *)g->token_hex, (const uint8_t *)token_hex, 32) &&
            strcmp(g->scope, expected_scope) == 0) {
            lila_secure_zero(g, sizeof(*g)); /* strictly one-shot */
            return 1;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* 3. Workstation Tool Registry                                              */
/* ------------------------------------------------------------------------- */

void lila_workstation_init(LilaWorkstation *ws) {
    if (!ws) return;
    memset(ws, 0, sizeof(*ws));
    lila_workstation_register(ws, "file_read",       "filesystem", 0);
    lila_workstation_register(ws, "file_list",       "filesystem", 0);
    lila_workstation_register(ws, "file_write",      "filesystem", 1);
    lila_workstation_register(ws, "bash",            "execution",  1);
    lila_workstation_register(ws, "screen_capture",  "perception", 1);
    lila_workstation_register(ws, "sentinel_triage", "sentinel",   0);
}

int lila_workstation_register(LilaWorkstation *ws, const char *name, const char *category, int req_approval) {
    if (!ws || !name || !name[0] || ws->count >= LILA_WS_MAX_TOOLS) return -1;
    LilaWorkstationTool *t = &ws->tools[ws->count++];
    t->active = 1;
    snprintf(t->name, sizeof(t->name), "%s", name);
    snprintf(t->category, sizeof(t->category), "%s", category ? category : "general");
    t->requires_approval = req_approval ? 1 : 0;
    return 0;
}

int lila_workstation_json(const LilaWorkstation *ws, char *out_buf, size_t out_cap) {
    if (!ws || !out_buf || out_cap < 32) return -1;
    size_t o = (size_t)snprintf(out_buf, out_cap, "{\"tools\":[");
    for (int i = 0; i < ws->count && o + 96 < out_cap; ++i) {
        const LilaWorkstationTool *t = &ws->tools[i];
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            "%s{\"name\":\"%s\",\"category\":\"%s\",\"requires_approval\":%s}",
            (i > 0) ? "," : "", t->name, t->category, t->requires_approval ? "true" : "false");
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "]}");
    return (int)o;
}
