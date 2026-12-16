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
#  include <dirent.h>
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

#ifndef _WIN32
static int read_first_line(const char *path, char *out, size_t cap) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int ok = (fgets(out, (int)cap, f) != NULL) ? 0 : -1;
    fclose(f);
    if (ok == 0) sanitize_json_str(out);
    return ok;
}

static void collect_hw_sensors(LilaSentinelSnapshot *out) {
    static uint64_t g_cache_ms = 0;
    static char g_thermals[128] = {0}, g_fans[96] = {0}, g_battery[96] = {0}, g_components[192] = {0};

    uint64_t now = lila_hal_now_ms();
    if (g_cache_ms > 0 && (now - g_cache_ms) < 60000ULL && g_components[0]) {
        snprintf(out->thermals, sizeof(out->thermals), "%s", g_thermals);
        snprintf(out->fans, sizeof(out->fans), "%s", g_fans);
        snprintf(out->battery, sizeof(out->battery), "%s", g_battery);
        snprintf(out->components, sizeof(out->components), "%s", g_components);
        return;
    }

    char therm[128] = {0}, fans[96] = {0}, bat[96] = {0}, comp[192] = {0};

    /* 1. Native Linux sysfs (/sys/class/hwmon, thermal_zone, power_supply) */
    DIR *hd = opendir("/sys/class/hwmon");
    if (hd) {
        struct dirent *de;
        while ((de = readdir(hd)) != NULL) {
            if (de->d_name[0] == '.') continue;
            char p[512], val[64], name[48] = "hwmon";
            snprintf(p, sizeof(p), "/sys/class/hwmon/%s/name", de->d_name);
            (void)read_first_line(p, name, sizeof(name));
            snprintf(p, sizeof(p), "/sys/class/hwmon/%s/temp1_input", de->d_name);
            if (read_first_line(p, val, sizeof(val)) == 0) {
                double c = atof(val) / 1000.0;
                if (c > 0.0 && c < 150.0 && strlen(therm) + 32 < sizeof(therm)) {
                    snprintf(therm + strlen(therm), sizeof(therm) - strlen(therm),
                             "%s%s=%.1fC", therm[0] ? ", " : "", name, c);
                }
            }
            snprintf(p, sizeof(p), "/sys/class/hwmon/%s/fan1_input", de->d_name);
            if (read_first_line(p, val, sizeof(val)) == 0) {
                long rpm = atol(val);
                if (rpm >= 0 && strlen(fans) + 32 < sizeof(fans)) {
                    snprintf(fans + strlen(fans), sizeof(fans) - strlen(fans),
                             "%s%s=%ld RPM", fans[0] ? ", " : "", name, rpm);
                }
            }
        }
        closedir(hd);
    }

    if (!therm[0]) {
        for (int z = 0; z < 4; ++z) {
            char p[128], val[32];
            snprintf(p, sizeof(p), "/sys/class/thermal/thermal_zone%d/temp", z);
            if (read_first_line(p, val, sizeof(val)) == 0) {
                double c = atof(val) / 1000.0;
                if (c > 0.0 && c < 150.0 && strlen(therm) + 24 < sizeof(therm)) {
                    snprintf(therm + strlen(therm), sizeof(therm) - strlen(therm),
                             "%stz%d=%.1fC", therm[0] ? ", " : "", z, c);
                }
            }
        }
    }

    DIR *pd = opendir("/sys/class/power_supply");
    if (pd) {
        struct dirent *de;
        while ((de = readdir(pd)) != NULL) {
            if (strncmp(de->d_name, "BAT", 3) != 0) continue;
            char p[512], cap[16] = {0}, st[24] = {0};
            snprintf(p, sizeof(p), "/sys/class/power_supply/%s/capacity", de->d_name);
            if (read_first_line(p, cap, sizeof(cap)) == 0) {
                snprintf(p, sizeof(p), "/sys/class/power_supply/%s/status", de->d_name);
                (void)read_first_line(p, st, sizeof(st));
                snprintf(bat, sizeof(bat), "%s%% (%s)", cap, st[0] ? st : "unknown");
                break;
            }
        }
        closedir(pd);
    }

    /* 2. WSL2 host Windows CIM fallback (cached 60s, capped at 2s) */
    if ((!therm[0] || !fans[0] || !bat[0]) &&
        (strstr(out->kernel, "WSL") || strstr(out->kernel, "microsoft") || strstr(out->kernel, "Microsoft"))) {
        FILE *pp = popen(
            "timeout 2 powershell.exe -NoProfile -NonInteractive -Command \""
            "$b = Get-CimInstance Win32_Battery -EA 0 | Select-Object -First 1; "
            "$g = (Get-CimInstance Win32_VideoController -EA 0 | Select-Object -First 1).Name; "
            "$m = (Get-CimInstance Win32_BaseBoard -EA 0 | Select-Object -First 1); "
            "$d = (Get-CimInstance Win32_DiskDrive -EA 0 | Select-Object -First 1).Model; "
            "$f = @(Get-CimInstance Win32_Fan -EA 0); "
            "$t = Get-CimInstance -Namespace root/wmi MSAcpi_ThermalZoneTemperature -EA 0 | Select-Object -First 1; "
            "$tc = if ($t) { [math]::Round(($t.CurrentTemperature/10)-273.15,1) } else { '' }; "
            "$bs = if ($b) { \\\"$($b.EstimatedChargeRemaining)% (status $($b.BatteryStatus))\\\" } else { 'AC/Desktop' }; "
            "$fs = if ($f.Count -gt 0) { ($f | ForEach-Object { \\\"$($_.Name):$($_.DesiredSpeed)\\\" }) -join ', ' } else { 'not exposed by firmware/WMI' }; "
            "Write-Output \\\"BAT=$bs|FAN=$fs|TEMP=$tc|COMP=GPU:$g; Board:$($m.Manufacturer) $($m.Product); Disk:$d\\\"\" 2>/dev/null",
            "r"
        );
        if (pp) {
            char line[512] = {0};
            if (fgets(line, sizeof(line), pp)) {
                sanitize_json_str(line);
                char *pb = strstr(line, "BAT=");
                char *pf = strstr(line, "|FAN=");
                char *pt = strstr(line, "|TEMP=");
                char *pc = strstr(line, "|COMP=");
                if (pb && pf && !bat[0]) {
                    size_t l = (size_t)(pf - (pb + 4));
                    if (l >= sizeof(bat)) l = sizeof(bat) - 1;
                    memcpy(bat, pb + 4, l); bat[l] = '\0';
                }
                if (pf && pt && !fans[0]) {
                    size_t l = (size_t)(pt - (pf + 5));
                    if (l >= sizeof(fans)) l = sizeof(fans) - 1;
                    memcpy(fans, pf + 5, l); fans[l] = '\0';
                }
                if (pt && pc && !therm[0] && (pc > pt + 6)) {
                    size_t l = (size_t)(pc - (pt + 6));
                    char tbuf[24] = {0};
                    if (l >= sizeof(tbuf)) l = sizeof(tbuf) - 1;
                    memcpy(tbuf, pt + 6, l);
                    if (tbuf[0]) snprintf(therm, sizeof(therm), "ACPI=%.12sC", tbuf);
                }
                if (pc) {
                    snprintf(comp, sizeof(comp), "%s", pc + 6);
                }
            }
            pclose(pp);
        }
    }

    if (!therm[0]) snprintf(therm, sizeof(therm), "not exposed by firmware/WMI");
    if (!fans[0])  snprintf(fans,  sizeof(fans),  "not exposed by firmware/WMI");
    if (!bat[0])   snprintf(bat,   sizeof(bat),   "not detected");
    if (!comp[0])  snprintf(comp,  sizeof(comp),  "CPU:%s; GPU:%s", out->cpu_model, out->gpu_hint);

    snprintf(g_thermals, sizeof(g_thermals), "%s", therm);
    snprintf(g_fans, sizeof(g_fans), "%s", fans);
    snprintf(g_battery, sizeof(g_battery), "%s", bat);
    snprintf(g_components, sizeof(g_components), "%s", comp);
    g_cache_ms = now;

    snprintf(out->thermals, sizeof(out->thermals), "%s", g_thermals);
    snprintf(out->fans, sizeof(out->fans), "%s", g_fans);
    snprintf(out->battery, sizeof(out->battery), "%s", g_battery);
    snprintf(out->components, sizeof(out->components), "%s", g_components);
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
    collect_hw_sensors(out);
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
        "\"thermals\":\"%s\",\"fans\":\"%s\",\"battery\":\"%s\",\"components\":\"%s\","
        "\"mem_total_mb\":%llu,\"mem_avail_mb\":%llu,\"swap_total_mb\":%llu,\"swap_free_mb\":%llu,"
        "\"disk_total_mb\":%llu,\"disk_free_mb\":%llu,\"daemon_rss_mb\":%llu,"
        "\"uptime_sec\":%llu,\"load_1m\":%.2f}",
        s->highest_tier, s->cpu_model, s->cpu_cores, s->cpu_mhz, s->cpu_usage_pct,
        s->arch, s->kernel, s->gpu_hint,
        s->thermals, s->fans, s->battery, s->components,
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
