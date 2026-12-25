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
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#ifndef _WIN32
static int is_wsl_env(void) {
    FILE *f = fopen("/proc/version", "r");
    if (!f) return 0;
    char buf[256] = {0};
    size_t rn = fread(buf, 1, sizeof(buf) - 1, f);
    buf[rn] = '\0';
    fclose(f);
    return (strstr(buf, "Microsoft") || strstr(buf, "microsoft") || strstr(buf, "WSL")) ? 1 : 0;
}
#endif

#ifndef _WIN32
static int has_unsafe_shell_chars(const char *s) {
    if (!s) return 0;
    for (const char *p = s; *p; ++p) {
        if (*p == '&' || *p == '|' || *p == ';' || *p == '`' || *p == '$' ||
            *p == '<' || *p == '>' || *p == '\n' || *p == '\r') return 1;
    }
    return 0;
}
#endif

static void json_esc_copy(const char *src, char *dst, size_t cap) {
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && o + 3 < cap; ++p) {
        if (*p == '\\' || *p == '"') { dst[o++] = '\\'; dst[o++] = (char)*p; }
        else if (*p >= 0x20u) dst[o++] = (char)*p;
    }
    dst[o] = '\0';
}

#ifndef _WIN32
static void url_encode_str(const char *src, char *dst, size_t cap) {
    static const char hex[] = "0123456789ABCDEF";
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && o + 4 < cap; ++p) {
        unsigned char c = *p;
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') dst[o++] = (char)c;
        else if (c == ' ') dst[o++] = '+';
        else { dst[o++] = '%'; dst[o++] = hex[c >> 4]; dst[o++] = hex[c & 0x0F]; }
    }
    dst[o] = '\0';
}

static void strip_html_text(const char *html, char *out, size_t cap) {
    if (!html || !out || cap < 16) return;
    size_t o = 0;
    int in_tag = 0, in_skip = 0, prev_sp = 1;
    for (const char *p = html; *p && o + 2 < cap; ++p) {
        if (!in_tag && *p == '<') {
            if (strncmp(p, "<script", 7) == 0 || strncmp(p, "<style", 6) == 0) in_skip = 1;
            else if (strncmp(p, "</script", 8) == 0 || strncmp(p, "</style", 7) == 0) in_skip = 0;
            in_tag = 1;
            continue;
        }
        if (in_tag) {
            if (*p == '>') in_tag = 0;
            continue;
        }
        if (in_skip) continue;
        unsigned char c = (unsigned char)*p;
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!prev_sp) { out[o++] = ' '; prev_sp = 1; }
        } else if (c >= 0x20u) {
            out[o++] = (char)c;
            prev_sp = 0;
        }
    }
    out[o] = '\0';
}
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

void lila_harness_set_run_id(LilaHarness *h, const char *run_id) {
    if (!h) return;
    snprintf(h->current_run_id, sizeof(h->current_run_id), "%s", run_id ? run_id : "");
}

static void rm_rf_dir(const char *path) {
#ifndef _WIN32
    if (!path || !path[0]) return;
    DIR *dp = opendir(path);
    if (!dp) { rmdir(path); return; }
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char sub[512];
        snprintf(sub, sizeof(sub), "%s/%s", path, de->d_name);
        struct stat st;
        if (lstat(sub, &st) == 0 && S_ISDIR(st.st_mode)) rm_rf_dir(sub);
        else unlink(sub);
    }
    closedir(dp);
    rmdir(path);
#else
    (void)path;
#endif
}

void lila_harness_sandbox_begin(LilaHarness *h, char *out_id, size_t id_cap) {
    if (!h) return;
    if (h->active_sandbox_dir[0]) lila_harness_sandbox_end(h);
    char base[384];
    get_lila_sub_dir("sandbox_work", base, sizeof(base));
    h->sandbox_seq++;
    char sid[32];
    snprintf(sid, sizeof(sid), "sb_%llu", (unsigned long long)h->sandbox_seq);
    snprintf(h->active_sandbox_dir, sizeof(h->active_sandbox_dir), "%.340s/%s", base, sid);
#ifndef _WIN32
    mkdir(h->active_sandbox_dir, 0700);
#endif
    if (out_id && id_cap > 0) snprintf(out_id, id_cap, "%s", sid);
}

void lila_harness_sandbox_end(LilaHarness *h) {
    if (!h || !h->active_sandbox_dir[0]) return;
    rm_rf_dir(h->active_sandbox_dir);
    h->active_sandbox_dir[0] = '\0';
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
    snprintf(t->run_id, sizeof(t->run_id), "%s", h->current_run_id);
#if !defined(_WIN32) && !defined(LILA_SANDBOX_BAREMETAL)
    {
        char dir[384], path[512];
        get_lila_sub_dir("runs", dir, sizeof(dir));
        snprintf(path, sizeof(path), "%.460s/traces.jsonl", dir);
        FILE *tf = fopen(path, "ab");
        if (tf) {
            fprintf(tf, "{\"run_id\":\"%s\",\"seq\":%llu,\"ts_ms\":%llu,\"tool\":\"%s\",\"status\":\"%s\","
                        "\"verified\":%s,\"exit_code\":%d,\"duration_ms\":%llu}\n",
                    t->run_id, (unsigned long long)t->seq, (unsigned long long)t->timestamp_ms,
                    t->tool, t->status, verified ? "true" : "false",
                    exit_code, (unsigned long long)t->duration_ms);
            fclose(tf);
        }
    }
#endif
}

void lila_harness_trace_native(LilaHarness *h, const char *tool, const char *status,
                               int verified, int exit_code, uint64_t duration_ms) {
    record_trace(h, tool, status, verified, exit_code, duration_ms);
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
        if (!is_art && h && h->active_sandbox_dir[0]) {
            snprintf(dir, sizeof(dir), "%s", h->active_sandbox_dir);
        } else {
            get_lila_sub_dir(is_art ? "artifacts" : "sandbox_work", dir, sizeof(dir));
        }
        snprintf(full_path, sizeof(full_path), "%s/%s", dir, safe_name);
        FILE *f = fopen(full_path, "wb");
        if (!f) {
            snprintf(out_buf, out_cap, "%s_error: cannot write %s", tool, full_path);
            record_trace(h, tool, "error", 0, -1, lila_hal_now_ms() - t0);
            return -1;
        }
        const char *data = content_arg ? content_arg : "";
        size_t dlen = strlen(data);
        size_t wn = fwrite(data, 1, dlen, f);
        fclose(f);
        /* Independent read-back: the write is only verified if the bytes on
           disk equal the bytes we intended to write. */
        int readback_ok = 0;
        if (wn == dlen) {
            FILE *vf = fopen(full_path, "rb");
            if (vf) {
                char *back = (char *)malloc(dlen + 1);
                if (back) {
                    size_t rn = fread(back, 1, dlen + 1, vf);
                    readback_ok = (rn == dlen && memcmp(back, data, dlen) == 0);
                    free(back);
                }
                fclose(vf);
            }
        }
        if (is_art) {
            char raw_win[560];
#ifndef _WIN32
            struct stat pst;
            if (stat("/mnt/c/Users/Public", &pst) == 0) {
                mkdir("/mnt/c/Users/Public/LilaArtifacts", 0755);
                char pub_path[512];
                snprintf(pub_path, sizeof(pub_path), "/mnt/c/Users/Public/LilaArtifacts/%s", safe_name);
                FILE *pf = fopen(pub_path, "wb");
                if (pf) {
                    (void)fwrite(data, 1, strlen(data), pf);
                    fclose(pf);
                    snprintf(raw_win, sizeof(raw_win), "C:\\Users\\Public\\LilaArtifacts\\%s", safe_name);
                } else {
                    snprintf(raw_win, sizeof(raw_win), "\\\\wsl.localhost\\Ubuntu-24.04%s", full_path);
                    for (char *p = raw_win + 26; *p; ++p) if (*p == '/') *p = '\\';
                }
            } else {
                snprintf(raw_win, sizeof(raw_win), "%s", full_path);
            }
#else
            /* Windows: the artifact path is already a native Windows path. */
            snprintf(raw_win, sizeof(raw_win), "%s", full_path);
#endif
            char esc_win[1024];
            json_esc_copy(raw_win, esc_win, sizeof(esc_win));
            snprintf(out_buf, out_cap,
                     "{\"ok\":%s,\"name\":\"%s\",\"bytes\":%zu,\"path\":\"%s\",\"win_path\":\"%s\"%s}",
                     readback_ok ? "true" : "false", safe_name, wn, full_path, esc_win,
                     readback_ok ? ",\"readback\":\"verified\"" : ",\"warning\":\"read-back verification failed\"");
        } else {
            snprintf(out_buf, out_cap,
                     "{\"ok\":%s,\"file\":\"%s\",\"bytes\":%zu,\"sandbox_dir\":\"%s\"%s}",
                     readback_ok ? "true" : "false", safe_name, wn, dir,
                     readback_ok ? ",\"readback\":\"verified\"" : ",\"warning\":\"read-back verification failed\"");
        }
        record_trace(h, tool, readback_ok ? "ok" : "error", readback_ok, readback_ok ? 0 : -1, lila_hal_now_ms() - t0);
        return readback_ok ? 0 : -1;
    }

    if (strcmp(tool, "sandbox_run") == 0) {
        if (!target_arg || !target_arg[0]) {
            record_trace(h, tool, "error", 0, -1, 0);
            return -1;
        }
        char sbox_dir[384];
        if (h && h->active_sandbox_dir[0]) {
            snprintf(sbox_dir, sizeof(sbox_dir), "%s", h->active_sandbox_dir);
        } else {
            get_lila_sub_dir("sandbox_work", sbox_dir, sizeof(sbox_dir));
        }
        char copy[768];
        if (content_arg && content_arg[0]) {
            snprintf(copy, sizeof(copy), "%s %s", target_arg, content_arg);
        } else {
            snprintf(copy, sizeof(copy), "%s", target_arg);
        }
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

        LilaExecRequest req = { argv, sbox_dir, 10000u, out_cap > 1 ? (out_cap - 1) : 0, 512u, 0, NULL, NULL };
        LilaExecResult res;
        int rc = lila_sandbox_exec(&req, out_buf, out_cap, &res);
        record_trace(h, tool, (rc == 0 && res.exit_code == 0 && !res.timed_out) ? "ok" : "error",
                     0, res.exit_code, res.duration_ms);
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
        size_t cap = (out_cap > 1) ? (out_cap - 1) : 0;
        if (cap > 65536) cap = 65536;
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

    if (strcmp(tool, "host_open") == 0) {
#ifndef _WIN32
        const char *tgt = (target_arg && target_arg[0]) ? target_arg : "explorer";
        if (has_unsafe_shell_chars(tgt)) {
            snprintf(out_buf, out_cap, "host_open_denied: unsafe characters");
            record_trace(h, tool, "denied", 0, -1, lila_hal_now_ms() - t0);
            return -1;
        }
        pid_t pid = fork();
        if (pid < 0) {
            snprintf(out_buf, out_cap, "host_open_error: fork failed");
            return -1;
        }
        if (pid == 0) {
            int devnull = open("/dev/null", O_RDWR);
            if (devnull >= 0) {
                dup2(devnull, STDIN_FILENO);
                dup2(devnull, STDOUT_FILENO);
                dup2(devnull, STDERR_FILENO);
                close(devnull);
            }
            if (is_wsl_env()) {
                if (strcmp(tgt, "explorer") == 0 || strcmp(tgt, "file explorer") == 0 || strcmp(tgt, "File Explorer") == 0) {
                    char *av[] = { "explorer.exe", NULL };
                    execvp("explorer.exe", av);
                } else if (strncmp(tgt, "http://", 7) == 0 || strncmp(tgt, "https://", 8) == 0 ||
                           strncmp(tgt, "ms-settings:", 12) == 0 || strchr(tgt, '\\') || strchr(tgt, ':')) {
                    char *av[] = { "explorer.exe", (char *)tgt, NULL };
                    execvp("explorer.exe", av);
                } else {
                    char *av[] = { "cmd.exe", "/c", "start", "", (char *)tgt, NULL };
                    execvp("cmd.exe", av);
                }
            } else {
                char *av[] = { "xdg-open", (char *)tgt, NULL };
                execvp("xdg-open", av);
            }
            _exit(127);
        }
        snprintf(out_buf, out_cap, "{\"ok\":true,\"opened\":\"%s\",\"acknowledged\":true}", tgt);
        /* A process spawn acknowledgement is not proof the app opened. */
        record_trace(h, tool, "ok", 0, 0, lila_hal_now_ms() - t0);
        return 0;
#else
        snprintf(out_buf, out_cap, "host_open unsupported on this target");
        return -1;
#endif
    }

    if (strcmp(tool, "host_processes") == 0) {
#ifndef _WIN32
        const char *argv_wsl[] = {
            "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
            "-NoProfile", "-NonInteractive", "-Command",
            "Get-Process | Sort-Object CPU -Desc | Select-Object -First 15 Name,Id,MainWindowTitle | ConvertTo-Json -Compress",
            NULL
        };
        const char *argv_lnx[] = { "ps", "-eo", "pid,comm,%cpu,%mem", "--sort=-%cpu", NULL };
        LilaExecRequest req = { is_wsl_env() ? argv_wsl : argv_lnx, NULL, 8000u, out_cap > 1 ? (out_cap - 1) : 0, 512u, 0, NULL, NULL };
        LilaExecResult res;
        int rc = lila_sandbox_exec(&req, out_buf, out_cap, &res);
        record_trace(h, tool, (rc == 0 && res.exit_code == 0) ? "ok" : "error",
                     (rc == 0 && res.exit_code == 0) ? 1 : 0, res.exit_code, res.duration_ms);
        return (rc == 0 && res.exit_code == 0) ? 0 : -1;
#else
        return -1;
#endif
    }

    if (strcmp(tool, "web_search") == 0 || strcmp(tool, "web_fetch") == 0) {
#ifndef _WIN32
        if (!target_arg || !target_arg[0] || has_unsafe_shell_chars(target_arg)) {
            snprintf(out_buf, out_cap, "web_error: invalid target");
            record_trace(h, tool, "denied", 0, -1, lila_hal_now_ms() - t0);
            return -1;
        }
        char url[1024];
        if (strcmp(tool, "web_search") == 0) {
            char enc[512];
            url_encode_str(target_arg, enc, sizeof(enc));
            snprintf(url, sizeof(url), "https://html.duckduckgo.com/html/?q=%s", enc);
        } else {
            if (strncmp(target_arg, "http://", 7) != 0 && strncmp(target_arg, "https://", 8) != 0) {
                snprintf(out_buf, out_cap, "web_fetch_denied: only http:// or https:// allowed");
                record_trace(h, tool, "denied", 0, -1, lila_hal_now_ms() - t0);
                return -1;
            }
            snprintf(url, sizeof(url), "%s", target_arg);
        }
        char *raw = (char *)calloc(1, 65536);
        if (!raw) return -1;
        const char *argv[] = { "curl", "-sSL", "--max-time", "8", "--max-filesize", "262144", "-A", "Lila/2.7", url, NULL };
        LilaExecRequest req = { argv, NULL, 10000u, 65535u, 512u, 0, NULL, NULL };
        LilaExecResult res;
        int rc = lila_sandbox_exec(&req, raw, 65536, &res);
        if (rc == 0 && res.exit_code == 0 && raw[0]) {
            strip_html_text(raw, out_buf, out_cap > 6144 ? 6144 : out_cap);
            free(raw);
            record_trace(h, tool, "ok", 1, 0, lila_hal_now_ms() - t0);
            return 0;
        }
        free(raw);
        snprintf(out_buf, out_cap, "web_error: fetch failed (rc=%d, exit=%d)", rc, res.exit_code);
        record_trace(h, tool, "error", 0, res.exit_code, res.duration_ms);
        return -1;
#else
        return -1;
#endif
    }

    if (strcmp(tool, "file_search") == 0) {
#ifndef _WIN32
        char dir[512];
        lila_harness_translate_path((target_arg && target_arg[0]) ? target_arg : "/home/ticket/workspaces/lila/source", dir, sizeof(dir));
        LilaExecResult res;
        int rc = -1;
        if (content_arg && content_arg[0]) {
            const char *argv[] = { "grep", "-rnI", "--max-count=30", content_arg, dir, NULL };
            LilaExecRequest req = { argv, NULL, 8000u, out_cap > 1 ? (out_cap - 1) : 0, 512u, 0, NULL, NULL };
            rc = lila_sandbox_exec(&req, out_buf, out_cap, &res);
        } else {
            const char *argv[] = { "find", dir, "-maxdepth", "3", "-type", "f", NULL };
            LilaExecRequest req = { argv, NULL, 8000u, out_cap > 1 ? (out_cap - 1) : 0, 512u, 0, NULL, NULL };
            rc = lila_sandbox_exec(&req, out_buf, out_cap, &res);
        }
        if (rc == 0 && !out_buf[0]) snprintf(out_buf, out_cap, "no_matches");
        record_trace(h, tool, (rc == 0) ? "ok" : "error", (rc == 0) ? 1 : 0, res.exit_code, res.duration_ms);
        return (rc == 0) ? 0 : -1;
#else
        return -1;
#endif
    }

    if (strcmp(tool, "file_edit") == 0) {
        if (!target_arg || !target_arg[0] || !content_arg) return -1;
        const char *sep = strstr(content_arg, "\n<<<REPLACE>>>\n");
        if (!sep) {
            snprintf(out_buf, out_cap, "file_edit_error: content must contain <old>\\n<<<REPLACE>>>\\n<new>");
            record_trace(h, tool, "error", 0, -1, lila_hal_now_ms() - t0);
            return -1;
        }
        char path[512];
        lila_harness_translate_path(target_arg, path, sizeof(path));
        FILE *f = fopen(path, "rb");
        if (!f) { snprintf(out_buf, out_cap, "file_edit_error: cannot open %s", path); return -1; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0 || sz > 1048576) { fclose(f); return -1; }
        char *buf = (char *)malloc((size_t)sz + 1);
        if (!buf) { fclose(f); return -1; }
        size_t rn = fread(buf, 1, (size_t)sz, f);
        buf[rn] = '\0';
        fclose(f);

        size_t old_len = (size_t)(sep - content_arg);
        char *old_s = (char *)malloc(old_len + 1);
        if (!old_s) { free(buf); return -1; }
        memcpy(old_s, content_arg, old_len);
        old_s[old_len] = '\0';
        const char *new_s = sep + 15;

        char *hit = strstr(buf, old_s);
        if (!hit) {
            free(old_s); free(buf);
            snprintf(out_buf, out_cap, "file_edit_error: target snippet not found");
            record_trace(h, tool, "error", 0, -1, lila_hal_now_ms() - t0);
            return -1;
        }
        if (old_len > 0 && strstr(hit + old_len, old_s) != NULL) {
            free(old_s); free(buf);
            snprintf(out_buf, out_cap, "file_edit_error: ambiguous snippet matches more than once; include more surrounding context");
            record_trace(h, tool, "error", 0, -1, lila_hal_now_ms() - t0);
            return -1;
        }
        size_t pre = (size_t)(hit - buf);
        size_t new_len = strlen(new_s);
        size_t tail_len = strlen(hit + old_len);
        FILE *wf = fopen(path, "wb");
        if (!wf) { free(old_s); free(buf); return -1; }
        fwrite(buf, 1, pre, wf);
        fwrite(new_s, 1, new_len, wf);
        fwrite(hit + old_len, 1, tail_len, wf);
        fclose(wf);
        int verified = 0;
        FILE *vf = fopen(path, "rb");
        if (vf) {
            fseek(vf, 0, SEEK_END);
            long vsz = ftell(vf);
            fseek(vf, 0, SEEK_SET);
            if (vsz > 0 && vsz < 1048577) {
                char *back = (char *)malloc((size_t)vsz + 1);
                if (back) {
                    size_t rn = fread(back, 1, (size_t)vsz, vf);
                    back[rn] = '\0';
                    if (new_len > 0) verified = (strstr(back, new_s) != NULL);
                    else verified = (strstr(back, old_s) == NULL);
                    free(back);
                }
            }
            fclose(vf);
        }
        free(old_s); free(buf);
        snprintf(out_buf, out_cap, "{\"ok\":%s,\"edited\":\"%s\"%s}",
                 verified ? "true" : "false", path,
                 verified ? "" : ",\"warning\":\"read-back verification failed\"");
        record_trace(h, tool, verified ? "ok" : "error", verified, verified ? 0 : -1, lila_hal_now_ms() - t0);
        return verified ? 0 : -1;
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
        size_t dlen = strlen(data);
        size_t wn = fwrite(data, 1, dlen, f);
        fclose(f);
        int verified = 0;
        if (wn == dlen) {
            FILE *vf = fopen(path, "rb");
            if (vf) {
                char *back = (char *)malloc(dlen + 1);
                if (back) {
                    size_t rn = fread(back, 1, dlen + 1, vf);
                    verified = (rn == dlen && memcmp(back, data, dlen) == 0);
                    free(back);
                }
                fclose(vf);
            }
        }
        snprintf(out_buf, out_cap, "wrote %zu bytes to %s%s", wn, path,
                 verified ? " (verified by read-back)" : " (UNVERIFIED: read-back mismatch)");
        record_trace(h, tool, verified ? "ok" : "error", verified, verified ? 0 : -1, lila_hal_now_ms() - t0);
        return verified ? 0 : -1;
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

        LilaExecRequest req = { argv, NULL, 10000u, out_cap > 1 ? (out_cap - 1) : 0, 512u, 0, NULL, NULL };
        LilaExecResult res;
        int rc = lila_sandbox_exec(&req, out_buf, out_cap, &res);
        record_trace(h, tool, (rc == 0 && res.exit_code == 0 && !res.timed_out) ? "ok" : "error",
                     0, res.exit_code, res.duration_ms);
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

    if (dec.mode == LILA_POLICY_AUTO ||
        (dec.mode == LILA_POLICY_APPROVAL && h->auto_approve)) {
        return exec_tool_now(h, tool, target_arg, content_arg, out_buf, out_cap);
    }

    char qid[40] = {0};
    int qrc = lila_harness_request_approval(h, tool, target_arg, content_arg, qid);
    if (qrc != 0) return qrc;
    if (out_invocation_id) snprintf(out_invocation_id, 40, "%s", qid);
    snprintf(out_buf, out_cap, "approval_required:%s", qid);
    return 1;
}

int lila_harness_request_approval(
    LilaHarness *h,
    const char *tool,
    const char *target_arg,
    const char *content_arg,
    char out_invocation_id[40]
) {
    if (out_invocation_id) out_invocation_id[0] = '\0';
    if (!h || !tool || !tool[0]) return -1;
    LilaPolicyDecision dec = lila_policy_for(tool);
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
    a->expires_ms = now + 60000u;
    snprintf(a->invocation_id, sizeof(a->invocation_id), "inv_%02x%02x%02x%02x%02x%02x",
             rnd[0], rnd[1], rnd[2], rnd[3], rnd[4], rnd[5]);
    snprintf(a->tool,        sizeof(a->tool),        "%s", tool);
    snprintf(a->target_arg,  sizeof(a->target_arg),  "%s", target_arg ? target_arg : "");
    snprintf(a->content_arg, sizeof(a->content_arg), "%s", content_arg ? content_arg : "");
    snprintf(a->risk,        sizeof(a->risk),        "%s", lila_risk_str(dec.risk));
    if (out_invocation_id) snprintf(out_invocation_id, 40, "%s", a->invocation_id);
    record_trace(h, tool, "approval_pending", 0, 0, 0);
    return 0;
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
        int inline_tool = (strcmp(a->tool, "host_open") == 0 || strcmp(a->tool, "host_control") == 0 ||
                           strcmp(a->tool, "device_act") == 0 || strcmp(a->tool, "schedule_task") == 0 ||
                           strcmp(a->tool, "skill_author") == 0 || strcmp(a->tool, "skill_run") == 0);
        if (inline_tool) {
            snprintf(h->last_exec_id, sizeof(h->last_exec_id), "%s", invocation_id);
            snprintf(out_exec_buf, out_exec_cap, "{\"ok\":true,\"approved_inline\":true}");
            snprintf(h->last_exec_output, sizeof(h->last_exec_output), "%s", out_exec_buf);
            h->last_exec_rc = 0;
            return 0;
        }
        int erc = exec_tool_now(h, a->tool, a->target_arg, a->content_arg, out_exec_buf, out_exec_cap);
        snprintf(h->last_exec_id, sizeof(h->last_exec_id), "%s", invocation_id);
        if (erc == -2) {
            /* Inline-dispatched tool: the daemon executes it after seeing approval. */
            snprintf(out_exec_buf, out_exec_cap, "{\"ok\":true,\"approved_inline\":true}");
            snprintf(h->last_exec_output, sizeof(h->last_exec_output), "%s", out_exec_buf);
            h->last_exec_rc = 0;
            return 0;
        }
        snprintf(h->last_exec_output, sizeof(h->last_exec_output), "%s", out_exec_buf ? out_exec_buf : "");
        h->last_exec_rc = erc;
        return erc;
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
            "%s{\"seq\":%llu,\"run_id\":\"%s\",\"tool\":\"%s\",\"status\":\"%s\",\"verified\":%s,\"exit_code\":%d,\"duration_ms\":%llu}",
            (i > 0) ? "," : "", (unsigned long long)t->seq, t->run_id, t->tool, t->status,
            t->verified ? "true" : "false", t->exit_code, (unsigned long long)t->duration_ms
        );
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "]}");
    return (int)o;
}

void lila_harness_record_clock6(LilaHarness *h, const LilaActionClock6 *c) {
    if (!h || !c) return;
    if (h->clock_count >= LILA_HARNESS_MAX_CLOCKS) {
        memmove(&h->clocks[0], &h->clocks[1], sizeof(LilaActionClock6) * (LILA_HARNESS_MAX_CLOCKS - 1));
        h->clock_count = LILA_HARNESS_MAX_CLOCKS - 1;
    }
    LilaActionClock6 *dst = &h->clocks[h->clock_count++];
    *dst = *c;
    if (dst->seq == 0) {
        dst->seq = ++h->clock_seq;
    } else if (dst->seq > h->clock_seq) {
        h->clock_seq = dst->seq;
    }

    char esc_act[128] = {0};
    json_esc_copy(dst->action, esc_act, sizeof(esc_act));

    char runs_dir[384], log_path[512];
    get_lila_sub_dir("runs", runs_dir, sizeof(runs_dir));
    snprintf(log_path, sizeof(log_path), "%s/blue_knight.jsonl", runs_dir);
    FILE *f = fopen(log_path, "a");
    if (f) {
        fprintf(f,
            "{\"seq\":%llu,\"action\":\"%s\",\"observe_ms\":%.2f,\"transport_ms\":%.2f,"
            "\"infer_ms\":%.2f,\"dispatch_ms\":%.2f,\"app_resp_ms\":%.2f,\"feedback_ms\":%.2f,\"ok\":%s}\n",
            (unsigned long long)dst->seq, esc_act,
            dst->observe_ms, dst->transport_ms, dst->infer_ms,
            dst->dispatch_ms, dst->app_resp_ms, dst->feedback_ms,
            dst->ok ? "true" : "false"
        );
        fclose(f);
    }
}

int lila_harness_clocks_json(const LilaHarness *h, char *out, size_t cap) {
    if (!h || !out || cap < 32) return -1;
    size_t o = (size_t)snprintf(out, cap, "{\"clocks\":[");
    for (int i = 0; i < h->clock_count && o + 240 < cap; ++i) {
        const LilaActionClock6 *c = &h->clocks[i];
        char esc_act[128] = {0};
        json_esc_copy(c->action, esc_act, sizeof(esc_act));
        o += (size_t)snprintf(
            out + o, cap - o,
            "%s{\"seq\":%llu,\"action\":\"%s\",\"observe_ms\":%.2f,\"transport_ms\":%.2f,"
            "\"infer_ms\":%.2f,\"dispatch_ms\":%.2f,\"app_resp_ms\":%.2f,\"feedback_ms\":%.2f,\"ok\":%s}",
            (i > 0) ? "," : "", (unsigned long long)c->seq, esc_act,
            c->observe_ms, c->transport_ms, c->infer_ms,
            c->dispatch_ms, c->app_resp_ms, c->feedback_ms,
            c->ok ? "true" : "false"
        );
    }
    o += (size_t)snprintf(out + o, cap - o, "]}");
    return (int)o;
}
