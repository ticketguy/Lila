/*
 * lila_sandbox.c — Pure C11 Execution Isolation & Bounded Process Broker
 */

#include "lila_sandbox.h"
#include "../lila_hal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32) && !defined(LILA_SANDBOX_BAREMETAL)
#  include <errno.h>
#  include <fcntl.h>
#  include <poll.h>
#  include <signal.h>
#  ifdef __linux__
#    include <sys/prctl.h>
#  endif
#  include <sys/resource.h>
#  include <sys/stat.h>
#  include <sys/wait.h>
#  include <unistd.h>
#elif defined(_WIN32) && !defined(LILA_SANDBOX_BAREMETAL)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#endif

static int file_exists_exec(const char *p) {
#if !defined(_WIN32) && !defined(LILA_SANDBOX_BAREMETAL)
    return (p && access(p, X_OK) == 0) ? 1 : 0;
#else
    (void)p; return 0;
#endif
}

static int find_in_std_paths(const char *bin, char *out, size_t cap) {
    static const char *dirs[] = { "/usr/bin", "/bin", "/usr/local/bin", NULL };
    for (int i = 0; dirs[i]; ++i) {
        char cand[120];
        snprintf(cand, sizeof(cand), "%s/%s", dirs[i], bin);
        if (file_exists_exec(cand)) {
            if (out && cap) snprintf(out, cap, "%s", cand);
            return 1;
        }
    }
    return 0;
}

void lila_sandbox_assess_host(LilaHostIsolation *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
#if defined(_WIN32) || defined(LILA_SANDBOX_BAREMETAL)
    snprintf(out->recommended_backend, sizeof(out->recommended_backend), "baremetal_or_win32_job");
#else
    out->bwrap_available   = find_in_std_paths("bwrap",   out->bwrap_path, sizeof(out->bwrap_path));
    out->unshare_available = find_in_std_paths("unshare", NULL, 0);
    out->prlimit_available = find_in_std_paths("prlimit", NULL, 0);
    out->posix_rlimit_available = 1;

    struct stat st;
    if (stat("/sys/fs/cgroup/cgroup.controllers", &st) == 0) out->cgroup_v2_available = 1;
    if (stat("/proc/self/ns/user", &st) == 0) out->userns_available = 1;
    FILE *f = fopen("/proc/sys/kernel/unprivileged_userns_clone", "r");
    if (f) {
        char b[8] = {0};
        if (fread(b, 1, sizeof(b) - 1, f) > 0) out->userns_available = (b[0] == '1') ? 1 : 0;
        fclose(f);
    }

    snprintf(out->recommended_backend, sizeof(out->recommended_backend), "%s",
             (out->bwrap_available && out->userns_available) ? "bubblewrap" : "rlimit_broker");
#endif
}

int lila_sandbox_status_json(const LilaHostIsolation *iso, char *out_buf, size_t out_cap) {
    if (!iso || !out_buf || out_cap < 128) return -1;
    return snprintf(
        out_buf, out_cap,
        "{\"bwrap_available\":%s,\"unshare_available\":%s,\"userns_available\":%s,"
        "\"prlimit_available\":%s,\"cgroup_v2_available\":%s,\"posix_rlimit_available\":%s,"
        "\"recommended_backend\":\"%s\"}",
        iso->bwrap_available ? "true" : "false",
        iso->unshare_available ? "true" : "false",
        iso->userns_available ? "true" : "false",
        iso->prlimit_available ? "true" : "false",
        iso->cgroup_v2_available ? "true" : "false",
        iso->posix_rlimit_available ? "true" : "false",
        iso->recommended_backend
    );
}

static int ci_contains(const char *hay, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return 1;
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nlen) return 1;
    }
    return 0;
}

int lila_sandbox_is_env_allowed(const char *env_key) {
    if (!env_key || !env_key[0]) return 0;
    static const char *forbidden[] = {
        "LILA_", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL",
        "PRIVATE", "API_KEY", "ACCESS_KEY", "AUTH", "COOKIE", "SESSION",
        "SSH_", "GPG_", NULL
    };
    for (int i = 0; forbidden[i]; ++i) {
        if (ci_contains(env_key, forbidden[i])) return 0;
    }
    static const char *allow[] = { "PATH", "LANG", "LC_ALL", "TERM", "TZ", NULL };
    for (int i = 0; allow[i]; ++i) {
        if (strcmp(env_key, allow[i]) == 0) return 1;
    }
    return 0;
}

static int ci_starts_with(const char *s, const char *prefix) {
    while (*prefix) {
        if (!*s || tolower((unsigned char)*s) != tolower((unsigned char)*prefix)) return 0;
        s++; prefix++;
    }
    return 1;
}

static int is_tok_char(unsigned char c) {
    return isalnum(c) || c == '.' || c == '_' || c == '~' || c == '+' || c == '/' || c == '=' || c == '-';
}

int lila_sandbox_redact_secrets(const char *in, char *out, size_t out_cap, int *out_detected) {
    if (out_detected) *out_detected = 0;
    if (!in || !out || out_cap == 0) return -1;

    static const char *kv_keys[] = {
        "lila_api_token", "owner_secret", "api_key", "client_secret", "password", NULL
    };

    size_t o = 0;
    const char *p = in;
    while (*p && o + 1 < out_cap) {
        /* 1. PEM private keys */
        if (strncmp(p, "-----BEGIN ", 11) == 0 && strstr(p, "PRIVATE KEY-----") != NULL) {
            const char *end = strstr(p, "-----END ");
            if (end) {
                const char *tail = strstr(end, "PRIVATE KEY-----");
                if (tail) {
                    const char *rep = "[REDACTED]";
                    size_t rlen = strlen(rep);
                    if (o + rlen >= out_cap) rlen = out_cap - 1 - o;
                    memcpy(out + o, rep, rlen);
                    o += rlen;
                    p = tail + strlen("PRIVATE KEY-----");
                    if (out_detected) *out_detected = 1;
                    continue;
                }
            }
        }
        /* 2. Bearer <token> */
        if (ci_starts_with(p, "Bearer ")) {
            const char *t = p + 7;
            while (*t == ' ') t++;
            const char *te = t;
            while (*te && is_tok_char((unsigned char)*te)) te++;
            if ((size_t)(te - t) >= 8u) {
                const char *rep = "[REDACTED]";
                size_t rlen = strlen(rep);
                if (o + rlen >= out_cap) rlen = out_cap - 1 - o;
                memcpy(out + o, rep, rlen);
                o += rlen;
                p = te;
                if (out_detected) *out_detected = 1;
                continue;
            }
        }
        /* 3. Sensitive key=value / key: value */
        int matched_kv = 0;
        for (int k = 0; kv_keys[k]; ++k) {
            size_t klen = strlen(kv_keys[k]);
            if (ci_starts_with(p, kv_keys[k])) {
                const char *s = p + klen;
                while (*s == ' ' || *s == '\t') s++;
                if (*s == '=' || *s == ':') {
                    s++;
                    while (*s == ' ' || *s == '\t') s++;
                    const char *ve = s;
                    while (*ve && !isspace((unsigned char)*ve) && *ve != ',' && *ve != ';' && *ve != '"' && *ve != '\'') ve++;
                    if (ve > s) {
                        const char *rep = "[REDACTED]";
                        size_t rlen = strlen(rep);
                        if (o + rlen >= out_cap) rlen = out_cap - 1 - o;
                        memcpy(out + o, rep, rlen);
                        o += rlen;
                        p = ve;
                        if (out_detected) *out_detected = 1;
                        matched_kv = 1;
                        break;
                    }
                }
            }
        }
        if (matched_kv) continue;
        out[o++] = *p++;
    }
    out[o] = '\0';
    return (int)o;
}

int lila_sandbox_exec(const LilaExecRequest *req, char *out_buf, size_t out_cap, LilaExecResult *res) {
    if (res) memset(res, 0, sizeof(*res));
    if (out_buf && out_cap) out_buf[0] = '\0';
    if (!req || !req->argv || !req->argv[0]) return -1;

#if defined(LILA_SANDBOX_BAREMETAL)
    (void)out_buf; (void)out_cap;
    return -1;
#elif defined(_WIN32)
    if (req->require_bwrap) return -2;
    uint32_t timeout_ms = req->timeout_ms ? req->timeout_ms : 10000u;
    if (timeout_ms > 120000u) timeout_ms = 120000u;
    size_t max_bytes = req->max_bytes ? req->max_bytes : 65536u;
    if (out_cap > 0 && max_bytes >= out_cap) max_bytes = out_cap - 1u;

    char cmd[4096];
    size_t co = 0;
    for (int i = 0; req->argv[i] && co + 16 < sizeof(cmd); ++i) {
        if (i > 0) cmd[co++] = ' ';
        const char *a = req->argv[i];
        int need_q = (!a[0] || strchr(a, ' ') || strchr(a, '\t') || strchr(a, '"'));
        if (need_q) cmd[co++] = '"';
        for (const char *p = a; *p && co + 4 < sizeof(cmd); ++p) {
            if (*p == '"') cmd[co++] = '\\';
            cmd[co++] = *p;
        }
        if (need_q) cmd[co++] = '"';
    }
    cmd[co] = '\0';
    if (!cmd[0]) return -1;

    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE rpipe = NULL, wpipe = NULL;
    if (!CreatePipe(&rpipe, &wpipe, &sa, 0)) return -3;
    SetHandleInformation(rpipe, HANDLE_FLAG_INHERIT, 0);

    HANDLE job = CreateJobObjectA(NULL, NULL);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli;
        memset(&jeli, 0, sizeof(jeli));
        jeli.BasicLimitInformation.LimitFlags =
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
        jeli.BasicLimitInformation.ActiveProcessLimit = 16;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }

    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    memset(&pi, 0, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wpipe;
    si.hStdError  = wpipe;
    si.hStdInput  = INVALID_HANDLE_VALUE;

    uint64_t t0 = lila_hal_now_ms();
    BOOL ok = CreateProcessA(
        NULL, cmd, NULL, NULL, TRUE,
        CREATE_NO_WINDOW | CREATE_SUSPENDED,
        NULL, (req->cwd && req->cwd[0]) ? req->cwd : NULL,
        &si, &pi);
    CloseHandle(wpipe);
    if (!ok) {
        CloseHandle(rpipe);
        if (job) CloseHandle(job);
        return -4;
    }
    if (job) AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);

    char *raw = (char *)malloc(max_bytes + 1u);
    size_t got = 0;
    int truncated = 0, timed_out = 0;
    for (;;) {
        DWORD avail = 0;
        if (PeekNamedPipe(rpipe, NULL, 0, NULL, &avail, NULL) && avail > 0) {
            char tmp[1024];
            DWORD rbytes = 0;
            if (ReadFile(rpipe, tmp, sizeof(tmp), &rbytes, NULL) && rbytes > 0) {
                if (raw && got < max_bytes) {
                    size_t take = (size_t)rbytes;
                    if (got + take > max_bytes) { take = max_bytes - got; truncated = 1; }
                    memcpy(raw + got, tmp, take);
                    got += take;
                } else {
                    truncated = 1;
                }
            }
            continue;
        }
        DWORD wrc = WaitForSingleObject(pi.hProcess, 15);
        if (wrc == WAIT_OBJECT_0) {
            while (PeekNamedPipe(rpipe, NULL, 0, NULL, &avail, NULL) && avail > 0) {
                char tmp[1024];
                DWORD rbytes = 0;
                if (!ReadFile(rpipe, tmp, sizeof(tmp), &rbytes, NULL) || rbytes == 0) break;
                if (raw && got < max_bytes) {
                    size_t take = (size_t)rbytes;
                    if (got + take > max_bytes) { take = max_bytes - got; truncated = 1; }
                    memcpy(raw + got, tmp, take);
                    got += take;
                } else {
                    truncated = 1;
                }
            }
            break;
        }
        if ((lila_hal_now_ms() - t0) >= timeout_ms) {
            timed_out = 1;
            if (job) TerminateJobObject(job, 124);
            else TerminateProcess(pi.hProcess, 124);
            break;
        }
    }
    DWORD exit_dw = 0;
    GetExitCodeProcess(pi.hProcess, &exit_dw);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(rpipe);
    if (job) CloseHandle(job);

    if (raw) {
        raw[got] = '\0';
        if (out_buf && out_cap > 0) {
            int det = 0;
            if (lila_sandbox_redact_secrets(raw, out_buf, out_cap, &det) < 0) {
                snprintf(out_buf, out_cap, "%.*s", (int)(out_cap - 1), raw);
            }
        }
        free(raw);
    }
    if (res) {
        res->exit_code   = timed_out ? -1 : (int)exit_dw;
        res->timed_out   = timed_out;
        res->truncated   = truncated;
        res->used_bwrap  = 0;
        res->duration_ms = lila_hal_now_ms() - t0;
    }
    return timed_out ? -5 : 0;
#else
    LilaHostIsolation iso;
    lila_sandbox_assess_host(&iso);
    int use_bwrap = (iso.bwrap_available && iso.userns_available) ? 1 : 0;
    if (req->require_bwrap && !use_bwrap) return -2; /* fail closed */

    uint32_t timeout_ms = req->timeout_ms ? req->timeout_ms : 10000u;
    if (timeout_ms > 120000u) timeout_ms = 120000u;
    size_t max_bytes = req->max_bytes ? req->max_bytes : 65536u;
    if (out_cap > 0 && max_bytes >= out_cap) max_bytes = out_cap - 1u;

    int pipefd[2];
    if (pipe(pipefd) != 0) return -3;

    uint64_t t0 = lila_hal_now_ms();
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]); close(pipefd[1]);
        return -4;
    }

    if (pid == 0) {
        /* Child: own process group + strict scrubbed env + rlimits + fixed-argv exec */
        setpgid(0, 0);
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);

        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) { dup2(devnull, STDIN_FILENO); close(devnull); }

        if (req->cwd && req->cwd[0]) {
            if (chdir(req->cwd) != 0) _exit(126);
        }

        struct rlimit rl;
        uint64_t mem_mb = req->mem_limit_mb ? req->mem_limit_mb : 512u;
        rl.rlim_cur = rl.rlim_max = (rlim_t)(mem_mb * 1024ULL * 1024ULL);
        setrlimit(RLIMIT_AS, &rl);
        rl.rlim_cur = rl.rlim_max = (rlim_t)((timeout_ms / 1000u) + 2u);
        setrlimit(RLIMIT_CPU, &rl);
        rl.rlim_cur = rl.rlim_max = 64;
        setrlimit(RLIMIT_NOFILE, &rl);

        char *const safe_env[] = {
            "PATH=/usr/local/bin:/usr/bin:/bin",
            "LANG=C.UTF-8",
            "LC_ALL=C.UTF-8",
            "TERM=dumb",
            "TZ=UTC",
            NULL
        };

        if (use_bwrap) {
#ifdef __linux__
            (void)prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
#endif
            const char *bargv[64];
            int bi = 0;
            bargv[bi++] = iso.bwrap_path;
            bargv[bi++] = "--unshare-pid";
            bargv[bi++] = "--unshare-net";
            bargv[bi++] = "--cap-drop"; bargv[bi++] = "ALL";
            bargv[bi++] = "--new-session";
            bargv[bi++] = "--die-with-parent";
            bargv[bi++] = "--ro-bind"; bargv[bi++] = "/usr"; bargv[bi++] = "/usr";
            bargv[bi++] = "--ro-bind"; bargv[bi++] = "/bin"; bargv[bi++] = "/bin";
            bargv[bi++] = "--ro-bind"; bargv[bi++] = "/lib"; bargv[bi++] = "/lib";
            if (access("/lib64", F_OK) == 0 && bi < 55) {
                bargv[bi++] = "--ro-bind"; bargv[bi++] = "/lib64"; bargv[bi++] = "/lib64";
            }
            bargv[bi++] = "--proc"; bargv[bi++] = "/proc";
            bargv[bi++] = "--dev";  bargv[bi++] = "/dev";
            /* Bind the active workspace read-write so files written by the
               harness are visible inside the namespace and cwd exists. */
            if (req->cwd && req->cwd[0] && bi < 55) {
                bargv[bi++] = "--bind"; bargv[bi++] = req->cwd; bargv[bi++] = req->cwd;
                bargv[bi++] = "--chdir"; bargv[bi++] = req->cwd;
            }
            /* Bind host-backed skill files before masking /tmp, because the
               source may itself live under the host /tmp directory. */
            if (req->ro_bind_source && req->ro_bind_source[0] &&
                req->ro_bind_target && req->ro_bind_target[0] == '/' &&
                access(req->ro_bind_source, R_OK) == 0 && bi < 55) {
                bargv[bi++] = "--ro-bind";
                bargv[bi++] = req->ro_bind_source;
                bargv[bi++] = req->ro_bind_target;
            }
            bargv[bi++] = "--tmpfs"; bargv[bi++] = "/tmp";
            if ((!req->cwd || !req->cwd[0]) && bi < 57) {
                bargv[bi++] = "--chdir"; bargv[bi++] = "/";
            }
            bargv[bi++] = "--";
            for (int i = 0; req->argv[i] && bi < 63; ++i) {
                const char *arg = req->argv[i];
                if (req->ro_bind_source && req->ro_bind_target &&
                    strcmp(arg, req->ro_bind_source) == 0) arg = req->ro_bind_target;
                bargv[bi++] = arg;
            }
            bargv[bi] = NULL;
            execve(iso.bwrap_path, (char *const *)bargv, safe_env);
            _exit(127);
        }

#ifdef __linux__
        (void)prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
#endif
        /* Resolve binary in safe PATH if relative */
        char resolved[256];
        const char *prog = req->argv[0];
        if (strchr(prog, '/') == NULL) {
            if (find_in_std_paths(prog, resolved, sizeof(resolved))) prog = resolved;
        }
        execve(prog, (char *const *)req->argv, safe_env);
        _exit(127);
    }

    /* Parent: non-blocking poll with strict wall-clock timeout & process-group kill */
    close(pipefd[1]);
    int flags = fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    char *raw = (char *)malloc(max_bytes + 1u);
    size_t got = 0;
    int truncated = 0, timed_out = 0;

    for (;;) {
        uint64_t elapsed = lila_hal_now_ms() - t0;
        if (elapsed >= timeout_ms) {
            timed_out = 1;
            kill(-pid, SIGKILL);
            break;
        }
        struct pollfd pfd = { pipefd[0], POLLIN, 0 };
        int wait_ms = (int)(timeout_ms - elapsed);
        if (wait_ms > 50) wait_ms = 50;
        int pr = poll(&pfd, 1, wait_ms);
        if (pr > 0) {
            char tmp[1024];
            ssize_t n = read(pipefd[0], tmp, sizeof(tmp));
            if (n > 0) {
                if (raw && got < max_bytes) {
                    size_t take = (size_t)n;
                    if (got + take > max_bytes) { take = max_bytes - got; truncated = 1; }
                    memcpy(raw + got, tmp, take);
                    got += take;
                } else {
                    truncated = 1;
                }
            } else if (n == 0) {
                break;
            }
        }
    }
    close(pipefd[0]);

    int wstatus = 0;
    waitpid(pid, &wstatus, 0);
    int exit_code = timed_out ? -1 : (WIFEXITED(wstatus) ? WEXITSTATUS(wstatus) : -2);

    int detected = 0;
    size_t final_len = 0;
    if (raw) {
        raw[got] = '\0';
        if (out_buf && out_cap > 0) {
            int rl = lila_sandbox_redact_secrets(raw, out_buf, out_cap, &detected);
            if (rl > 0) final_len = (size_t)rl;
        }
        free(raw);
    }

    if (res) {
        res->exit_code        = exit_code;
        res->timed_out        = timed_out;
        res->truncated        = truncated;
        res->secrets_redacted = detected;
        res->sandbox_used     = use_bwrap;
        res->duration_ms      = lila_hal_now_ms() - t0;
        res->output_len       = final_len;
    }
    return 0;
#endif
}
