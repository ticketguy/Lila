#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t read_sdd_bytes(void)
{
    FILE *f = fopen("/sys/block/sdd/stat", "r");
    if (!f) return 0;
    unsigned long long f1 = 0, f2 = 0, sectors = 0;
    if (fscanf(f, " %llu %llu %llu", &f1, &f2, &sectors) != 3) sectors = 0;
    fclose(f);
    return (uint64_t)sectors * 512ULL;
}

static void read_vmstat_swap(uint64_t *pswpin_out, uint64_t *pswpout_out)
{
    *pswpin_out = 0;
    *pswpout_out = 0;
    FILE *f = fopen("/proc/vmstat", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        unsigned long long v = 0;
        if (sscanf(line, "pswpin %llu", &v) == 1) *pswpin_out = (uint64_t)v;
        else if (sscanf(line, "pswpout %llu", &v) == 1) *pswpout_out = (uint64_t)v;
    }
    fclose(f);
}

static void sample_child_io(pid_t pid, uint64_t *max_rchar, uint64_t *max_rb)
{
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/io", (int)pid);
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        unsigned long long v = 0;
        if (sscanf(line, "rchar: %llu", &v) == 1 && (uint64_t)v > *max_rchar) *max_rchar = (uint64_t)v;
        else if (sscanf(line, "read_bytes: %llu", &v) == 1 && (uint64_t)v > *max_rb) *max_rb = (uint64_t)v;
    }
    fclose(f);
}

static double cgroup_memory_peak_mb(void)
{
    FILE *f = fopen("/proc/self/cgroup", "r");
    if (!f) return -1.0;
    char line[512], cg[512] = {0};
    while (fgets(line, sizeof(line), f)) {
        char *c1 = strchr(line, ':');
        if (!c1) continue;
        char *c2 = strchr(c1 + 1, ':');
        if (!c2) continue;
        snprintf(cg, sizeof(cg), "%s", c2 + 1);
        size_t len = strlen(cg);
        while (len > 0 && (cg[len - 1] == '\n' || cg[len - 1] == '\r')) cg[--len] = '\0';
        break;
    }
    fclose(f);
    if (!cg[0]) return -1.0;
    char full[768];
    snprintf(full, sizeof(full), "/sys/fs/cgroup%s/memory.peak", cg);
    FILE *mf = fopen(full, "r");
    if (!mf) return -1.0;
    unsigned long long bytes = 0;
    if (fscanf(mf, "%llu", &bytes) != 1) bytes = 0;
    fclose(mf);
    return (double)bytes / (1024.0 * 1024.0);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <cmd> [args...]\n", argv[0]);
        return 1;
    }
    uint64_t sdd0 = read_sdd_bytes();
    uint64_t sw_in0 = 0, sw_out0 = 0;
    read_vmstat_swap(&sw_in0, &sw_out0);
    double t0 = now_sec();

    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 1;
    }
    if (pid == 0) {
        execvp(argv[1], &argv[1]);
        perror("execvp");
        _exit(127);
    }

    uint64_t max_rchar = 0, max_rb = 0;
    int status = 0;
    int timed_out = 0;
    struct rusage ru;
    memset(&ru, 0, sizeof(ru));
    for (;;) {
        sample_child_io(pid, &max_rchar, &max_rb);
        pid_t w = wait4(pid, &status, WNOHANG, &ru);
        if (w == pid) break;
        if (w < 0 && errno != EINTR) break;
        if (!timed_out && (now_sec() - t0) > 900.0) {
            timed_out = 1;
            kill(pid, SIGKILL);
        }
        struct timespec sl = {0, 50000000L}; /* 50ms */
        nanosleep(&sl, NULL);
    }

    double t1 = now_sec();
    uint64_t sdd1 = read_sdd_bytes();
    uint64_t sw_in1 = 0, sw_out1 = 0;
    read_vmstat_swap(&sw_in1, &sw_out1);

    int rc = timed_out ? 124 : (WIFEXITED(status) ? WEXITSTATUS(status) : (WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 1));
    fprintf(stderr,
            "PROC_IO_WRAP rc=%d wall_s=%.3f proc_rb_bytes=%llu proc_rc_bytes=%llu sdd_bytes=%llu "
            "vmhwm_mb=%.1f cg_peak_mb=%.1f majflt=%ld pswpin_delta=%llu pswpout_delta=%llu\n",
            rc, t1 - t0,
            (unsigned long long)max_rb,
            (unsigned long long)max_rchar,
            (unsigned long long)((sdd1 >= sdd0) ? (sdd1 - sdd0) : 0),
            (double)ru.ru_maxrss / 1024.0,
            cgroup_memory_peak_mb(),
            ru.ru_majflt,
            (unsigned long long)((sw_in1 >= sw_in0) ? (sw_in1 - sw_in0) : 0),
            (unsigned long long)((sw_out1 >= sw_out0) ? (sw_out1 - sw_out0) : 0));
    return rc;
}
