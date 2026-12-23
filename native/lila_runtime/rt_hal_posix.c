/*
 * rt_hal_posix.c — POSIX HAL implementation for standalone test binaries
 * that link modules using lila_hal_now_ms()/lila_hal_random_bytes().
 * (The daemon provides its own implementation in lila_daemon.c.)
 */
#include "../lila_hal.h"

#ifndef _WIN32
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#endif

uint64_t lila_hal_now_ms(void) {
#ifdef _WIN32
    return 0;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)(ts.tv_nsec / 1000000L);
#endif
}

int lila_hal_random_bytes(uint8_t *out, size_t len) {
#ifdef _WIN32
    (void)out; (void)len;
    return -1;
#else
    if (!out) return -1;
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f) return -1;
    size_t got = fread(out, 1, len, f);
    fclose(f);
    return (got == len) ? 0 : -1;
#endif
}
