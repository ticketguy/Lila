/*
 * lila_hal.h — Minimal 5-Primitive Hardware Abstraction Layer (HAL) for Pure C11 Lila
 *
 * Keeps 95% of Lila (Policy, OIA Crypto, Core State, UI State, vTalks DSP) 100%
 * OS-independent so the exact same C11 core compiles for:
 *   - Windows (Win32), Linux/WSL (POSIX), macOS, Android, iOS
 *   - Bare-Metal MCUs (`-DLILA_BAREMETAL_HAL`: ESP32 / STM32 / RP2040 / RISC-V)
 */

#ifndef LILA_HAL_H
#define LILA_HAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1. Monotonic millisecond clock */
uint64_t lila_hal_now_ms(void);

/* 2. Cryptographic random bytes (getrandom / BCryptGenRandom / MCU TRNG) */
int lila_hal_random_bytes(uint8_t *out, size_t len);

/* 3. Secure zeroing that the compiler cannot optimize away */
static inline void lila_secure_zero(void *ptr, size_t len) {
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    while (len--) *p++ = 0;
}

/* 4. Constant-time byte comparison (returns 1 if equal, 0 otherwise) */
static inline int lila_ct_equal(const uint8_t *a, const uint8_t *b, size_t len) {
    uint8_t diff = 0;
    for (size_t i = 0; i < len; ++i) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0;
}

#ifdef __cplusplus
}
#endif

#endif /* LILA_HAL_H */
