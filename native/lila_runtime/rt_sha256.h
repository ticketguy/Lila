/*
 * rt_sha256.h — Lila Runtime Kit: FIPS 180-4 SHA-256 (zero dependencies)
 *
 * First piece of `native/lila_runtime/`. Used for approval binding over
 * canonical tool arguments, memory content seals, and trace hash chains.
 */
#ifndef LILA_RT_SHA256_H
#define LILA_RT_SHA256_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void rt_sha256(const void *data, size_t len, uint8_t out[32]);
void rt_sha256_hex(const void *data, size_t len, char out_hex[65]);

/* Hash a NUL-terminated string plus optional suffix in one pass. */
void rt_sha256_str_hex(const char *a, const char *b, char out_hex[65]);

#ifdef __cplusplus
}
#endif

#endif /* LILA_RT_SHA256_H */
