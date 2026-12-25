/*
 * lila_oia.h — Pure C11 Owner Identity & Authentication (PBKDF2-HMAC-SHA256)
 *
 * Zero external crypto libraries (built-in RFC 6234 SHA-256 + HMAC + PBKDF2).
 * Zero malloc. Constant-time verification + rate-limited lockout backoff.
 * Runs identically on Windows, Linux, macOS, Mobile, and Bare-Metal MCUs!
 */

#ifndef LILA_OIA_H
#define LILA_OIA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_OIA_SALT_LEN      16
#define LILA_OIA_HASH_LEN      32
#define LILA_OIA_PBKDF2_ITERS  60000u /* fast ~25ms on Broadwell, strong brute-force defense */
#define LILA_OIA_MAX_PHRASE    512
#define LILA_OIA_MIN_PHRASE    6

typedef enum LilaOiaStatus {
    LILA_OIA_OK               = 0,
    LILA_OIA_ERR_INVALID_ARG  = -1,
    LILA_OIA_ERR_MISMATCH     = -2,
    LILA_OIA_ERR_TOO_SHORT    = -3,
    LILA_OIA_ERR_RESERVED     = -4,
    LILA_OIA_ERR_ALREADY_SET  = -5,
    LILA_OIA_ERR_NOT_ENROLLED = -6,
    LILA_OIA_ERR_WRONG_PHRASE = -7,
    LILA_OIA_ERR_LOCKED_OUT   = -8
} LilaOiaStatus;

/* Fixed-size serializable binary Owner Profile (64 bytes — fits in MCU EEPROM/Flash or file!) */
typedef struct LilaOiaProfile {
    uint8_t  magic[4];                /* "LOIA" */
    uint32_t version;                 /* 1 */
    uint32_t iterations;              /* PBKDF2-HMAC-SHA256 iteration count */
    uint32_t enrolled;                /* 1 if valid owner enrolled, 0 otherwise */
    uint8_t  salt[LILA_OIA_SALT_LEN];
    uint8_t  hash[LILA_OIA_HASH_LEN];
} LilaOiaProfile;

typedef struct LilaOiaState {
    LilaOiaProfile profile;
    uint32_t       failed_attempts;
    uint64_t       lockout_until_ms;
} LilaOiaState;

void lila_oia_init(LilaOiaState *st);

/* Enroll owner phrase with explicit confirmation (blocks reserved words: approve/reject/challenge) */
LilaOiaStatus lila_oia_enroll(
    LilaOiaState *st,
    const char *phrase,
    const char *confirmation,
    const uint8_t salt_16[LILA_OIA_SALT_LEN],
    uint32_t iterations /* 0 -> LILA_OIA_PBKDF2_ITERS */
);

/* Constant-time verification with exponential lockout backoff after 5 failures */
LilaOiaStatus lila_oia_verify(LilaOiaState *st, const char *phrase, uint64_t now_ms);

/* Low-level crypto primitives (reusable across Lila for SHA-256 / HMAC / mTLS pins) */
void lila_sha256(const uint8_t *data, size_t len, uint8_t out_32[32]);
void lila_hmac_sha256(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    uint8_t out_32[32]
);
void lila_pbkdf2_hmac_sha256(
    const uint8_t *password, size_t pass_len,
    const uint8_t *salt, size_t salt_len,
    uint32_t iterations,
    uint8_t out_32[32]
);

#ifdef __cplusplus
}
#endif

#endif /* LILA_OIA_H */
