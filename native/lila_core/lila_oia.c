/*
 * lila_oia.c — Pure C11 RFC 6234 SHA-256, HMAC-SHA256, PBKDF2-HMAC-SHA256 & OIA Auth
 * Zero malloc, zero external libraries, bare-metal & cross-OS safe.
 */

#include "lila_oia.h"
#include "../lila_hal.h"

#include <ctype.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* 1. Compact RFC 6234 SHA-256 (zero heap, big-endian safe)                  */
/* ------------------------------------------------------------------------- */

static const uint32_t K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

typedef struct Sha256Ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
} Sha256Ctx;

static void sha256_transform(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24)
             | ((uint32_t)block[i * 4 + 1] << 16)
             | ((uint32_t)block[i * 4 + 2] << 8)
             | ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitlen = 0;
    ctx->buflen = 0;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->buf[ctx->buflen++] = data[i];
        if (ctx->buflen == 64) {
            sha256_transform(ctx, ctx->buf);
            ctx->bitlen += 512;
            ctx->buflen = 0;
        }
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t out[32]) {
    uint64_t total_bits = ctx->bitlen + (uint64_t)ctx->buflen * 8u;
    ctx->buf[ctx->buflen++] = 0x80u;
    if (ctx->buflen > 56) {
        while (ctx->buflen < 64) ctx->buf[ctx->buflen++] = 0;
        sha256_transform(ctx, ctx->buf);
        ctx->buflen = 0;
    }
    while (ctx->buflen < 56) ctx->buf[ctx->buflen++] = 0;
    for (int i = 7; i >= 0; --i) {
        ctx->buf[ctx->buflen++] = (uint8_t)((total_bits >> (i * 8)) & 0xFFu);
    }
    sha256_transform(ctx, ctx->buf);
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = (uint8_t)((ctx->state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((ctx->state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((ctx->state[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(ctx->state[i] & 0xFFu);
    }
    lila_secure_zero(ctx, sizeof(*ctx));
}

void lila_sha256(const uint8_t *data, size_t len, uint8_t out_32[32]) {
    Sha256Ctx ctx;
    sha256_init(&ctx);
    if (data && len > 0) sha256_update(&ctx, data, len);
    sha256_final(&ctx, out_32);
}

void lila_hmac_sha256(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    uint8_t out_32[32]
) {
    uint8_t kblock[64];
    memset(kblock, 0, sizeof(kblock));
    if (key_len > 64) {
        lila_sha256(key, key_len, kblock);
    } else if (key && key_len > 0) {
        memcpy(kblock, key, key_len);
    }

    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; ++i) {
        ipad[i] = (uint8_t)(kblock[i] ^ 0x36u);
        opad[i] = (uint8_t)(kblock[i] ^ 0x5cu);
    }

    uint8_t inner[32];
    Sha256Ctx ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, ipad, 64);
    if (msg && msg_len > 0) sha256_update(&ctx, msg, msg_len);
    sha256_final(&ctx, inner);

    sha256_init(&ctx);
    sha256_update(&ctx, opad, 64);
    sha256_update(&ctx, inner, 32);
    sha256_final(&ctx, out_32);

    lila_secure_zero(kblock, sizeof(kblock));
    lila_secure_zero(ipad, sizeof(ipad));
    lila_secure_zero(opad, sizeof(opad));
    lila_secure_zero(inner, sizeof(inner));
}

void lila_pbkdf2_hmac_sha256(
    const uint8_t *password, size_t pass_len,
    const uint8_t *salt, size_t salt_len,
    uint32_t iterations,
    uint8_t out_32[32]
) {
    if (iterations == 0) iterations = 1;
    uint8_t salt_blk[LILA_OIA_SALT_LEN + 4];
    size_t sl = (salt_len > LILA_OIA_SALT_LEN) ? LILA_OIA_SALT_LEN : salt_len;
    if (salt && sl > 0) memcpy(salt_blk, salt, sl);
    salt_blk[sl + 0] = 0;
    salt_blk[sl + 1] = 0;
    salt_blk[sl + 2] = 0;
    salt_blk[sl + 3] = 1; /* block index = 1 */

    uint8_t u[32], t[32];
    lila_hmac_sha256(password, pass_len, salt_blk, sl + 4, u);
    memcpy(t, u, 32);

    for (uint32_t it = 1; it < iterations; ++it) {
        lila_hmac_sha256(password, pass_len, u, 32, u);
        for (int j = 0; j < 32; ++j) t[j] ^= u[j];
    }

    memcpy(out_32, t, 32);
    lila_secure_zero(u, sizeof(u));
    lila_secure_zero(t, sizeof(t));
    lila_secure_zero(salt_blk, sizeof(salt_blk));
}

/* ------------------------------------------------------------------------- */
/* 2. Owner Identity & Authentication State Machine                          */
/* ------------------------------------------------------------------------- */

void lila_oia_init(LilaOiaState *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    memcpy(st->profile.magic, "LOIA", 4);
    st->profile.version = 1;
}

static int eq_ci(const char *a, const char *b) {
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
        a++; b++;
    }
    return (*a == '\0' && *b == '\0');
}

LilaOiaStatus lila_oia_enroll(
    LilaOiaState *st,
    const char *phrase,
    const char *confirmation,
    const uint8_t salt_16[LILA_OIA_SALT_LEN],
    uint32_t iterations
) {
    if (!st || !phrase || !confirmation || !salt_16) return LILA_OIA_ERR_INVALID_ARG;
    if (st->profile.enrolled) return LILA_OIA_ERR_ALREADY_SET;

    size_t plen = strlen(phrase);
    if (plen < LILA_OIA_MIN_PHRASE || plen > LILA_OIA_MAX_PHRASE) return LILA_OIA_ERR_TOO_SHORT;
    if (strcmp(phrase, confirmation) != 0) return LILA_OIA_ERR_MISMATCH;
    if (eq_ci(phrase, "approve") || eq_ci(phrase, "reject") || eq_ci(phrase, "challenge")) {
        return LILA_OIA_ERR_RESERVED;
    }

    uint32_t iters = (iterations > 0) ? iterations : LILA_OIA_PBKDF2_ITERS;
    memcpy(st->profile.magic, "LOIA", 4);
    st->profile.version    = 1;
    st->profile.iterations = iters;
    memcpy(st->profile.salt, salt_16, LILA_OIA_SALT_LEN);
    lila_pbkdf2_hmac_sha256((const uint8_t *)phrase, plen, salt_16, LILA_OIA_SALT_LEN, iters, st->profile.hash);
    st->profile.enrolled   = 1;
    st->failed_attempts    = 0;
    st->lockout_until_ms   = 0;
    return LILA_OIA_OK;
}

LilaOiaStatus lila_oia_verify(LilaOiaState *st, const char *phrase, uint64_t now_ms) {
    if (!st || !phrase) return LILA_OIA_ERR_INVALID_ARG;
    if (!st->profile.enrolled) return LILA_OIA_ERR_NOT_ENROLLED;
    if (st->lockout_until_ms > 0 && now_ms < st->lockout_until_ms) {
        return LILA_OIA_ERR_LOCKED_OUT;
    }

    size_t plen = strlen(phrase);
    uint8_t cand[32];
    lila_pbkdf2_hmac_sha256(
        (const uint8_t *)phrase, plen,
        st->profile.salt, LILA_OIA_SALT_LEN,
        st->profile.iterations,
        cand
    );
    int ok = lila_ct_equal(cand, st->profile.hash, 32);
    lila_secure_zero(cand, sizeof(cand));

    if (ok) {
        st->failed_attempts  = 0;
        st->lockout_until_ms = 0;
        return LILA_OIA_OK;
    }
    st->failed_attempts++;
    if (st->failed_attempts >= 5) {
        /* Exponential backoff: 15s, 30s, 60s... capped at 5 min */
        uint32_t shift = (st->failed_attempts > 9) ? 4u : (st->failed_attempts - 5u);
        uint64_t wait_ms = (uint64_t)15000u << shift;
        if (wait_ms > 300000u) wait_ms = 300000u;
        st->lockout_until_ms = now_ms + wait_ms;
    }
    return LILA_OIA_ERR_WRONG_PHRASE;
}
