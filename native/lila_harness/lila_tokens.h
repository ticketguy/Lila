/*
 * lila_tokens.h — Standalone Pure-C11 capability tokens for the Lila harness
 *
 * A token grants one principal one tool on one target (exact, "*", or "prefix*")
 * until an expiry with an optional use limit. Every token carries an
 * HMAC-SHA256 signature over its canonical fields, so a persisted store can be
 * verified and tampered entries rejected on load. Tokens are issued explicitly
 * by the owner API or automatically after a verified OIA approval, can be
 * revoked individually or all at once, and are consumed at dispatch time.
 */
#ifndef LILA_TOKENS_H
#define LILA_TOKENS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_TOKEN_MAX 64
#define LILA_TOKEN_ID_CAP 32
#define LILA_TOKEN_PRINCIPAL_CAP 32
#define LILA_TOKEN_SIG_CAP 65
#define LILA_TOKEN_SECRET_CAP 65

typedef struct {
    int      used;
    char     id[LILA_TOKEN_ID_CAP];
    char     principal[LILA_TOKEN_PRINCIPAL_CAP]; /* "owner", "subagent:<role>", ... */
    char     tool[64];
    char     target[128];
    char     note[96];
    uint64_t issued_ms;
    uint64_t expires_ms;   /* 0 = never expires */
    int      max_uses;     /* <=0 = unlimited until expiry */
    int      uses;
    char     sig[LILA_TOKEN_SIG_CAP]; /* HMAC-SHA256 hex over canonical fields */
} LilaCapToken;

typedef struct {
    LilaCapToken toks[LILA_TOKEN_MAX];
    uint32_t     seq;
    uint8_t      secret[32];   /* HMAC key; random per install when set */
    int          has_secret;
    int          rejected_on_load; /* entries dropped by signature/format checks */
} LilaTokenStore;

void lila_tokens_init(LilaTokenStore *s);

/* Set a 32-byte signing key (e.g. loaded from the key file). */
void lila_tokens_set_secret(LilaTokenStore *s, const uint8_t secret[32]);
/* Set the signing key from 64-hex text. Returns 0 on success. */
int  lila_tokens_set_secret_hex(LilaTokenStore *s, const char *hex);
/* Fill the key from a 64-hex string (e.g. read from disk). */
int  lila_tokens_export_secret_hex(const LilaTokenStore *s, char out[LILA_TOKEN_SECRET_CAP]);

/* Issue a token bound to a principal. principal NULL/"" defaults to "owner".
 * Returns 0 and writes id on success, <0 when full/invalid. */
int lila_tokens_issue_for(LilaTokenStore *s, const char *principal, const char *tool,
                          const char *target, const char *note, uint64_t ttl_ms, int max_uses,
                          uint64_t now_ms, char out_id[LILA_TOKEN_ID_CAP]);

/* Issue for the default "owner" principal. */
int lila_tokens_issue(LilaTokenStore *s, const char *tool, const char *target,
                      const char *note, uint64_t ttl_ms, int max_uses,
                      uint64_t now_ms, char out_id[LILA_TOKEN_ID_CAP]);

/* Returns 1 and consumes one use when an active, signature-valid token for
 * this principal matches tool+target. Returns 0 otherwise, and writes a short
 * reason code into out_reason when provided (e.g. "principal_mismatch",
 * "bad_signature", "denied_by_policy", "expired", "none"). */
int lila_tokens_check_and_consume_for(LilaTokenStore *s, const char *principal,
                                      const char *tool, const char *target,
                                      uint64_t now_ms, char out_reason[32]);

/* Default-principal wrapper ("owner"). */
int lila_tokens_check_and_consume(LilaTokenStore *s, const char *tool, const char *target,
                                  uint64_t now_ms);

/* Revoke by id, or pass "all" to revoke every token. Returns count revoked.
 * With a principal, only that principal's tokens are revoked. */
int lila_tokens_revoke_for(LilaTokenStore *s, const char *principal, const char *id);
int lila_tokens_revoke(LilaTokenStore *s, const char *id);

int lila_tokens_count_active(const LilaTokenStore *s, uint64_t now_ms);
int lila_tokens_count_active_for(const LilaTokenStore *s, const char *principal, uint64_t now_ms);

/* Verify one token's HMAC signature against the store key. Returns 1 if valid. */
int lila_tokens_verify_token(const LilaTokenStore *s, const LilaCapToken *t);

/* Persist the store as TSV (with signatures) and reload it, rejecting any
 * entry whose signature or format is invalid. save returns 0 on success. */
int lila_tokens_save(const LilaTokenStore *s, const char *path);
int lila_tokens_load(LilaTokenStore *s, const char *path);

/* JSON: {"count":N,"tokens":[{"id","principal","tool","target","note","expires_in_ms","uses_left","sig_ok"}...]} */
int lila_tokens_json(const LilaTokenStore *s, uint64_t now_ms, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_TOKENS_H */
