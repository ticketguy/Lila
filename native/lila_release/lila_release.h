/*
 * lila_release.h — Protected promotion / rollback kernel for Nexora
 *
 * Deliberately independent of the model, the daemon, and lila_evolve: it
 * depends only on libc, filesystem and rt_sha256 so that a rollback still
 * works when the evolution engine or model is broken.
 */
#ifndef LILA_RELEASE_H
#define LILA_RELEASE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_REL_VERSION_CAP 48
#define LILA_REL_COMPONENT_CAP 64
#define LILA_REL_DIGEST_CAP 65
#define LILA_REL_PATH_CAP 512

typedef struct {
    char     version[LILA_REL_VERSION_CAP];
    char     parent_version[LILA_REL_VERSION_CAP];
    char     candidate_id[LILA_REL_VERSION_CAP];
    char     proposal_id[LILA_REL_VERSION_CAP];
    char     evaluation_id[LILA_REL_VERSION_CAP];
    char     approval_binding_hash[LILA_REL_DIGEST_CAP];
    char     artifact_digest[LILA_REL_DIGEST_CAP];
    uint64_t promoted_ms;
} LilaReleaseRecord;

/* Move an evaluated candidate into an immutable version directory, update
 * active/ and last_known_good, and append to the hash-chained promotion ledger.
 * `oia_marker` must be "oia:verified". `candidate_digest` must match the
 * SHA-256 of the artifact bytes. Returns 0 on success. */
int lila_release_promote(const char *root, const char *component_id, const char *version,
                         const char *parent_version, const char *candidate_id,
                         const char *proposal_id, const char *evaluation_id,
                         const char *artifact_src_path, const char *candidate_digest,
                         const char *eval_digest, const char *approval_binding_hash,
                         const char *oia_marker, char *err, size_t err_cap);

/* Restore target_version (or the previous/last-known-good version when empty).
 * Accepts marker "oia:verified" or "auto:regression". Writes rollback-log and
 * updates active/ + last_known_good. Returns 0 on success. */
int lila_release_rollback(const char *root, const char *component_id, const char *target_version,
                          const char *marker, char *err, size_t err_cap);

int lila_release_last_known_good(const char *root, const char *component_id,
                                 char out_version[LILA_REL_VERSION_CAP]);
int lila_release_active_digest(const char *root, const char *component_id,
                               char out_digest[LILA_REL_DIGEST_CAP]);
int lila_release_lineage_json(const char *root, const char *component_id, char *out, size_t out_cap);
int lila_release_verify_ledger(const char *root, int *out_bad_seq);
int lila_release_status_json(const char *root, char *out, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_RELEASE_H */
