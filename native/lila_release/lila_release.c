/*
 * lila_release.c — protected promotion & rollback kernel
 */
#include "lila_release.h"
#include "../lila_runtime/rt_sha256.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#  include <direct.h>
#else
#  include <sys/stat.h>
#  include <unistd.h>
#endif

static void rsafe(char *d, size_t cap, const char *s) {
    if (!d || cap == 0) return;
    if (!s) { d[0] = '\0'; return; }
    size_t n = strlen(s);
    if (n >= cap) n = cap - 1;
    memcpy(d, s, n);
    d[n] = '\0';
}

static uint64_t rnow_ms(void) {
    time_t t = time(NULL);
    return (uint64_t)t * 1000ULL;
}

static void mkdir_p(const char *path) {
    char tmp[LILA_REL_PATH_CAP];
    rsafe(tmp, sizeof(tmp), path);
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/' || *p == '\\') {
            char sep = *p; *p = '\0';
#ifdef _WIN32
            (void)sep; _mkdir(tmp);
#else
            mkdir(tmp, 0700);
#endif
            *p = sep;
        }
    }
#ifdef _WIN32
    _mkdir(tmp);
#else
    mkdir(tmp, 0700);
#endif
}

static int read_all(const char *path, unsigned char **out, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return -1; }
    unsigned char *buf = (unsigned char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -1; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[n] = 0;
    *out = buf;
    *out_len = n;
    return 0;
}

static int write_atomic(const char *path, const void *data, size_t len) {
    char tmp[LILA_REL_PATH_CAP + 8];
    if (snprintf(tmp, sizeof(tmp), "%s.tmp", path) >= (int)sizeof(tmp)) return -1;
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    size_t wn = fwrite(data, 1, len, f);
    fflush(f);
#ifndef _WIN32
    fsync(fileno(f));
#endif
    int crc = fclose(f);
    if (wn != len || crc != 0) { remove(tmp); return -1; }
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}

static int copy_file_atomic(const char *src, const char *dst) {
    unsigned char *buf = NULL; size_t len = 0;
    if (read_all(src, &buf, &len) != 0) return -1;
    int rc = write_atomic(dst, buf, len);
    free(buf);
    return rc;
}

static void sha256_file(const char *path, char out_hex[LILA_REL_DIGEST_CAP]) {
    unsigned char *buf = NULL; size_t len = 0;
    if (read_all(path, &buf, &len) != 0) { out_hex[0] = '\0'; return; }
    rt_sha256_hex(buf, len, out_hex);
    free(buf);
}

static int parse_record_json(const char *line, LilaReleaseRecord *r) {
    memset(r, 0, sizeof(*r));
    const char *p;
#define RGET(field, key) do { \
        char pat[48]; snprintf(pat, sizeof(pat), "\"%s\":\"", key); \
        p = strstr(line, pat); \
        if (p) { p += strlen(pat); size_t i = 0; \
            while (*p && *p != '"' && i + 1 < sizeof(r->field)) r->field[i++] = *p++; \
            r->field[i] = '\0'; } \
    } while (0)
    RGET(version, "version"); RGET(parent_version, "parent_version");
    RGET(candidate_id, "candidate_id"); RGET(proposal_id, "proposal_id");
    RGET(evaluation_id, "evaluation_id"); RGET(approval_binding_hash, "approval_binding_hash");
    RGET(artifact_digest, "artifact_digest");
#undef RGET
    p = strstr(line, "\"promoted_ms\":");
    if (p) r->promoted_ms = (uint64_t)strtoull(p + 14, NULL, 10);
    return r->version[0] ? 0 : -1;
}

static void version_dir(const char *root, const char *comp, const char *ver, char *out, size_t cap) {
    snprintf(out, cap, "%s/release/versions/%s/%s", root, comp, ver);
}

static int write_component_pointer(const char *root, const char *dir, const char *comp, const char *version) {
    char d[LILA_REL_PATH_CAP], p[LILA_REL_PATH_CAP + 96];
    snprintf(d, sizeof(d), "%s/release/%s", root, dir);
    mkdir_p(d);
    snprintf(p, sizeof(p), "%s/%s.txt", d, comp);
    return write_atomic(p, version, strlen(version));
}

static int read_component_pointer(const char *root, const char *dir, const char *comp, char *out, size_t cap) {
    char p[LILA_REL_PATH_CAP + 96];
    snprintf(p, sizeof(p), "%s/release/%s/%s.txt", root, dir, comp);
    unsigned char *buf = NULL; size_t len = 0;
    if (read_all(p, &buf, &len) != 0) return -1;
    if (len >= cap) len = cap - 1;
    memcpy(out, buf, len);
    out[len] = '\0';
    free(buf);
    return 0;
}

static void ledger_hash(const char *payload_without_hash, const char *prev, char out[LILA_REL_DIGEST_CAP]) {
    const char *p = (prev && prev[0]) ? prev : "GENESIS";
    const char *d = payload_without_hash ? payload_without_hash : "";
    unsigned char buf[4096];
    size_t pl = strlen(p), dl = strlen(d);
    if (pl + 1 + dl > sizeof(buf)) { out[0] = '\0'; return; }
    memcpy(buf, p, pl);
    buf[pl] = '|';
    memcpy(buf + pl + 1, d, dl);
    rt_sha256_hex(buf, pl + 1 + dl, out);
}

static int ledger_last_hash(const char *root, const char *file, char out[LILA_REL_DIGEST_CAP]) {
    char path[LILA_REL_PATH_CAP + 128];
    snprintf(path, sizeof(path), "%s/release/%s", root, file);
    FILE *f = fopen(path, "rb");
    rsafe(out, LILA_REL_DIGEST_CAP, "GENESIS");
    if (!f) return 0;
    char line[2048], last[2048];
    last[0] = '\0';
    while (fgets(line, sizeof(line), f)) {
        if (strlen(line) > 2) rsafe(last, sizeof(last), line);
    }
    fclose(f);
    if (!last[0]) return 0;
    const char *h = strstr(last, "\"hash\":\"");
    if (!h) return 0;
    h += 8;
    size_t i = 0;
    while (*h && *h != '"' && i + 1 < LILA_REL_DIGEST_CAP) out[i++] = *h++;
    out[i] = '\0';
    return 0;
}

static int ledger_append(const char *root, const char *file, const char *payload_fields) {
    char dir[LILA_REL_PATH_CAP], path[LILA_REL_PATH_CAP + 128], prev[LILA_REL_DIGEST_CAP], hash[LILA_REL_DIGEST_CAP];
    snprintf(dir, sizeof(dir), "%s/release", root);
    mkdir_p(dir);
    snprintf(path, sizeof(path), "%s/%s", dir, file);
    ledger_last_hash(root, file, prev);
    char payload[1800];
    int pn = snprintf(payload, sizeof(payload), "{%s", payload_fields);
    if (pn <= 0 || (size_t)pn >= sizeof(payload)) return -1;
    ledger_hash(payload, prev, hash);
    char line[3072];
    int n = snprintf(line, sizeof(line), "%s,\"prev_hash\":\"%s\",\"hash\":\"%s\"}\n", payload, prev, hash);
    if (n <= 0 || (size_t)n >= sizeof(line)) return -1;
    FILE *f = fopen(path, "ab");
    if (!f) return -1;
    size_t wn = fwrite(line, 1, (size_t)n, f);
    fflush(f);
    fclose(f);
    return wn == (size_t)n ? 0 : -1;
}

int lila_release_promote(const char *root, const char *component_id, const char *version,
                         const char *parent_version, const char *candidate_id,
                         const char *proposal_id, const char *evaluation_id,
                         const char *artifact_src_path, const char *candidate_digest,
                         const char *eval_digest, const char *approval_binding_hash,
                         const char *oia_marker, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!root || !component_id || !component_id[0] || !version || !version[0] || !artifact_src_path ||
        !oia_marker || strcmp(oia_marker, "oia:verified") != 0) {
        if (err && err_cap) rsafe(err, err_cap, "release_promote_requires_verified_oia_and_args");
        return -1;
    }
    if (!eval_digest || !eval_digest[0] || !approval_binding_hash || !approval_binding_hash[0]) {
        if (err && err_cap) rsafe(err, err_cap, "missing_eval_or_binding_digest");
        return -1;
    }
    char actual_digest[LILA_REL_DIGEST_CAP];
    sha256_file(artifact_src_path, actual_digest);
    if (!actual_digest[0]) {
        if (err && err_cap) rsafe(err, err_cap, "artifact_unreadable");
        return -1;
    }
    if (candidate_digest && candidate_digest[0] && strcmp(candidate_digest, actual_digest) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "artifact_digest_mismatch");
        return -1;
    }

    char vdir[1024], art_dst[1100], rec_path[1100];
    version_dir(root, component_id, version, vdir, sizeof(vdir));
    char vcheck[1100];
    snprintf(vcheck, sizeof(vcheck), "%s/artifact", vdir);
    FILE *ex = fopen(vcheck, "rb");
    if (ex) {
        fclose(ex);
        if (err && err_cap) rsafe(err, err_cap, "version_already_exists");
        return -1;
    }
    mkdir_p(vdir);
    snprintf(art_dst, sizeof(art_dst), "%s/artifact", vdir);
    if (copy_file_atomic(artifact_src_path, art_dst) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "artifact_copy_failed");
        return -1;
    }
    uint64_t now = rnow_ms();
    snprintf(rec_path, sizeof(rec_path), "%s/record.json", vdir);
    char rec[2048];
    int rn = snprintf(rec, sizeof(rec),
        "{\"version\":\"%s\",\"parent_version\":\"%s\",\"candidate_id\":\"%s\",\"proposal_id\":\"%s\","
        "\"evaluation_id\":\"%s\",\"approval_binding_hash\":\"%s\",\"artifact_digest\":\"%s\","
        "\"eval_digest\":\"%s\",\"promoted_ms\":%llu}",
        version, parent_version ? parent_version : "", candidate_id ? candidate_id : "",
        proposal_id ? proposal_id : "", evaluation_id ? evaluation_id : "",
        approval_binding_hash, actual_digest, eval_digest, (unsigned long long)now);
    if (rn <= 0 || write_atomic(rec_path, rec, (size_t)rn) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "record_write_failed");
        return -1;
    }
    /* active copy and last-known-good pointer */
    char adir[1024], active_path[1200];
    snprintf(adir, sizeof(adir), "%s/release/active", root);
    mkdir_p(adir);
    snprintf(active_path, sizeof(active_path), "%s/%s", adir, component_id);
    if (copy_file_atomic(art_dst, active_path) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "active_copy_failed");
        return -1;
    }
    (void)write_component_pointer(root, "last_known_good", component_id, version);
    char fields[1600];
    snprintf(fields, sizeof(fields),
        "\"seq\":%llu,\"ts_ms\":%llu,\"type\":\"promote\",\"component_id\":\"%s\",\"version\":\"%s\","
        "\"parent_version\":\"%s\",\"candidate_id\":\"%s\",\"proposal_id\":\"%s\",\"evaluation_id\":\"%s\","
        "\"candidate_digest\":\"%s\",\"eval_digest\":\"%s\",\"approval_binding_hash\":\"%s\","
        "\"artifact_digest\":\"%s\"",
        (unsigned long long)now, (unsigned long long)now, component_id, version,
        parent_version ? parent_version : "", candidate_id ? candidate_id : "",
        proposal_id ? proposal_id : "", evaluation_id ? evaluation_id : "",
        candidate_digest ? candidate_digest : actual_digest, eval_digest, approval_binding_hash,
        actual_digest);
    if (ledger_append(root, "promotion-ledger.jsonl", fields) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "ledger_append_failed");
        return -1;
    }
    /* Portable append-only component/version index (stdio only, no directory scan). */
    {
        char idir[1024], ipath[1200];
        mkdir_p(root);
        snprintf(idir, sizeof(idir), "%s/release", root);
        mkdir_p(idir);
        snprintf(ipath, sizeof(ipath), "%s/versions-index.tsv", idir);
        FILE *ix = fopen(ipath, "ab");
        if (!ix) {
            if (err && err_cap) rsafe(err, err_cap, "version_index_write_failed");
            return -1;
        }
        fprintf(ix, "%s\t%s\n", component_id, version);
        fclose(ix);
    }
    return 0;
}

int lila_release_rollback(const char *root, const char *component_id, const char *target_version,
                          const char *marker, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!root || !component_id || !component_id[0] || !marker ||
        (strcmp(marker, "oia:verified") != 0 && strcmp(marker, "auto:regression") != 0)) {
        if (err && err_cap) rsafe(err, err_cap, "rollback_requires_authorized_marker");
        return -1;
    }
    char current[LILA_REL_VERSION_CAP] = {0};
    (void)read_component_pointer(root, "last_known_good", component_id, current, sizeof(current));
    char target[LILA_REL_VERSION_CAP] = {0};
    if (target_version && target_version[0]) {
        rsafe(target, sizeof(target), target_version);
    } else if (current[0]) {
        char cur_dir[1024], cur_rec[1100];
        version_dir(root, component_id, current, cur_dir, sizeof(cur_dir));
        snprintf(cur_rec, sizeof(cur_rec), "%s/record.json", cur_dir);
        unsigned char *buf = NULL; size_t len = 0;
        if (read_all(cur_rec, &buf, &len) == 0) {
            LilaReleaseRecord r;
            if (parse_record_json((const char *)buf, &r) == 0 && r.parent_version[0])
                rsafe(target, sizeof(target), r.parent_version);
            free(buf);
        }
    }
    if (!target[0]) {
        if (err && err_cap) rsafe(err, err_cap, "no_previous_version");
        return -1;
    }
    char vdir[1024], art[1100], rec[1100], adir[1024], active[1200];
    version_dir(root, component_id, target, vdir, sizeof(vdir));
    snprintf(art, sizeof(art), "%s/artifact", vdir);
    snprintf(rec, sizeof(rec), "%s/record.json", vdir);
    unsigned char *art_data = NULL; size_t art_len = 0;
    if (read_all(art, &art_data, &art_len) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "target_version_missing");
        return -1;
    }
    unsigned char *rec_data = NULL; size_t rec_len = 0;
    if (read_all(rec, &rec_data, &rec_len) != 0) {
        free(art_data);
        if (err && err_cap) rsafe(err, err_cap, "target_record_missing");
        return -1;
    }
    LilaReleaseRecord rr;
    int prc = parse_record_json((const char *)rec_data, &rr);
    free(rec_data);
    if (prc != 0) {
        free(art_data);
        if (err && err_cap) rsafe(err, err_cap, "target_record_invalid");
        return -1;
    }
    char digest[LILA_REL_DIGEST_CAP];
    rt_sha256_hex(art_data, art_len, digest);
    free(art_data);
    if (strcmp(digest, rr.artifact_digest) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "target_artifact_digest_mismatch");
        return -1;
    }
    snprintf(adir, sizeof(adir), "%s/release/active", root);
    mkdir_p(adir);
    snprintf(active, sizeof(active), "%s/%s", adir, component_id);
    char art_src[1100];
    snprintf(art_src, sizeof(art_src), "%s/artifact", vdir);
    if (copy_file_atomic(art_src, active) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "active_restore_failed");
        return -1;
    }
    (void)write_component_pointer(root, "last_known_good", component_id, target);
    char fields[1200];
    snprintf(fields, sizeof(fields),
        "\"seq\":%llu,\"ts_ms\":%llu,\"type\":\"rollback\",\"component_id\":\"%s\",\"from_version\":\"%s\","
        "\"to_version\":\"%s\",\"marker\":\"%s\",\"artifact_digest\":\"%s\"",
        (unsigned long long)rnow_ms(), (unsigned long long)rnow_ms(), component_id, current, target, marker, digest);
    if (ledger_append(root, "rollback-log.jsonl", fields) != 0) {
        if (err && err_cap) rsafe(err, err_cap, "rollback_log_failed");
        return -1;
    }
    return 0;
}

int lila_release_last_known_good(const char *root, const char *component_id,
                                 char out_version[LILA_REL_VERSION_CAP]) {
    if (!out_version) return -1;
    out_version[0] = '\0';
    if (!root || !component_id) return -1;
    return read_component_pointer(root, "last_known_good", component_id, out_version, LILA_REL_VERSION_CAP);
}

int lila_release_active_digest(const char *root, const char *component_id,
                               char out_digest[LILA_REL_DIGEST_CAP]) {
    if (!out_digest) return -1;
    out_digest[0] = '\0';
    char p[LILA_REL_PATH_CAP];
    snprintf(p, sizeof(p), "%s/release/active/%s", root, component_id);
    sha256_file(p, out_digest);
    return out_digest[0] ? 0 : -1;
}

int lila_release_lineage_json(const char *root, const char *component_id, char *out, size_t out_cap) {
    if (!root || !out || out_cap < 128) return -1;
    size_t o = (size_t)snprintf(out, out_cap, "{\"component_id\":\"%s\",\"nodes\":[", component_id ? component_id : "");
    int first = 1;
    char ipath[1100];
    snprintf(ipath, sizeof(ipath), "%s/release/versions-index.tsv", root);
    FILE *ix = fopen(ipath, "rb");
    if (ix) {
        char line[256];
        while (fgets(line, sizeof(line), ix) && o + 800 < out_cap) {
            size_t ll = strlen(line);
            while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = '\0';
            char *tab = strchr(line, '\t');
            if (!tab) continue;
            *tab = '\0';
            if (!component_id || strcmp(line, component_id) != 0) continue;
            char ver[LILA_REL_VERSION_CAP];
            rsafe(ver, sizeof(ver), tab + 1);
            char dir[1024], recp[1200];
            snprintf(dir, sizeof(dir), "%s/release/versions/%s", root, line);
            snprintf(recp, sizeof(recp), "%s/%s/record.json", dir, ver);
            unsigned char *buf = NULL; size_t len = 0;
            if (read_all(recp, &buf, &len) != 0) continue;
            LilaReleaseRecord r;
            if (parse_record_json((const char *)buf, &r) == 0) {
                int w = snprintf(out + o, out_cap - o,
                    "%s{\"version\":\"%s\",\"parent_version\":\"%s\",\"candidate_id\":\"%s\","
                    "\"proposal_id\":\"%s\",\"evaluation_id\":\"%s\",\"approval_binding_hash\":\"%s\","
                    "\"artifact_digest\":\"%s\",\"promoted_ms\":%llu}",
                    first ? "" : ",", r.version, r.parent_version, r.candidate_id, r.proposal_id,
                    r.evaluation_id, r.approval_binding_hash, r.artifact_digest,
                    (unsigned long long)r.promoted_ms);
                if (w > 0 && (size_t)w < out_cap - o) { o += (size_t)w; first = 0; }
            }
            free(buf);
        }
        fclose(ix);
    }
    if (o + 3 >= out_cap) return -1;
    o += (size_t)snprintf(out + o, out_cap - o, "]}");
    return (int)o;
}

static int verify_ledger_file(const char *root, const char *file, int *out_bad) {
    char path[LILA_REL_PATH_CAP + 128];
    snprintf(path, sizeof(path), "%s/release/%s", root, file);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char line[3072], prev[LILA_REL_DIGEST_CAP];
    rsafe(prev, sizeof(prev), "GENESIS");
    int seq = 0, bad = 0;
    while (fgets(line, sizeof(line), f)) {
        seq++;
        size_t ll = strlen(line);
        while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = '\0';
        const char *ph = strstr(line, "\"prev_hash\":\"");
        const char *hh = strstr(line, "\"hash\":\"");
        if (!ph || !hh) { bad = seq; break; }
        char stored_prev[LILA_REL_DIGEST_CAP], stored_hash[LILA_REL_DIGEST_CAP];
        ph += 13; size_t i = 0; while (*ph && *ph != '"' && i + 1 < sizeof(stored_prev)) stored_prev[i++] = *ph++; stored_prev[i] = 0;
        hh += 8; i = 0; while (*hh && *hh != '"' && i + 1 < sizeof(stored_hash)) stored_hash[i++] = *hh++; stored_hash[i] = 0;
        if (strcmp(stored_prev, prev) != 0) { bad = seq; break; }
        /* recompute hash over the line prefix before ,"prev_hash" */
        const char *cut = strstr(line, ",\"prev_hash\":\"");
        if (!cut) { bad = seq; break; }
        size_t plen = (size_t)(cut - line);
        char payload[3072];
        if (plen >= sizeof(payload)) { bad = seq; break; }
        memcpy(payload, line, plen);
        payload[plen] = '\0';
        char expect[LILA_REL_DIGEST_CAP];
        ledger_hash(payload, prev, expect);
        if (strcmp(expect, stored_hash) != 0) { bad = seq; break; }
        rsafe(prev, sizeof(prev), stored_hash);
    }
    fclose(f);
    if (out_bad) *out_bad = bad;
    return bad ? -1 : 0;
}

int lila_release_verify_ledger(const char *root, int *out_bad_seq) {
    if (out_bad_seq) *out_bad_seq = 0;
    if (!root) return -1;
    int bad1 = 0, bad2 = 0;
    (void)verify_ledger_file(root, "promotion-ledger.jsonl", &bad1);
    (void)verify_ledger_file(root, "rollback-log.jsonl", &bad2);
    if (out_bad_seq) *out_bad_seq = bad1 ? bad1 : bad2;
    return (bad1 || bad2) ? -1 : 0;
}

int lila_release_status_json(const char *root, char *out, size_t out_cap) {
    if (!root || !out || out_cap < 128) return -1;
    int bad = 0;
    int ok = lila_release_verify_ledger(root, &bad) == 0;
    size_t o = (size_t)snprintf(out, out_cap, "{\"ledger_ok\":%s,\"components\":[", ok ? "true" : "false");
    int first = 1;
    char comps[64][LILA_REL_COMPONENT_CAP];
    int ncomp = 0;
    char ipath[1100];
    snprintf(ipath, sizeof(ipath), "%s/release/versions-index.tsv", root);
    FILE *ix = fopen(ipath, "rb");
    if (ix) {
        char line[256];
        while (fgets(line, sizeof(line), ix) && ncomp < 64) {
            size_t ll = strlen(line);
            while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = '\0';
            char *tab = strchr(line, '\t');
            if (!tab) continue;
            *tab = '\0';
            int seen = 0;
            for (int i = 0; i < ncomp; ++i) {
                if (strcmp(comps[i], line) == 0) { seen = 1; break; }
            }
            if (!seen) rsafe(comps[ncomp++], sizeof(comps[0]), line);
        }
        fclose(ix);
    }
    for (int i = 0; i < ncomp && o + 400 < out_cap; ++i) {
        char lkg[LILA_REL_VERSION_CAP] = {0};
        (void)read_component_pointer(root, "last_known_good", comps[i], lkg, sizeof(lkg));
        int w = snprintf(out + o, out_cap - o,
            "%s{\"component\":\"%s\",\"last_known_good\":\"%s\"}",
            first ? "" : ",", comps[i], lkg);
        if (w > 0 && (size_t)w < out_cap - o) { o += (size_t)w; first = 0; }
    }
    if (o + 3 >= out_cap) return -1;
    o += (size_t)snprintf(out + o, out_cap - o, "]}");
    return (int)o;
}
