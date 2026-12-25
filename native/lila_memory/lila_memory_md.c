/*
 * lila_memory_md.c — Markdown filesystem backend for the Lila Memory Engine
 *
 * Layout under root:
 *   facts/<id>.md, preferences/, constraints/, projects/, procedures/,
 *   episodes/, failures/, state/<scope>.md
 *
 * Each entry file is Markdown with line-oriented front matter and a SHA-256
 * content seal. Writes are temp-file + rename. Entries are re-scanned on init.
 */

#include "lila_memory_internal.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  include <windows.h>
#  include <direct.h>
#  define mem_mkdir(p) _mkdir(p)
#else
#  include <dirent.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <unistd.h>
#  define mem_mkdir(p) mkdir((p), 0700)
#endif

/* ------------------------------------------------------------------ */
/* filesystem helpers                                                 */
/* ------------------------------------------------------------------ */

static void mkdir_p(const char *path) {
    char tmp[LILA_MEM_PATH_CAP];
    lila_mem_safe_copy(tmp, sizeof(tmp), path);
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/' || *p == '\\') {
            char sep = *p;
            *p = '\0';
            if (tmp[0]) mem_mkdir(tmp);
            *p = sep;
        }
    }
    if (tmp[0]) mem_mkdir(tmp);
}

static const char *dir_for_type(LilaMemType t) {
    switch (t) {
        case LILA_MEM_FACT: return "facts";
        case LILA_MEM_PREFERENCE: return "preferences";
        case LILA_MEM_CONSTRAINT: return "constraints";
        case LILA_MEM_PROJECT: return "projects";
        case LILA_MEM_PROCEDURE: return "procedures";
        case LILA_MEM_EPISODE: return "episodes";
        case LILA_MEM_FAILURE: return "failures";
        case LILA_MEM_WORKING_STATE: return "state";
        default: return "facts";
    }
}

static int entry_path(const LilaMemoryEngine *mem, const LilaMemEntry *e, char *out, size_t cap) {
    if (e->path[0]) { lila_mem_safe_copy(out, cap, e->path); return 0; }
    int n = snprintf(out, cap, "%s/%s/%s.md", mem->root, dir_for_type(e->type), e->id);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static int read_file_text(const char *path, char *out, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t n = fread(out, 1, cap - 1, f);
    fclose(f);
    out[n] = '\0';
    return (int)n;
}

static int write_file_atomic(const char *path, const char *data) {
    char tmp[LILA_MEM_PATH_CAP + 8];
    if (snprintf(tmp, sizeof(tmp), "%s.tmp", path) >= (int)sizeof(tmp)) return -1;
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    size_t len = strlen(data);
    size_t wn = fwrite(data, 1, len, f);
    int close_rc = fclose(f);
    if (wn != len || close_rc != 0) { remove(tmp); return -1; }
#ifdef _WIN32
    remove(path);
#endif
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}

/* ------------------------------------------------------------------ */
/* front matter parse / write                                         */
/* ------------------------------------------------------------------ */

static void trim_inplace(char *s) {
    if (!s) return;
    char *p = s;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (p != s) memmove(s, p, strlen(p) + 1);
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r' || s[n - 1] == '\n')) {
        s[--n] = '\0';
    }
}

static void unquote_inplace(char *s) {
    size_t n = strlen(s);
    if (n >= 2 && s[0] == '"' && s[n - 1] == '"') {
        memmove(s, s + 1, n - 2);
        s[n - 2] = '\0';
    }
}

static int parse_entry_file(const char *path, LilaMemEntry *e) {
    char *buf = (char *)malloc(65536);
    if (!buf) return -1;
    int n = read_file_text(path, buf, 65536);
    if (n <= 0) { free(buf); return -1; }

    memset(e, 0, sizeof(*e));
    lila_mem_safe_copy(e->path, sizeof(e->path), path);
    e->integrity_ok = 1;
    e->type = LILA_MEM_FACT;
    e->epistemic = LILA_EPI_OBSERVED;
    e->confidence = 0.8f;
    lila_mem_safe_copy(e->scope, sizeof(e->scope), "global");
    lila_mem_safe_copy(e->room, sizeof(e->room), "owner");

    char *p = buf;
    if (strncmp(p, "---", 3) != 0) {
        /* still allow plain markdown: id from filename, body is whole file */
        const char *base = strrchr(path, '/');
        if (!base) base = strrchr(path, '\\');
        base = base ? base + 1 : path;
        lila_mem_safe_copy(e->id, sizeof(e->id), base);
        char *dot = strrchr(e->id, '.');
        if (dot) *dot = '\0';
        lila_mem_safe_copy(e->body, sizeof(e->body), buf);
        e->created_ms = e->updated_ms = lila_mem_now_ms();
        lila_mem_entry_compute_seal(e);
        free(buf);
        return 0;
    }
    p += 3;
    while (*p == '\r' || *p == '\n') p++;

    int closed = 0;
    char file_sha[80] = {0};
    while (*p) {
        char *line = p;
        char *nl = strchr(p, '\n');
        if (nl) { *nl = '\0'; p = nl + 1; } else { p += strlen(p); }
        trim_inplace(line);
        if (strcmp(line, "---") == 0) { closed = 1; break; }
        if (!line[0]) continue;
        char *colon = strchr(line, ':');
        if (!colon) continue;
        *colon = '\0';
        char *key = line;
        char *val = colon + 1;
        trim_inplace(key);
        trim_inplace(val);
        unquote_inplace(val);
        if (strcmp(key, "id") == 0) lila_mem_safe_copy(e->id, sizeof(e->id), val);
        else if (strcmp(key, "type") == 0) e->type = lila_mem_type_from_str(val);
        else if (strcmp(key, "scope") == 0) lila_mem_safe_copy(e->scope, sizeof(e->scope), val);
        else if (strcmp(key, "room") == 0) lila_mem_safe_copy(e->room, sizeof(e->room), val);
        else if (strcmp(key, "tags") == 0) lila_mem_safe_copy(e->tags, sizeof(e->tags), val);
        else if (strcmp(key, "confidence") == 0) {
            float c = (float)atof(val);
            if (c < 0.0f) c = 0.0f;
            if (c > 1.0f) c = 1.0f;
            e->confidence = c;
        } else if (strcmp(key, "epistemic") == 0) e->epistemic = lila_mem_epistemic_from_str(val);
        else if (strcmp(key, "source") == 0) lila_mem_safe_copy(e->source, sizeof(e->source), val);
        else if (strcmp(key, "created") == 0) e->created_ms = lila_mem_iso_to_ms(val);
        else if (strcmp(key, "updated") == 0) e->updated_ms = lila_mem_iso_to_ms(val);
        else if (strcmp(key, "valid_from") == 0) e->valid_from_ms = lila_mem_iso_to_ms(val);
        else if (strcmp(key, "valid_until") == 0) e->valid_until_ms = lila_mem_iso_to_ms(val);
        else if (strcmp(key, "supersedes") == 0) lila_mem_safe_copy(e->supersedes, sizeof(e->supersedes), val);
        else if (strcmp(key, "superseded_by") == 0) lila_mem_safe_copy(e->superseded_by, sizeof(e->superseded_by), val);
        else if (strcmp(key, "sha256") == 0) lila_mem_safe_copy(file_sha, sizeof(file_sha), val);
    }
    if (!closed) { free(buf); return -1; }
    while (*p == '\r' || *p == '\n') p++;
    lila_mem_safe_copy(e->body, sizeof(e->body), p);

    if (!e->id[0]) {
        /* derive from path filename */
        const char *base = strrchr(path, '/');
        if (!base) base = strrchr(path, '\\');
        base = base ? base + 1 : path;
        lila_mem_safe_copy(e->id, sizeof(e->id), base);
        char *dot = strrchr(e->id, '.');
        if (dot) *dot = '\0';
    }
    if (!e->body[0]) { free(buf); return -1; }
    lila_mem_entry_compute_seal(e);
    if (file_sha[0]) {
        char hex[65];
        lila_mem_sha256_hex(e->body, strlen(e->body), hex);
        if (strcmp(hex, file_sha) != 0) e->integrity_ok = 0;
    }
    free(buf);
    return 0;
}

static int write_entry_file(const LilaMemoryEngine *mem, const LilaMemEntry *e) {
    char path[LILA_MEM_PATH_CAP];
    if (entry_path(mem, e, path, sizeof(path)) != 0) return -1;
    char cd[32], ud[32], vf[32], vu[32], hex[65];
    lila_mem_ms_to_iso(e->created_ms, cd, sizeof(cd));
    lila_mem_ms_to_iso(e->updated_ms, ud, sizeof(ud));
    lila_mem_ms_to_iso(e->valid_from_ms, vf, sizeof(vf));
    lila_mem_ms_to_iso(e->valid_until_ms, vu, sizeof(vu));
    lila_mem_sha256_hex(e->body, strlen(e->body), hex);

    size_t cap = 8192 + strlen(e->body);
    char *doc = (char *)malloc(cap);
    if (!doc) return -1;
    int n = snprintf(doc, cap,
        "---\n"
        "id: %s\n"
        "type: %s\n"
        "scope: %s\n"
        "room: %s\n"
        "tags: %s\n"
        "confidence: %.3f\n"
        "epistemic: %s\n"
        "source: %s\n"
        "created: %s\n"
        "updated: %s\n"
        "valid_from: %s\n"
        "valid_until: %s\n"
        "supersedes: %s\n"
        "superseded_by: %s\n"
        "sha256: %s\n"
        "---\n\n%s",
        e->id, lila_mem_type_str(e->type), e->scope, e->room, e->tags,
        (double)e->confidence, lila_mem_epistemic_str(e->epistemic),
        e->source, cd, ud, vf, vu, e->supersedes, e->superseded_by, hex, e->body);
    int rc = -1;
    if (n > 0 && (size_t)n < cap) rc = write_file_atomic(path, doc);
    free(doc);
    return rc;
}

/* ------------------------------------------------------------------ */
/* scanning                                                           */
/* ------------------------------------------------------------------ */

static void scan_one_file(LilaMemoryEngine *mem, const char *path) {
    size_t len = strlen(path);
    if (len < 3 || strcmp(path + len - 3, ".md") != 0) return;
    LilaMemEntry e;
    if (parse_entry_file(path, &e) != 0) { mem->load_errors++; return; }
    int rc = lila_mem_engine_add(mem, &e);
    if (rc < 0) { mem->load_errors++; return; }
    if (!e.integrity_ok) mem->integrity_failures++;
}

static void scan_dir(LilaMemoryEngine *mem, const char *dir) {
#ifdef _WIN32
    char pat[LILA_MEM_PATH_CAP + 8];
    snprintf(pat, sizeof(pat), "%s\\*", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        char path[LILA_MEM_PATH_CAP];
        snprintf(path, sizeof(path), "%s\\%s", dir, fd.cFileName);
        scan_one_file(mem, path);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char path[LILA_MEM_PATH_CAP];
        snprintf(path, sizeof(path), "%.400s/%.95s", dir, de->d_name);
        scan_one_file(mem, path);
    }
    closedir(dp);
#endif
}

static int md_init(void *self, const char *root_dir) {
    LilaMemoryEngine *mem = (LilaMemoryEngine *)self;
    if (!mem || !root_dir || !root_dir[0]) return -1;
    lila_mem_safe_copy(mem->root, sizeof(mem->root), root_dir);
    mkdir_p(mem->root);
    static const char *const k_dirs[] = {
        "facts", "preferences", "constraints", "projects",
        "procedures", "episodes", "failures", "state", NULL
    };
    for (int i = 0; k_dirs[i]; ++i) {
        char sub[LILA_MEM_PATH_CAP];
        snprintf(sub, sizeof(sub), "%.450s/%.40s", mem->root, k_dirs[i]);
        mkdir_p(sub);
    }
    mem->count = 0;
    mem->load_errors = 0;
    mem->integrity_failures = 0;
    for (int i = 0; k_dirs[i]; ++i) {
        if (strcmp(k_dirs[i], "state") == 0) continue;
        char sub[LILA_MEM_PATH_CAP];
        snprintf(sub, sizeof(sub), "%.450s/%.40s", mem->root, k_dirs[i]);
        scan_dir(mem, sub);
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* remember / update / forget                                         */
/* ------------------------------------------------------------------ */

static uint64_t fnv1a64(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        h ^= (uint64_t)*p;
        h *= 1099511628211ULL;
    }
    return h;
}

static int md_remember(void *self, const LilaMemoryInput *in,
                       char *out_id, size_t id_cap, char *err, size_t err_cap) {
    LilaMemoryEngine *mem = (LilaMemoryEngine *)self;
    if (!mem || !in || !in->body || !in->body[0]) return -1;
    if (strlen(in->body) >= LILA_MEM_BODY_CAP) {
        if (err && err_cap) lila_mem_safe_copy(err, err_cap, "body_too_long");
        return -1;
    }
    if (lila_mem_has_injection(in->body) || (in->tags && lila_mem_has_injection(in->tags))) {
        if (err && err_cap) lila_mem_safe_copy(err, err_cap, "injection_suspected");
        return -1;
    }

    LilaMemEntry e;
    memset(&e, 0, sizeof(e));
    e.type = in->type ? in->type : LILA_MEM_FACT;
    e.epistemic = in->epistemic ? in->epistemic : LILA_EPI_OBSERVED;
    if (e.epistemic == LILA_EPI_VERIFIED && !in->source) e.epistemic = LILA_EPI_OBSERVED;
    e.confidence = (in->confidence >= 0.0f) ? in->confidence
                 : (e.epistemic == LILA_EPI_VERIFIED) ? 1.0f
                 : (e.epistemic == LILA_EPI_OBSERVED) ? 0.8f
                 : (e.epistemic == LILA_EPI_INFERRED) ? 0.4f : 0.2f;
    if (e.confidence < 0.0f) e.confidence = 0.0f;
    if (e.confidence > 1.0f) e.confidence = 1.0f;
    lila_mem_safe_copy(e.scope, sizeof(e.scope), (in->scope && in->scope[0]) ? in->scope : "global");
    lila_mem_safe_copy(e.room, sizeof(e.room), (in->room && in->room[0]) ? in->room : "owner");
    lila_mem_safe_copy(e.tags, sizeof(e.tags), in->tags ? in->tags : "");
    lila_mem_safe_copy(e.source, sizeof(e.source), in->source ? in->source : "");
    lila_mem_safe_copy(e.supersedes, sizeof(e.supersedes), in->supersedes ? in->supersedes : "");

    char redacted[LILA_MEM_BODY_CAP];
    lila_mem_redact_secrets(in->body, redacted, sizeof(redacted));
    lila_mem_safe_copy(e.body, sizeof(e.body), redacted);
    uint64_t now = lila_mem_now_ms();
    e.created_ms = now;
    e.updated_ms = now;
    e.valid_from_ms = in->valid_from_ms;
    e.valid_until_ms = in->valid_until_ms;
    e.integrity_ok = 1;

    if (in->id && in->id[0]) {
        if (lila_mem_sanitize_id(in->id, e.id, sizeof(e.id)) != 0) {
            if (err && err_cap) lila_mem_safe_copy(err, err_cap, "invalid_id");
            return -1;
        }
        if (lila_mem_engine_find(mem, e.id) >= 0) {
            if (err && err_cap) lila_mem_safe_copy(err, err_cap, "already_exists");
            return -1;
        }
    } else {
        uint64_t h = fnv1a64(e.body) ^ (now * 1099511628211ULL);
        for (int attempt = 0; attempt < 1000; ++attempt) {
            snprintf(e.id, sizeof(e.id), "%s-%08llx", lila_mem_type_str(e.type),
                     (unsigned long long)((h + (uint64_t)attempt) & 0xFFFFFFFFULL));
            if (lila_mem_engine_find(mem, e.id) < 0) break;
        }
    }
    lila_mem_entry_compute_seal(&e);
    char path[LILA_MEM_PATH_CAP];
    if (entry_path(mem, &e, path, sizeof(path)) != 0) return -1;
    lila_mem_safe_copy(e.path, sizeof(e.path), path);
    if (write_entry_file(mem, &e) != 0) {
        if (err && err_cap) lila_mem_safe_copy(err, err_cap, "write_failed");
        return -1;
    }
    if (lila_mem_engine_add(mem, &e) < 0) return -1;
    if (out_id && id_cap > 0) lila_mem_safe_copy(out_id, id_cap, e.id);
    return 0;
}

static int md_update(void *self, const char *id, const char *body, float confidence, int set_confidence,
                     LilaEpistemic epistemic, int set_epistemic, char *err, size_t err_cap) {
    LilaMemoryEngine *mem = (LilaMemoryEngine *)self;
    int idx = lila_mem_engine_find(mem, id);
    if (idx < 0) {
        if (err && err_cap) lila_mem_safe_copy(err, err_cap, "not_found");
        return -1;
    }
    LilaMemEntry e = mem->entries[idx];
    if (body && body[0]) {
        if (strlen(body) >= LILA_MEM_BODY_CAP) {
            if (err && err_cap) lila_mem_safe_copy(err, err_cap, "body_too_long");
            return -1;
        }
        if (lila_mem_has_injection(body)) {
            if (err && err_cap) lila_mem_safe_copy(err, err_cap, "injection_suspected");
            return -1;
        }
        char redacted[LILA_MEM_BODY_CAP];
        lila_mem_redact_secrets(body, redacted, sizeof(redacted));
        lila_mem_safe_copy(e.body, sizeof(e.body), redacted);
    }
    if (set_confidence) {
        if (confidence < 0.0f) confidence = 0.0f;
        if (confidence > 1.0f) confidence = 1.0f;
        e.confidence = confidence;
    }
    if (set_epistemic) e.epistemic = epistemic;
    e.updated_ms = lila_mem_now_ms();
    e.integrity_ok = 1;
    lila_mem_entry_compute_seal(&e);
    if (write_entry_file(mem, &e) != 0) {
        if (err && err_cap) lila_mem_safe_copy(err, err_cap, "write_failed");
        return -1;
    }
    mem->entries[idx] = e;
    return 0;
}

static int md_forget(void *self, const char *id) {
    LilaMemoryEngine *mem = (LilaMemoryEngine *)self;
    int idx = lila_mem_engine_find(mem, id);
    if (idx < 0) return -1;
    char path[LILA_MEM_PATH_CAP];
    lila_mem_safe_copy(path, sizeof(path), mem->entries[idx].path);
    if (path[0]) remove(path);
    lila_mem_engine_remove_at(mem, idx);
    return 0;
}

static const LilaMemEntry *md_get(void *self, const char *id) {
    LilaMemoryEngine *mem = (LilaMemoryEngine *)self;
    int idx = lila_mem_engine_find(mem, id);
    return idx >= 0 ? &mem->entries[idx] : NULL;
}

/* ------------------------------------------------------------------ */
/* recall scoring                                                     */
/* ------------------------------------------------------------------ */

#define TOK_MAX 512
#define TOK_LEN 24

typedef struct {
    char t[TOK_LEN];
} Tok;

static int tokenize(const char *text, Tok *out, int max_out) {
    int n = 0;
    const char *p = text ? text : "";
    while (*p && n < max_out) {
        while (*p && !isalnum((unsigned char)*p)) p++;
        if (!*p) break;
        char buf[TOK_LEN];
        int l = 0;
        while (*p && isalnum((unsigned char)*p)) {
            if (l < TOK_LEN - 1) buf[l++] = (char)tolower((unsigned char)*p);
            p++;
        }
        buf[l] = '\0';
        if (l >= 2) {
            memcpy(out[n].t, buf, (size_t)l + 1);
            n++;
        }
    }
    return n;
}

static int token_eq(const char *a, const char *b) { return strcmp(a, b) == 0; }

static int count_tok(const Tok *toks, int n, const char *term) {
    int c = 0;
    for (int i = 0; i < n; ++i) if (token_eq(toks[i].t, term)) c++;
    return c;
}

typedef struct {
    int   entry_idx;
    double score;
} Cand;

static int cmp_cand(const void *a, const void *b) {
    const Cand *x = (const Cand *)a, *y = (const Cand *)b;
    if (x->score < y->score) return 1;
    if (x->score > y->score) return -1;
    return x->entry_idx - y->entry_idx;
}

static double scope_boost(const char *entry_scope, const char *q_scope) {
    if (!q_scope || !q_scope[0]) return 1.0;
    if (strcmp(entry_scope, q_scope) == 0) return 1.35;
    if (strcmp(entry_scope, "global") == 0) return 1.0;
    /* same prefix family, e.g. project:lila vs project:lila-ui not equal: mild */
    return 0.5;
}

static double epistemic_weight(LilaEpistemic e) {
    switch (e) {
        case LILA_EPI_VERIFIED: return 1.15;
        case LILA_EPI_OBSERVED: return 1.0;
        case LILA_EPI_INFERRED: return 0.6;
        case LILA_EPI_RUMOR: return 0.25;
        case LILA_EPI_CONTRADICTED: return 0.0;
        default: return 1.0;
    }
}

static int md_recall(void *self, const LilaMemoryQuery *q, LilaMemoryHit *out, int max_out) {
    LilaMemoryEngine *mem = (LilaMemoryEngine *)self;
    if (!mem || !q || !q->query || !q->query[0] || !out || max_out <= 0) return -1;

    Tok qterms[32];
    int nq = tokenize(q->query, qterms, 32);
    /* dedupe query terms */
    Tok uniq[32];
    int nu = 0;
    for (int i = 0; i < nq; ++i) {
        int seen = 0;
        for (int j = 0; j < nu; ++j) if (token_eq(uniq[j].t, qterms[i].t)) { seen = 1; break; }
        if (!seen) uniq[nu++] = qterms[i];
    }
    if (nu == 0) return 0;

    uint64_t now = q->now_ms ? q->now_ms : lila_mem_now_ms();
    int limit = q->limit > 0 ? q->limit : 8;
    if (limit > max_out) limit = max_out;
    if (limit > LILA_MEM_MAX_HITS) limit = LILA_MEM_MAX_HITS;
    int max_tokens = q->max_tokens > 0 ? q->max_tokens : LILA_MEM_MAX_TOKENS;

    Cand cands[LILA_MEM_MAX_HITS];
    int ncand = 0;

    double avgdl = 1.0;
    {
        double total = 0; int cnt = 0;
        for (int i = 0; i < mem->count; ++i) {
            const LilaMemEntry *e = &mem->entries[i];
            if (!e->integrity_ok) continue;
            size_t l = strlen(e->body) + strlen(e->tags) + strlen(e->id);
            total += (double)l;
            cnt++;
        }
        if (cnt > 0 && total > 0) avgdl = total / (double)cnt;
    }

    int eligible = 0;
    for (int i = 0; i < mem->count; ++i) {
        const LilaMemEntry *e = &mem->entries[i];
        if (!e->integrity_ok) continue;
        if (q->room && q->room[0] && strcmp(e->room, q->room) != 0) continue;
        if (e->valid_until_ms && now > e->valid_until_ms) continue;
        if (e->valid_from_ms && now < e->valid_from_ms) continue;
        if (e->epistemic == LILA_EPI_CONTRADICTED && !q->include_contradicted) continue;
        if (!q->include_inferred &&
            (e->epistemic == LILA_EPI_INFERRED || e->epistemic == LILA_EPI_RUMOR)) continue;
        eligible++;
    }
    if (eligible == 0) return 0;

    for (int i = 0; i < mem->count; ++i) {
        const LilaMemEntry *e = &mem->entries[i];
        if (!e->integrity_ok) continue;
        if (q->room && q->room[0] && strcmp(e->room, q->room) != 0) continue;
        if (e->valid_until_ms && now > e->valid_until_ms) continue;
        if (e->valid_from_ms && now < e->valid_from_ms) continue;
        if (e->epistemic == LILA_EPI_CONTRADICTED && !q->include_contradicted) continue;
        if (!q->include_inferred &&
            (e->epistemic == LILA_EPI_INFERRED || e->epistemic == LILA_EPI_RUMOR)) continue;

        Tok tags[128], ids[64], body[TOK_MAX];
        int ntags = tokenize(e->tags, tags, 128);
        int nids = tokenize(e->id, ids, 64);
        int nbody = tokenize(e->body, body, TOK_MAX);
        double dl = (double)(ntags + nids + nbody);
        double score = 0.0;
        for (int ti = 0; ti < nu; ++ti) {
            int df = 0;
            for (int j = 0; j < mem->count; ++j) {
                const LilaMemEntry *o = &mem->entries[j];
                if (!o->integrity_ok) continue;
                if (lila_mem_contains_ci(o->body, uniq[ti].t) ||
                    lila_mem_contains_ci(o->tags, uniq[ti].t) ||
                    lila_mem_contains_ci(o->id, uniq[ti].t)) df++;
            }
            double idf = log(1.0 + ((double)eligible - (double)df + 0.5) / ((double)df + 0.5));
            double tf = (double)count_tok(tags, ntags, uniq[ti].t) * 3.0
                      + (double)count_tok(ids, nids, uniq[ti].t) * 2.5
                      + (double)count_tok(body, nbody, uniq[ti].t) * 1.0;
            if (tf <= 0.0) continue;
            double norm = tf * 2.2 / (tf * 2.2 + 1.0 + 0.0001);
            score += idf * norm * (1.0 / (1.0 + 0.02 * (dl / (avgdl > 0 ? avgdl : 1.0))));
        }
        if (score <= 0.0) continue;
        double weight = epistemic_weight(e->epistemic) * (0.5 + (double)e->confidence);
        if (e->epistemic == LILA_EPI_CONTRADICTED && q->include_contradicted) weight = 0.5 * (0.5 + (double)e->confidence);
        weight *= scope_boost(e->scope, q->scope);
        if (e->updated_ms && now > e->updated_ms) {
            double age_days = (double)(now - e->updated_ms) / 86400000.0;
            weight *= 0.85 + 0.15 * exp(-age_days / 30.0);
        }
        score *= weight;
        if (score <= 0.0) continue;

        if (ncand < LILA_MEM_MAX_HITS * 4) {
            cands[ncand].entry_idx = i;
            cands[ncand].score = score;
            ncand++;
        } else {
            /* keep the best MAX*4 by replacing the weakest */
            int worst = 0;
            for (int k = 1; k < ncand; ++k) if (cands[k].score < cands[worst].score) worst = k;
            if (score > cands[worst].score) { cands[worst].entry_idx = i; cands[worst].score = score; }
        }
    }
    if (ncand == 0) return 0;
    qsort(cands, (size_t)ncand, sizeof(Cand), cmp_cand);

    int outn = 0;
    int used_tokens = 0;
    for (int c = 0; c < ncand && outn < limit; ++c) {
        LilaMemEntry *e = &mem->entries[cands[c].entry_idx];
        LilaMemoryHit *h = &out[outn];
        memset(h, 0, sizeof(*h));
        lila_mem_safe_copy(h->id, sizeof(h->id), e->id);
        lila_mem_safe_copy(h->scope, sizeof(h->scope), e->scope);
        lila_mem_safe_copy(h->tags, sizeof(h->tags), e->tags);
        h->type = e->type;
        h->epistemic = e->epistemic;
        h->confidence = e->confidence;
        h->score = (float)cands[c].score;
        /* snippet: first 240 chars, newlines collapsed */
        size_t so = 0;
        for (const char *p = e->body; *p && so + 1 < sizeof(h->snippet) && so < 240; ++p) {
            char ch = (*p == '\n' || *p == '\r' || *p == '\t') ? ' ' : *p;
            if (ch == ' ' && so > 0 && h->snippet[so - 1] == ' ') continue;
            h->snippet[so++] = ch;
        }
        h->snippet[so] = '\0';
        int cost = lila_mem_estimate_tokens(h->snippet) + 12;
        if (outn > 0 && used_tokens + cost > max_tokens) break;
        used_tokens += cost;
        e->access_count++;
        e->last_access_ms = now;
        outn++;
    }
    return outn;
}

/* ------------------------------------------------------------------ */
/* working state                                                      */
/* ------------------------------------------------------------------ */

static void state_path(const LilaMemoryEngine *mem, const char *scope, char *out, size_t cap) {
    char safe[LILA_MEM_SCOPE_CAP];
    if (lila_mem_sanitize_id((scope && scope[0]) ? scope : "default", safe, sizeof(safe)) != 0) {
        lila_mem_safe_copy(safe, sizeof(safe), "default");
    }
    snprintf(out, cap, "%.400s/state/%.60s.md", mem->root, safe);
}

static int md_save_state(void *self, const LilaWorkingState *st) {
    LilaMemoryEngine *mem = (LilaMemoryEngine *)self;
    if (!mem || !st) return -1;
    char path[LILA_MEM_PATH_CAP];
    state_path(mem, st->scope, path, sizeof(path));
    char now_iso[32];
    lila_mem_ms_to_iso(lila_mem_now_ms(), now_iso, sizeof(now_iso));
    char scope[LILA_MEM_SCOPE_CAP];
    lila_mem_safe_copy(scope, sizeof(scope), st->scope[0] ? st->scope : "default");

    char safe[LILA_MEM_SCOPE_CAP];
    if (lila_mem_sanitize_id(scope, safe, sizeof(safe)) != 0) lila_mem_safe_copy(safe, sizeof(safe), "default");

    size_t cap = 16384 + (size_t)LILA_MEM_STATE_STEPS * LILA_MEM_STATE_LINE_CAP;
    char *doc = (char *)malloc(cap);
    if (!doc) return -1;
    size_t o = (size_t)snprintf(doc, cap,
        "---\n"
        "id: state-%s\n"
        "type: working_state\n"
        "scope: %s\n"
        "room: owner\n"
        "updated: %s\n"
        "---\n\n"
        "# Working State: %s\n\n"
        "- OBJECTIVE: %s\n"
        "- MODE: %s\n"
        "- CURRENT_STEP: %d\n",
        safe, scope, now_iso, scope,
        st->objective[0] ? st->objective : "(none)",
        st->mode[0] ? st->mode : "supervised",
        st->current_step);
    for (int i = 0; i < st->step_count && i < LILA_MEM_STATE_STEPS && o + 600 < cap; ++i) {
        o += (size_t)snprintf(doc + o, cap - o, "- STEP: %s\n", st->steps[i]);
    }
    for (int i = 0; i < st->files_count && i < LILA_MEM_STATE_FILES && o + 300 < cap; ++i) {
        o += (size_t)snprintf(doc + o, cap - o, "- FILE: %s\n", st->files_touched[i]);
    }
    for (int i = 0; i < st->checks_count && i < LILA_MEM_STATE_CHECKS && o + 200 < cap; ++i) {
        o += (size_t)snprintf(doc + o, cap - o, "- CHECK: %s\n", st->checks[i]);
    }
    for (int i = 0; i < st->facts_count && i < LILA_MEM_STATE_FACTS && o + 300 < cap; ++i) {
        o += (size_t)snprintf(doc + o, cap - o, "- FACT: %s\n", st->facts[i]);
    }
    for (int i = 0; i < st->questions_count && i < LILA_MEM_STATE_QUESTIONS && o + 300 < cap; ++i) {
        o += (size_t)snprintf(doc + o, cap - o, "- QUESTION: %s\n", st->open_questions[i]);
    }
    int rc = write_file_atomic(path, doc);
    free(doc);
    return rc;
}

static int md_load_state(void *self, const char *scope, LilaWorkingState *out) {
    LilaMemoryEngine *mem = (LilaMemoryEngine *)self;
    if (!mem || !out) return -1;
    char path[LILA_MEM_PATH_CAP];
    state_path(mem, scope, path, sizeof(path));
    char *buf = (char *)malloc(65536);
    if (!buf) return -1;
    int n = read_file_text(path, buf, 65536);
    if (n <= 0) { free(buf); return -1; }
    memset(out, 0, sizeof(*out));
    lila_mem_safe_copy(out->scope, sizeof(out->scope), (scope && scope[0]) ? scope : "default");
    lila_mem_safe_copy(out->mode, sizeof(out->mode), "supervised");

    char *p = buf;
    /* skip front matter if present */
    if (strncmp(p, "---", 3) == 0) {
        char *nl = strchr(p, '\n');
        p = nl ? nl + 1 : p;
        while (*p) {
            char *line = p;
            char *e = strchr(p, '\n');
            if (e) { *e = '\0'; p = e + 1; } else { p += strlen(p); }
            trim_inplace(line);
            if (strcmp(line, "---") == 0) break;
        }
    }
    while (*p) {
        char *line = p;
        char *e = strchr(p, '\n');
        if (e) { *e = '\0'; p = e + 1; } else { p += strlen(p); }
        trim_inplace(line);
        if (strncmp(line, "- ", 2) != 0) continue;
        char *item = line + 2;
        if (strncmp(item, "OBJECTIVE:", 10) == 0) {
            lila_mem_safe_copy(out->objective, sizeof(out->objective), item + 10);
            trim_inplace(out->objective);
        } else if (strncmp(item, "MODE:", 5) == 0) {
            lila_mem_safe_copy(out->mode, sizeof(out->mode), item + 5);
            trim_inplace(out->mode);
        } else if (strncmp(item, "CURRENT_STEP:", 13) == 0) {
            out->current_step = atoi(item + 13);
        } else if (strncmp(item, "STEP:", 5) == 0) {
            if (out->step_count < LILA_MEM_STATE_STEPS) {
                lila_mem_safe_copy(out->steps[out->step_count++], LILA_MEM_STATE_LINE_CAP, item + 5);
                trim_inplace(out->steps[out->step_count - 1]);
            }
        } else if (strncmp(item, "FILE:", 5) == 0) {
            if (out->files_count < LILA_MEM_STATE_FILES) {
                lila_mem_safe_copy(out->files_touched[out->files_count++], 256, item + 5);
                trim_inplace(out->files_touched[out->files_count - 1]);
            }
        } else if (strncmp(item, "CHECK:", 6) == 0) {
            if (out->checks_count < LILA_MEM_STATE_CHECKS) {
                lila_mem_safe_copy(out->checks[out->checks_count++], 160, item + 6);
                trim_inplace(out->checks[out->checks_count - 1]);
            }
        } else if (strncmp(item, "FACT:", 5) == 0) {
            if (out->facts_count < LILA_MEM_STATE_FACTS) {
                lila_mem_safe_copy(out->facts[out->facts_count++], 256, item + 5);
                trim_inplace(out->facts[out->facts_count - 1]);
            }
        } else if (strncmp(item, "QUESTION:", 9) == 0) {
            if (out->questions_count < LILA_MEM_STATE_QUESTIONS) {
                lila_mem_safe_copy(out->open_questions[out->questions_count++], 256, item + 9);
                trim_inplace(out->open_questions[out->questions_count - 1]);
            }
        }
    }
    free(buf);
    return 0;
}

static void md_shutdown(void *self) {
    (void)self; /* entries owned by engine; files stay on disk */
}

const LilaMemoryBackend lila_memory_md_backend_vtable = {
    "markdown",
    md_init,
    md_remember,
    md_update,
    md_forget,
    md_recall,
    md_get,
    md_load_state,
    md_save_state,
    md_shutdown
};
