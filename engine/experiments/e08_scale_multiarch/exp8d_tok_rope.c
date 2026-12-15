#include "e08_common.h"

/*
 * Exp 8D: Pure-C11 Universal Tokenizer (Hash-BPE + SentencePiece Unigram Viterbi)
 *         and Unified RoPE Scaling Frequency Generator (Standard, Linear, NTK, YaRN, Llama-3.1)
 *
 * Features:
 *   - Zero-Python pure-C11 extraction & parsing of ASI_SEC_TOKENIZER JSON directly
 *     from `/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi` (248,320 tokens).
 *   - O(N) Hash-Accelerated Byte-Level BPE (GPT-2 / Qwen / Llama-3) vs legacy O(N*V) greedy.
 *   - SentencePiece Unigram Viterbi DP tokenizer with trie lookup, U+2581 space prefix,
 *     <0xNN> UTF-8 byte fallback, and add_bos support (Llama-2 / Gemma / Mistral).
 *   - Byte-exact round-trip verification (decode(encode(doc)) == doc) on a 10 KB
 *     mixed English / C code / Unicode (CJK, emoji, accented Latin) test document.
 *   - Unified RoPE Scaling Generator (Standard, Linear, NTK-aware, YaRN + mscale, Llama-3.1)
 *     verified against closed-form double formulas + Scalar vs AVX2 rotation kernel parity.
 */

/* ═══════════════════════════ PART 1: HASH-ACCELERATED BPE ═══════════════════════════ */

typedef struct {
    char    *bytes;
    uint32_t len;
} TokBytes;

typedef struct {
    uint64_t hash;
    int32_t  id; /* -1 = empty */
} StrSlot;

typedef struct {
    uint64_t key; /* ((uint64_t)id_a << 32) | (uint32_t)id_b; UINT64_MAX = empty */
    uint32_t rank;
    int32_t  merged_id;
} MergeSlot;

typedef struct {
    uint32_t  vocab_size;
    TokBytes *raw_pieces;     /* raw GPT-2 piece UTF-8 bytes */
    TokBytes *decoded_pieces; /* decoded raw UTF-8 bytes for direct decode & legacy greedy */
    uint8_t  *token_type;

    StrSlot  *str_tab;
    uint32_t  str_mask;

    MergeSlot *merge_tab;
    uint32_t   merge_mask;

    int32_t  byte_tok_id[256]; /* GPT-2 single-byte base token IDs */
    int32_t  eos_id;
    int32_t  im_start_id;
    int32_t  im_end_id;
    int32_t  special_ids[32];
    uint32_t n_specials;

    uint16_t b2u[256];
    int16_t  u2b[512];
} HashBpeTok;

static inline uint64_t fnv1a_bytes(const char *p, uint32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < len; ++i) {
        h ^= (uint8_t)p[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline uint64_t mix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

static void init_gpt2_tables(uint16_t b2u[256], int16_t u2b[512]) {
    for (int i = 0; i < 512; ++i) u2b[i] = -1;
    bool keep[256] = {false};
    for (int b = 33;  b <= 126; ++b) keep[b] = true;
    for (int b = 161; b <= 172; ++b) keep[b] = true;
    for (int b = 174; b <= 255; ++b) keep[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        uint16_t cp = keep[b] ? (uint16_t)b : (uint16_t)(256 + n++);
        b2u[b] = cp;
        if (cp < 512) u2b[cp] = (int16_t)b;
    }
}

static uint32_t encode_gpt2_byte_utf8(const uint16_t b2u[256], uint8_t byte_val, char out[4]) {
    uint16_t cp = b2u[byte_val];
    if (cp < 0x80u) {
        out[0] = (char)cp;
        return 1u;
    }
    out[0] = (char)(0xC0u | (cp >> 6u));
    out[1] = (char)(0x80u | (cp & 0x3Fu));
    return 2u;
}

static uint32_t decode_gpt2_bytes(const int16_t u2b[512], const char *src, uint32_t slen, char *dst, size_t cap) {
    size_t si = 0u, di = 0u;
    while (si < slen && di + 4u < cap) {
        uint8_t b0 = (uint8_t)src[si];
        uint32_t cp = 0xFFFFFFFFu;
        size_t adv = 1u;
        if (b0 < 0x80u) {
            cp = b0;
            adv = 1u;
        } else if ((b0 & 0xE0u) == 0xC0u && si + 1u < slen && ((uint8_t)src[si + 1u] & 0xC0u) == 0x80u) {
            cp = ((uint32_t)(b0 & 0x1Fu) << 6u) | (uint32_t)((uint8_t)src[si + 1u] & 0x3Fu);
            adv = 2u;
        }
        if (cp < 512u && u2b[cp] >= 0) {
            dst[di++] = (char)(uint8_t)u2b[cp];
            si += adv;
            continue;
        }
        dst[di++] = src[si++];
    }
    dst[di] = '\0';
    return (uint32_t)di;
}

static int32_t str_tab_lookup(const HashBpeTok *tok, const char *s, uint32_t len) {
    uint64_t h = fnv1a_bytes(s, len);
    uint32_t slot = (uint32_t)h & tok->str_mask;
    for (;;) {
        int32_t id = tok->str_tab[slot].id;
        if (id < 0) return -1;
        if (tok->str_tab[slot].hash == h &&
            tok->raw_pieces[id].len == len &&
            memcmp(tok->raw_pieces[id].bytes, s, len) == 0) {
            return id;
        }
        slot = (slot + 1u) & tok->str_mask;
    }
}

static void str_tab_insert(HashBpeTok *tok, int32_t id) {
    const char *s = tok->raw_pieces[id].bytes;
    uint32_t len = tok->raw_pieces[id].len;
    uint64_t h = fnv1a_bytes(s, len);
    uint32_t slot = (uint32_t)h & tok->str_mask;
    while (tok->str_tab[slot].id >= 0) {
        if (tok->str_tab[slot].hash == h &&
            tok->raw_pieces[tok->str_tab[slot].id].len == len &&
            memcmp(tok->raw_pieces[tok->str_tab[slot].id].bytes, s, len) == 0) {
            return; /* keep first ID on rare duplicate */
        }
        slot = (slot + 1u) & tok->str_mask;
    }
    tok->str_tab[slot].hash = h;
    tok->str_tab[slot].id = id;
}

static void merge_tab_insert(HashBpeTok *tok, int32_t a, int32_t b, uint32_t rank, int32_t merged) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32u) | (uint64_t)(uint32_t)b;
    uint32_t slot = (uint32_t)mix64(key) & tok->merge_mask;
    while (tok->merge_tab[slot].key != UINT64_MAX) {
        if (tok->merge_tab[slot].key == key) return;
        slot = (slot + 1u) & tok->merge_mask;
    }
    tok->merge_tab[slot].key = key;
    tok->merge_tab[slot].rank = rank;
    tok->merge_tab[slot].merged_id = merged;
}

static inline int merge_tab_lookup(const HashBpeTok *tok, int32_t a, int32_t b, uint32_t *out_rank, int32_t *out_id) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32u) | (uint64_t)(uint32_t)b;
    uint32_t slot = (uint32_t)mix64(key) & tok->merge_mask;
    for (;;) {
        uint64_t k = tok->merge_tab[slot].key;
        if (k == UINT64_MAX) return 0;
        if (k == key) {
            *out_rank = tok->merge_tab[slot].rank;
            *out_id = tok->merge_tab[slot].merged_id;
            return 1;
        }
        slot = (slot + 1u) & tok->merge_mask;
    }
}

static const char *parse_json_string(const char *p, const char *end, char *out, size_t cap, uint32_t *out_len) {
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t bi = 0u;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) {
            p++;
            char esc = *p++;
            if      (esc == 'n') { if (bi + 1u < cap) out[bi++] = '\n'; }
            else if (esc == 'r') { if (bi + 1u < cap) out[bi++] = '\r'; }
            else if (esc == 't') { if (bi + 1u < cap) out[bi++] = '\t'; }
            else if (esc == 'b') { if (bi + 1u < cap) out[bi++] = '\b'; }
            else if (esc == 'f') { if (bi + 1u < cap) out[bi++] = '\f'; }
            else if (esc == '"' || esc == '\\' || esc == '/') { if (bi + 1u < cap) out[bi++] = esc; }
            else if (esc == 'u' && p + 4 <= end) {
                char hex[5] = {p[0], p[1], p[2], p[3], '\0'};
                uint32_t cp = (uint32_t)strtoul(hex, NULL, 16);
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                    char hex2[5] = {p[2], p[3], p[4], p[5], '\0'};
                    uint32_t lo = (uint32_t)strtoul(hex2, NULL, 16);
                    if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
                        p += 6;
                    }
                }
                if (cp < 0x80u) {
                    if (bi + 1u < cap) out[bi++] = (char)cp;
                } else if (cp < 0x800u) {
                    if (bi + 2u < cap) {
                        out[bi++] = (char)(0xC0u | (cp >> 6u));
                        out[bi++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                } else if (cp < 0x10000u) {
                    if (bi + 3u < cap) {
                        out[bi++] = (char)(0xE0u | (cp >> 12u));
                        out[bi++] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
                        out[bi++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                } else {
                    if (bi + 4u < cap) {
                        out[bi++] = (char)(0xF0u | (cp >> 18u));
                        out[bi++] = (char)(0x80u | ((cp >> 12u) & 0x3Fu));
                        out[bi++] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
                        out[bi++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                }
            }
        } else {
            if (bi + 1u < cap) out[bi++] = *p;
            p++;
        }
    }
    if (p < end && *p == '"') p++;
    out[bi] = '\0';
    *out_len = (uint32_t)bi;
    return p;
}

typedef struct { uint32_t magic, version, arch_id, flags, n_sections, reserved; uint64_t total_size, section_table_offset; uint8_t id[24]; } AsiHdrD;
typedef struct { uint32_t type, flags; uint64_t offset, size, checksum; } AsiSecD;

static int hash_bpe_load_asi(HashBpeTok *tok, const char *asi_path, double *out_load_ms) {
    double t0 = e08_now_ms();
    memset(tok, 0, sizeof(*tok));
    init_gpt2_tables(tok->b2u, tok->u2b);
    for (int i = 0; i < 256; ++i) tok->byte_tok_id[i] = -1;

    int fd = open(asi_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    const uint8_t *base = (const uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return -1;

    const AsiHdrD *hdr = (const AsiHdrD *)base;
    const AsiSecD *secs = (const AsiSecD *)(base + hdr->section_table_offset);
    const char *json = NULL;
    size_t json_sz = 0u;
    for (uint32_t i = 0u; i < hdr->n_sections; ++i) {
        if (secs[i].type == 0x04u) {
            json = (const char *)(base + secs[i].offset);
            json_sz = (size_t)secs[i].size;
            break;
        }
    }
    if (!json) { munmap((void *)(uintptr_t)base, (size_t)st.st_size); return -1; }

    /* Count / allocate */
    const char *end = json + json_sz;
    const char *tok_key = (const char *)memmem(json, json_sz, "\"tokens\":[", 10u);
    const char *tt_key  = (const char *)memmem(json, json_sz, "\"token_type\":[", 14u);
    const char *mg_key  = (const char *)memmem(json, json_sz, "\"merges\":[", 10u);
    if (!tok_key || !mg_key) { munmap((void *)(uintptr_t)base, (size_t)st.st_size); return -1; }

    /* Max vocab cap 300k for Qwen3.5 (exact 248320) */
    uint32_t cap_v = 262144u;
    tok->raw_pieces = (TokBytes *)calloc(cap_v, sizeof(TokBytes));
    tok->decoded_pieces = (TokBytes *)calloc(cap_v, sizeof(TokBytes));
    tok->token_type = (uint8_t *)calloc(cap_v, 1u);
    uint32_t str_cap = 524288u;
    tok->str_mask = str_cap - 1u;
    tok->str_tab = (StrSlot *)malloc((size_t)str_cap * sizeof(StrSlot));
    for (uint32_t i = 0u; i < str_cap; ++i) tok->str_tab[i].id = -1;

    uint32_t mg_cap = 524288u;
    tok->merge_mask = mg_cap - 1u;
    tok->merge_tab = (MergeSlot *)malloc((size_t)mg_cap * sizeof(MergeSlot));
    for (uint32_t i = 0u; i < mg_cap; ++i) tok->merge_tab[i].key = UINT64_MAX;

    char buf[2048], dec[2048];
    const char *p = tok_key + 10u;
    uint32_t idx = 0u;
    while (p < end && idx < cap_v) {
        while (p < end && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
        if (p >= end || *p == ']') break;
        if (*p != '"') { p++; continue; }
        uint32_t len = 0u;
        p = parse_json_string(p, end, buf, sizeof(buf), &len);
        if (!p) break;

        tok->raw_pieces[idx].bytes = (char *)malloc(len + 1u);
        memcpy(tok->raw_pieces[idx].bytes, buf, len + 1u);
        tok->raw_pieces[idx].len = len;

        uint32_t dlen = decode_gpt2_bytes(tok->u2b, buf, len, dec, sizeof(dec));
        tok->decoded_pieces[idx].bytes = (char *)malloc(dlen + 1u);
        memcpy(tok->decoded_pieces[idx].bytes, dec, dlen + 1u);
        tok->decoded_pieces[idx].len = dlen;

        str_tab_insert(tok, (int32_t)idx);
        if (strcmp(buf, "<|endoftext|>") == 0) tok->eos_id = (int32_t)idx;
        else if (strcmp(buf, "<|im_start|>") == 0) tok->im_start_id = (int32_t)idx;
        else if (strcmp(buf, "<|im_end|>") == 0) tok->im_end_id = (int32_t)idx;
        idx++;
    }
    tok->vocab_size = idx;

    if (tt_key) {
        const char *tp = tt_key + 14u;
        uint32_t ti = 0u;
        while (tp < end && ti < tok->vocab_size) {
            while (tp < end && (*tp == ' ' || *tp == ',' || *tp == '\n' || *tp == '\r' || *tp == '\t')) tp++;
            if (tp >= end || *tp == ']') break;
            int v = atoi(tp);
            tok->token_type[ti] = (uint8_t)v;
            if (v == 3 && tok->n_specials < 32u) {
                tok->special_ids[tok->n_specials++] = (int32_t)ti;
            }
            while (tp < end && (*tp >= '0' && *tp <= '9')) tp++;
            ti++;
        }
    }

    for (int b = 0; b < 256; ++b) {
        char utf8[4];
        uint32_t ulen = encode_gpt2_byte_utf8(tok->b2u, (uint8_t)b, utf8);
        tok->byte_tok_id[b] = str_tab_lookup(tok, utf8, ulen);
    }

    /* Parse merges */
    const char *mp = mg_key + 10u;
    uint32_t rank = 0u;
    while (mp < end) {
        while (mp < end && (*mp == ' ' || *mp == ',' || *mp == '\n' || *mp == '\r' || *mp == '\t')) mp++;
        if (mp >= end || *mp == ']') break;
        if (*mp != '"') { mp++; continue; }
        uint32_t mlen = 0u;
        mp = parse_json_string(mp, end, buf, sizeof(buf), &mlen);
        if (!mp) break;
        char *sp = (char *)memchr(buf, ' ', mlen);
        if (sp) {
            uint32_t l1 = (uint32_t)(sp - buf);
            uint32_t l2 = mlen - l1 - 1u;
            int32_t id1 = str_tab_lookup(tok, buf, l1);
            int32_t id2 = str_tab_lookup(tok, sp + 1, l2);
            if (id1 >= 0 && id2 >= 0) {
                char joined[2048];
                if (l1 + l2 < sizeof(joined)) {
                    memcpy(joined, buf, l1);
                    memcpy(joined + l1, sp + 1, l2);
                    int32_t idm = str_tab_lookup(tok, joined, l1 + l2);
                    if (idm >= 0) merge_tab_insert(tok, id1, id2, rank, idm);
                }
            }
        }
        rank++;
    }

    munmap((void *)(uintptr_t)base, (size_t)st.st_size);
    if (out_load_ms) *out_load_ms = e08_now_ms() - t0;
    return 0;
}

static void hash_bpe_free(HashBpeTok *tok) {
    if (!tok) return;
    for (uint32_t i = 0u; i < tok->vocab_size; ++i) {
        free(tok->raw_pieces[i].bytes);
        free(tok->decoded_pieces[i].bytes);
    }
    free(tok->raw_pieces);
    free(tok->decoded_pieces);
    free(tok->token_type);
    free(tok->str_tab);
    free(tok->merge_tab);
}

static inline int is_ascii_alpha(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
static inline int is_ascii_digit(uint8_t c) {
    return (c >= '0' && c <= '9');
}
static inline int is_ascii_space(uint8_t c) {
    return (c == ' ' || c == '\t' || c == '\n' || c == '\r');
}

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
} BpeNode;

static uint32_t bpe_encode_chunk(const HashBpeTok *tok,
                                 const uint8_t *chunk,
                                 uint32_t len,
                                 int32_t *out_ids,
                                 uint32_t max_out) {
    if (len == 0u) return 0u;
    BpeNode stack_nodes[512];
    BpeNode *nodes = (len <= 512u) ? stack_nodes : (BpeNode *)malloc((size_t)len * sizeof(BpeNode));
    for (uint32_t i = 0u; i < len; ++i) {
        nodes[i].id = tok->byte_tok_id[chunk[i]];
        nodes[i].prev = (i > 0u) ? (int32_t)(i - 1u) : -1;
        nodes[i].next = (i + 1u < len) ? (int32_t)(i + 1u) : -1;
    }

    for (;;) {
        uint32_t best_rank = UINT32_MAX;
        int32_t best_pos = -1;
        int32_t best_merged = -1;

        for (int32_t i = 0; i >= 0; i = nodes[i].next) {
            int32_t nx = nodes[i].next;
            if (nx < 0) break;
            uint32_t rk = 0u;
            int32_t mid = -1;
            if (merge_tab_lookup(tok, nodes[i].id, nodes[nx].id, &rk, &mid)) {
                if (rk < best_rank) {
                    best_rank = rk;
                    best_pos = i;
                    best_merged = mid;
                }
            }
        }
        if (best_pos < 0) break;

        int32_t nx = nodes[best_pos].next;
        int32_t nx2 = nodes[nx].next;
        nodes[best_pos].id = best_merged;
        nodes[best_pos].next = nx2;
        if (nx2 >= 0) nodes[nx2].prev = best_pos;
    }

    uint32_t cnt = 0u;
    for (int32_t i = 0; i >= 0 && cnt < max_out; i = nodes[i].next) {
        out_ids[cnt++] = nodes[i].id;
    }
    if (nodes != stack_nodes) free(nodes);
    return cnt;
}

static uint32_t hash_bpe_encode(const HashBpeTok *tok,
                                const char *text,
                                size_t len,
                                int32_t *out_ids,
                                uint32_t max_ids) {
    size_t pos = 0u;
    uint32_t count = 0u;
    while (pos < len && count < max_ids) {
        /* 1. Special token prefix check */
        int matched_spec = 0;
        for (uint32_t s = 0u; s < tok->n_specials; ++s) {
            int32_t sid = tok->special_ids[s];
            uint32_t sl = tok->raw_pieces[sid].len;
            if (sl > 0u && pos + sl <= len && memcmp(text + pos, tok->raw_pieces[sid].bytes, sl) == 0) {
                out_ids[count++] = sid;
                pos += sl;
                matched_spec = 1;
                break;
            }
        }
        if (matched_spec) continue;

        /* 2. GPT-2 / Qwen pre-tokenizer chunking */
        size_t chunk_end = pos + 1u;
        uint8_t c0 = (uint8_t)text[pos];
        if (c0 == '\r' || c0 == '\n') {
            chunk_end = pos + 1u;
            if (c0 == '\r' && pos + 1u < len && text[pos + 1u] == '\n') chunk_end = pos + 2u;
        } else if (c0 == ' ' && pos + 1u < len && text[pos + 1u] == ' ') {
            size_t p = pos;
            while (p < len && text[p] == ' ' && (p + 1u >= len || text[p + 1u] == ' ')) p++;
            if (p == pos) p = pos + 1u;
            chunk_end = p;
        } else {
            size_t p = pos;
            if (text[p] == ' ' && p + 1u < len && !is_ascii_space((uint8_t)text[p + 1u])) p++;
            if (p < len && (is_ascii_alpha((uint8_t)text[p]) || ((uint8_t)text[p] >= 0x80u))) {
                while (p < len && (is_ascii_alpha((uint8_t)text[p]) || ((uint8_t)text[p] >= 0x80u))) p++;
                chunk_end = p;
            } else if (p < len && is_ascii_digit((uint8_t)text[p])) {
                /* Qwen/Llama-3 splits digits up to 3 at a time */
                size_t dcnt = 0u;
                while (p < len && is_ascii_digit((uint8_t)text[p]) && dcnt < 3u) { p++; dcnt++; }
                chunk_end = p;
            } else if (p < len && !is_ascii_space((uint8_t)text[p])) {
                while (p < len && !is_ascii_space((uint8_t)text[p]) &&
                       !is_ascii_alpha((uint8_t)text[p]) && !is_ascii_digit((uint8_t)text[p]) &&
                       (uint8_t)text[p] < 0x80u) {
                    p++;
                }
                chunk_end = p;
            } else {
                chunk_end = pos + 1u;
            }
        }
        if (chunk_end <= pos) chunk_end = pos + 1u;
        count += bpe_encode_chunk(tok, (const uint8_t *)(text + pos), (uint32_t)(chunk_end - pos),
                                  out_ids + count, max_ids - count);
        pos = chunk_end;
    }
    return count;
}

static size_t hash_bpe_decode(const HashBpeTok *tok,
                              const int32_t *ids,
                              uint32_t n_ids,
                              char *out_buf,
                              size_t cap) {
    size_t off = 0u;
    for (uint32_t i = 0u; i < n_ids; ++i) {
        int32_t id = ids[i];
        if (id < 0 || (uint32_t)id >= tok->vocab_size) continue;
        const TokBytes *tb = &tok->decoded_pieces[id];
        if (off + tb->len < cap) {
            memcpy(out_buf + off, tb->bytes, tb->len);
            off += tb->len;
        }
    }
    out_buf[off] = '\0';
    return off;
}

/* Legacy O(N*V) greedy matching from asi_v2_cli.c for exact comparison */
static uint32_t legacy_greedy_encode(const HashBpeTok *tok,
                                     const char *text,
                                     size_t len,
                                     int32_t *out_ids,
                                     uint32_t max_ids) {
    size_t pos = 0u;
    uint32_t count = 0u;
    while (pos < len && count < max_ids) {
        size_t chunk_end = pos + 1u;
        size_t p = pos;
        if (text[p] == ' ' && p + 1u < len && text[p + 1u] != ' ' && text[p + 1u] != '\n') p++;
        if (p < len && is_ascii_alpha((uint8_t)text[p])) {
            while (p < len && is_ascii_alpha((uint8_t)text[p])) p++;
            chunk_end = p;
        } else if (p < len && is_ascii_digit((uint8_t)text[p])) {
            while (p < len && is_ascii_digit((uint8_t)text[p])) p++;
            chunk_end = p;
        } else if (p < len && !is_ascii_space((uint8_t)text[p])) {
            while (p < len && !is_ascii_space((uint8_t)text[p]) &&
                   !is_ascii_alpha((uint8_t)text[p]) && !is_ascii_digit((uint8_t)text[p])) p++;
            chunk_end = p;
        }
        while (pos < chunk_end && count < max_ids) {
            size_t rem = chunk_end - pos;
            size_t best_len = 0u;
            int32_t best_id = -1;
            for (uint32_t i = 0u; i < tok->vocab_size; ++i) {
                if (tok->token_type[i] == 3u) continue;
                uint32_t plen = tok->decoded_pieces[i].len;
                if (plen > best_len && plen <= rem && memcmp(text + pos, tok->decoded_pieces[i].bytes, plen) == 0) {
                    best_len = plen;
                    best_id = (int32_t)i;
                }
            }
            if (best_id >= 0 && best_len > 0u) {
                out_ids[count++] = best_id;
                pos += best_len;
            } else {
                pos++;
            }
        }
    }
    return count;
}

/* ═══════════════════════════ PART 2: SENTENCEPIECE UNIGRAM VITERBI ═══════════════════════════ */

#define SP_UTF8_SPACE "\xE2\x96\x81" /* U+2581 '▁' */

typedef struct SpTrieNode {
    int32_t token_id;
    float   score;
    uint16_t n_edges;
    uint16_t cap_edges;
    uint8_t *edge_ch;
    uint32_t *edge_dst;
} SpTrieNode;

typedef struct {
    uint32_t vocab_size;
    char   **pieces;
    uint8_t *piece_lens;
    float   *scores;
    int32_t  unk_id;
    int32_t  bos_id;
    int32_t  eos_id;
    int32_t  byte_ids[256];

    SpTrieNode *nodes;
    uint32_t n_nodes;
    uint32_t cap_nodes;
} SpUnigramTok;

static void sp_trie_add(SpUnigramTok *sp, const char *s, uint32_t len, int32_t tid, float score) {
    uint32_t cur = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        uint8_t ch = (uint8_t)s[i];
        int found = -1;
        for (uint16_t e = 0u; e < sp->nodes[cur].n_edges; ++e) {
            if (sp->nodes[cur].edge_ch[e] == ch) { found = (int)e; break; }
        }
        if (found >= 0) {
            cur = sp->nodes[cur].edge_dst[found];
        } else {
            if (sp->n_nodes == sp->cap_nodes) {
                sp->cap_nodes *= 2u;
                sp->nodes = (SpTrieNode *)realloc(sp->nodes, (size_t)sp->cap_nodes * sizeof(SpTrieNode));
            }
            uint32_t nxt = sp->n_nodes++;
            memset(&sp->nodes[nxt], 0, sizeof(SpTrieNode));
            sp->nodes[nxt].token_id = -1;

            SpTrieNode *cn = &sp->nodes[cur];
            if (cn->n_edges == cn->cap_edges) {
                cn->cap_edges = (cn->cap_edges == 0u) ? 4u : (uint16_t)(cn->cap_edges * 2u);
                cn->edge_ch = (uint8_t *)realloc(cn->edge_ch, cn->cap_edges);
                cn->edge_dst = (uint32_t *)realloc(cn->edge_dst, (size_t)cn->cap_edges * sizeof(uint32_t));
            }
            cn->edge_ch[cn->n_edges] = ch;
            cn->edge_dst[cn->n_edges] = nxt;
            cn->n_edges++;
            cur = nxt;
        }
    }
    sp->nodes[cur].token_id = tid;
    sp->nodes[cur].score = score;
}

static void sp_add_piece(SpUnigramTok *sp, const char *s, float score, int add_to_trie) {
    uint32_t id = sp->vocab_size++;
    size_t len = strlen(s);
    sp->pieces[id] = (char *)malloc(len + 1u);
    memcpy(sp->pieces[id], s, len + 1u);
    sp->piece_lens[id] = (uint8_t)len;
    sp->scores[id] = score;
    if (add_to_trie && len > 0u) sp_trie_add(sp, s, (uint32_t)len, (int32_t)id, score);
}

static SpUnigramTok *sp_build_synthetic_vocab(uint32_t target_vocab) {
    SpUnigramTok *sp = (SpUnigramTok *)calloc(1, sizeof(SpUnigramTok));
    sp->pieces = (char **)calloc(target_vocab, sizeof(char *));
    sp->piece_lens = (uint8_t *)calloc(target_vocab, 1u);
    sp->scores = (float *)calloc(target_vocab, sizeof(float));
    sp->cap_nodes = 131072u;
    sp->nodes = (SpTrieNode *)calloc(sp->cap_nodes, sizeof(SpTrieNode));
    sp->nodes[0].token_id = -1;
    sp->n_nodes = 1u;

    sp->unk_id = 0; sp_add_piece(sp, "<unk>", -100.0f, 0);
    sp->bos_id = 1; sp_add_piece(sp, "<s>",   -100.0f, 0);
    sp->eos_id = 2; sp_add_piece(sp, "</s>",  -100.0f, 0);

    for (int b = 0; b < 256; ++b) {
        char tag[8];
        snprintf(tag, sizeof(tag), "<0x%02X>", b);
        sp->byte_ids[b] = (int32_t)sp->vocab_size;
        sp_add_piece(sp, tag, -18.0f, 0);
    }

    /* Common SentencePiece subwords, punctuation, code tokens, and single printable ASCII */
    static const char *common[] = {
        SP_UTF8_SPACE, "\n", "\t", "  ", "    ", "==", "!=", "<=", ">=", "->", "=>", "::",
        "//", "/*", "*/", "#include", "static", "inline", "uint32_t", "uint64_t", "float",
        "return", "const", "struct", "for", "while", "if", "else", "sizeof", "printf",
        SP_UTF8_SPACE "the", SP_UTF8_SPACE "and", SP_UTF8_SPACE "of", SP_UTF8_SPACE "to",
        SP_UTF8_SPACE "in", SP_UTF8_SPACE "is", SP_UTF8_SPACE "that", SP_UTF8_SPACE "for",
        SP_UTF8_SPACE "with", SP_UTF8_SPACE "on", SP_UTF8_SPACE "as", SP_UTF8_SPACE "from",
        SP_UTF8_SPACE "are", SP_UTF8_SPACE "by", SP_UTF8_SPACE "this", SP_UTF8_SPACE "an",
        SP_UTF8_SPACE "token", SP_UTF8_SPACE "model", SP_UTF8_SPACE "memory", SP_UTF8_SPACE "cache",
        SP_UTF8_SPACE "scale", SP_UTF8_SPACE "layer", SP_UTF8_SPACE "speed", SP_UTF8_SPACE "bandwidth",
        SP_UTF8_SPACE "RoPE", SP_UTF8_SPACE "Llama", SP_UTF8_SPACE "Gemma", SP_UTF8_SPACE "Mistral",
        "ing", "tion", "ed", "er", "ly", "es", "en", "al", "re", "un", "pre", "sub", "able",
        "ment", "ness", "ized", "00", "01", "10", "16", "32", "64", "128", "256", "1024", "4096"
    };
    for (size_t i = 0; i < sizeof(common) / sizeof(common[0]); ++i) {
        sp_add_piece(sp, common[i], -2.0f - 0.04f * (float)i, 1);
    }
    for (int c = 33; c <= 126; ++c) {
        char s[2] = {(char)c, '\0'};
        sp_add_piece(sp, s, -7.5f, 1);
    }

    /* Fill remaining slots up to target_vocab with deterministic realistic subwords */
    uint64_t rng = 0x53505F564F434142ULL;
    static const char *sylls[] = {"ba","ce","di","fo","gu","ha","ji","ko","la","me","no","pi","qu","ra","su","ta","ve","wo","xi","za","st","pr","tr","ch","sh","th"};
    uint32_t ns = (uint32_t)(sizeof(sylls) / sizeof(sylls[0]));
    while (sp->vocab_size < target_vocab) {
        char w[32];
        uint32_t p = 0u;
        if ((e08_splitmix64(&rng) & 1u) == 0u) {
            memcpy(w, SP_UTF8_SPACE, 3u);
            p = 3u;
        }
        uint32_t n_syl = 1u + (uint32_t)(e08_splitmix64(&rng) % 3u);
        for (uint32_t k = 0u; k < n_syl && p + 3u < sizeof(w); ++k) {
            const char *sy = sylls[e08_splitmix64(&rng) % ns];
            w[p++] = sy[0]; w[p++] = sy[1];
        }
        w[p] = '\0';
        float sc = -4.0f - 5.5f * e08_rand_u01(&rng);
        sp_add_piece(sp, w, sc, 1);
    }
    return sp;
}

static void sp_free(SpUnigramTok *sp) {
    if (!sp) return;
    for (uint32_t i = 0u; i < sp->vocab_size; ++i) free(sp->pieces[i]);
    free(sp->pieces);
    free(sp->piece_lens);
    free(sp->scores);
    for (uint32_t i = 0u; i < sp->n_nodes; ++i) {
        free(sp->nodes[i].edge_ch);
        free(sp->nodes[i].edge_dst);
    }
    free(sp->nodes);
    free(sp);
}

static uint32_t sp_viterbi_encode(const SpUnigramTok *sp,
                                  const char *text,
                                  size_t len,
                                  int add_bos,
                                  int add_dummy_prefix,
                                  int32_t *out_ids,
                                  uint32_t max_ids) {
    /* Normalize: optional leading ▁ + replace ASCII ' ' -> ▁ */
    size_t norm_cap = len * 3u + 8u;
    char *norm = (char *)malloc(norm_cap);
    size_t nlen = 0u;
    if (add_dummy_prefix && len > 0u) {
        memcpy(norm + nlen, SP_UTF8_SPACE, 3u);
        nlen += 3u;
    }
    for (size_t i = 0u; i < len; ++i) {
        if (text[i] == ' ') {
            memcpy(norm + nlen, SP_UTF8_SPACE, 3u);
            nlen += 3u;
        } else {
            norm[nlen++] = text[i];
        }
    }

    float *dp = (float *)malloc((nlen + 1u) * sizeof(float));
    int32_t *bp_id = (int32_t *)malloc((nlen + 1u) * sizeof(int32_t));
    uint16_t *bp_len = (uint16_t *)malloc((nlen + 1u) * sizeof(uint16_t));
    for (size_t i = 0u; i <= nlen; ++i) {
        dp[i] = -1e30f;
        bp_id[i] = -1;
        bp_len[i] = 0u;
    }
    dp[0] = 0.0f;

    for (size_t i = 0u; i < nlen; ++i) {
        if (dp[i] <= -1e29f) continue;

        /* Walk prefix trie from norm[i..] */
        uint32_t cur = 0u;
        for (size_t j = i; j < nlen; ++j) {
            uint8_t ch = (uint8_t)norm[j];
            int found = -1;
            const SpTrieNode *cn = &sp->nodes[cur];
            for (uint16_t e = 0u; e < cn->n_edges; ++e) {
                if (cn->edge_ch[e] == ch) { found = (int)e; break; }
            }
            if (found < 0) break;
            cur = cn->edge_dst[found];
            if (sp->nodes[cur].token_id >= 0) {
                size_t nxt = j + 1u;
                float cand = dp[i] + sp->nodes[cur].score;
                if (cand > dp[nxt]) {
                    dp[nxt] = cand;
                    bp_id[nxt] = sp->nodes[cur].token_id;
                    bp_len[nxt] = (uint16_t)(nxt - i);
                }
            }
        }

        /* Always allow <0xNN> byte fallback so Unicode / emojis never fail */
        float fb = dp[i] - 18.0f;
        if (fb > dp[i + 1u]) {
            dp[i + 1u] = fb;
            bp_id[i + 1u] = sp->byte_ids[(uint8_t)norm[i]];
            bp_len[i + 1u] = 1u;
        }
    }

    /* Backtrack */
    int32_t *rev = (int32_t *)malloc((nlen + 2u) * sizeof(int32_t));
    uint32_t rcnt = 0u;
    size_t pos = nlen;
    while (pos > 0u) {
        rev[rcnt++] = bp_id[pos];
        pos -= bp_len[pos];
    }

    uint32_t out_n = 0u;
    if (add_bos && out_n < max_ids) out_ids[out_n++] = sp->bos_id;
    for (uint32_t i = 0u; i < rcnt && out_n < max_ids; ++i) {
        out_ids[out_n++] = rev[rcnt - 1u - i];
    }

    free(rev); free(dp); free(bp_id); free(bp_len); free(norm);
    return out_n;
}

static size_t sp_decode(const SpUnigramTok *sp,
                        const int32_t *ids,
                        uint32_t n_ids,
                        int skip_dummy_prefix,
                        char *out_buf,
                        size_t cap) {
    size_t di = 0u;
    int first_piece = 1;
    for (uint32_t i = 0u; i < n_ids; ++i) {
        int32_t id = ids[i];
        if (id < 0 || (uint32_t)id >= sp->vocab_size) continue;
        if (id == sp->bos_id || id == sp->eos_id || id == sp->unk_id) continue;

        const char *p = sp->pieces[id];
        uint8_t plen = sp->piece_lens[id];
        if (plen == 6u && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
            unsigned v = 0u;
            if (sscanf(p + 3, "%2x", &v) == 1 && di + 1u < cap) {
                out_buf[di++] = (char)(uint8_t)v;
            }
            first_piece = 0;
            continue;
        }
        size_t j = 0u;
        while (j < plen && di + 4u < cap) {
            if (j + 3u <= plen && memcmp(p + j, SP_UTF8_SPACE, 3u) == 0) {
                if (!(first_piece && skip_dummy_prefix && j == 0u)) {
                    out_buf[di++] = ' ';
                }
                j += 3u;
            } else {
                out_buf[di++] = p[j++];
            }
        }
        first_piece = 0;
    }
    out_buf[di] = '\0';
    return di;
}

/* ═══════════════════════════ PART 3: UNIFIED RoPE SCALING & ROTATION ═══════════════════════════ */

typedef enum {
    ROPE_STANDARD = 0,
    ROPE_LINEAR   = 1,
    ROPE_NTK      = 2,
    ROPE_YARN     = 3,
    ROPE_LLAMA31  = 4,
} RopeScaleType;

typedef struct {
    RopeScaleType type;
    uint32_t rope_dim;
    float    theta;
    float    factor;
    uint32_t orig_max_ctx;
    float    beta_fast;
    float    beta_slow;
    float    mscale_all_dim;
    float    low_freq_factor;
    float    high_freq_factor;
} RopeConfig;

static float rope_yarn_mscale(float factor, float mscale_all_dim) {
    if (factor <= 1.0f) return 1.0f;
    return 0.1f * mscale_all_dim * logf(factor) + 1.0f;
}

static void rope_compute_inv_freq(const RopeConfig *cfg, float *out_inv_freq, float *out_mscale) {
    uint32_t half = cfg->rope_dim / 2u;
    double d_rope = (double)cfg->rope_dim;
    double theta = (double)cfg->theta;
    double factor = (double)cfg->factor;
    *out_mscale = 1.0f;

    for (uint32_t i = 0u; i < half; ++i) {
        double exp_arg = (2.0 * (double)i) / d_rope;
        double base_inv = 1.0 / pow(theta, exp_arg);
        double scaled_inv = base_inv;

        if (cfg->type == ROPE_LINEAR) {
            scaled_inv = base_inv / factor;
        } else if (cfg->type == ROPE_NTK) {
            double adj_theta = theta * pow(factor, d_rope / (d_rope - 2.0));
            scaled_inv = 1.0 / pow(adj_theta, exp_arg);
        } else if (cfg->type == ROPE_YARN) {
            double pi = 3.14159265358979323846;
            double wavelen = (2.0 * pi) / base_inv;
            double ratio = (double)cfg->orig_max_ctx / wavelen;
            double gamma = (ratio - (double)cfg->beta_slow) / ((double)cfg->beta_fast - (double)cfg->beta_slow);
            if (gamma < 0.0) gamma = 0.0;
            if (gamma > 1.0) gamma = 1.0;
            scaled_inv = (1.0 - gamma) * (base_inv / factor) + gamma * base_inv;
            *out_mscale = rope_yarn_mscale(cfg->factor, cfg->mscale_all_dim);
        } else if (cfg->type == ROPE_LLAMA31) {
            double pi = 3.14159265358979323846;
            double wavelen = (2.0 * pi) / base_inv;
            double lo_wl = (double)cfg->orig_max_ctx / (double)cfg->low_freq_factor;
            double hi_wl = (double)cfg->orig_max_ctx / (double)cfg->high_freq_factor;
            if (wavelen < hi_wl) {
                scaled_inv = base_inv;
            } else if (wavelen > lo_wl) {
                scaled_inv = base_inv / factor;
            } else {
                double smooth = ((double)cfg->orig_max_ctx / wavelen - (double)cfg->low_freq_factor) /
                                ((double)cfg->high_freq_factor - (double)cfg->low_freq_factor);
                scaled_inv = (1.0 - smooth) * (base_inv / factor) + smooth * base_inv;
            }
        }
        out_inv_freq[i] = (float)scaled_inv;
    }
}

/* NeoX half-split RoPE rotation: (x[i], x[i + half]) */
static void rope_apply_neox_scalar(float *vec, const float *cos_t, const float *sin_t, uint32_t rope_dim) {
    uint32_t half = rope_dim / 2u;
    for (uint32_t i = 0u; i < half; ++i) {
        float x0 = vec[i];
        float x1 = vec[i + half];
        float c = cos_t[i], s = sin_t[i];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

#if E08_HAS_AVX2
static void rope_apply_neox_avx2(float *vec, const float *cos_t, const float *sin_t, uint32_t rope_dim) {
    uint32_t half = rope_dim / 2u;
    uint32_t i = 0u;
    for (; i + 7u < half; i += 8u) {
        __m256 x0 = _mm256_loadu_ps(vec + i);
        __m256 x1 = _mm256_loadu_ps(vec + i + half);
        __m256 c  = _mm256_loadu_ps(cos_t + i);
        __m256 s  = _mm256_loadu_ps(sin_t + i);
        __m256 r0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
        __m256 r1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
        _mm256_storeu_ps(vec + i, r0);
        _mm256_storeu_ps(vec + i + half, r1);
    }
    for (; i < half; ++i) {
        float x0 = vec[i], x1 = vec[i + half], c = cos_t[i], s = sin_t[i];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}
#endif

/* Build deterministic 10 KB mixed English / C code / Unicode document */
static size_t build_10kb_test_doc(char *buf, size_t cap) {
    static const char *blocks[] = {
        "Lila ASI v2.7 scales to Llama-3-8B, Gemma-2-2B, Mistral-7B, and sparse MoE models on 5.7 GiB DDR3 laptops.\n",
        "static inline float dot_q8_0(const int8_t *q, const int8_t *k, float d) { int32_t s = 0; for (int i = 0; i < 32; ++i) s += q[i] * k[i]; return (float)s * d; }\n",
        "Unicode test: Café résumé naïve — 日本語テキスト、中文分词测试、한국어 지원, and emojis 🚀🔥🧠⚡!\n",
        "JSON metadata: {\"arch\": \"llama3\", \"ctx\": 16384, \"rope_scaling\": {\"type\": \"yarn\", \"factor\": 4.0}, \"kv_quant\": \"Q8_0\"}\n",
        "Numbers & symbols: 3.1415926535, 0xDEADBEEF, 1024->2048->4096, $19.99 (100% pure C11, zero Python runtime!).\n",
    };
    size_t len = 0u;
    size_t nb = sizeof(blocks) / sizeof(blocks[0]);
    for (size_t idx = 0u; len + 160u < cap; ++idx) {
        const char *b = blocks[idx % nb];
        size_t bl = strlen(b);
        if (len + bl >= cap) break;
        memcpy(buf + len, b, bl);
        len += bl;
    }
    buf[len] = '\0';
    return len;
}

int main(void) {
    printf("=== Exp 8D: Pure-C11 Universal Tokenizer (BPE + SentencePiece Viterbi) & RoPE Scaling ===\n");
    printf("Build ISA: %s | Host AVX2+FMA+F16C: %s\n\n",
           e08_build_isa_name(), e08_host_has_avx2_fma_f16c() ? "yes" : "no");

    char *doc10k = (char *)malloc(16384u);
    size_t doc_len = build_10kb_test_doc(doc10k, 10240u);
    printf("Test Document Size: %zu bytes (%.2f KiB, mixed English + C11 + JSON + CJK + Emoji)\n\n",
           doc_len, (double)doc_len / 1024.0);

    /* 1. Real SEC_TOKENIZER BPE Benchmark & Round-Trip */
    const char *asi_path = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    HashBpeTok bpe;
    double load_ms = 0.0;
    if (hash_bpe_load_asi(&bpe, asi_path, &load_ms) == 0) {
        printf("--- 1. Real Qwen3.5 SEC_TOKENIZER Hash-BPE (V=%u, load=%.1f ms) ---\n",
               bpe.vocab_size, load_ms);

        int32_t *ids_bpe = (int32_t *)malloc(16384u * sizeof(int32_t));
        int32_t *ids_grd = (int32_t *)malloc(16384u * sizeof(int32_t));
        char    *dec_buf = (char *)malloc(16384u);

        /* Warmup + measure Hash-BPE on 10 KB doc */
        uint32_t n_bpe = hash_bpe_encode(&bpe, doc10k, doc_len, ids_bpe, 16384u);
        double tb0 = e08_now_ms();
        for (int r = 0; r < 20; ++r) {
            n_bpe = hash_bpe_encode(&bpe, doc10k, doc_len, ids_bpe, 16384u);
        }
        double bpe_ms = (e08_now_ms() - tb0) / 20.0;
        size_t dec_len = hash_bpe_decode(&bpe, ids_bpe, n_bpe, dec_buf, 16384u);
        int exact_rt = (dec_len == doc_len && memcmp(dec_buf, doc10k, doc_len) == 0);

        /* Legacy greedy O(N*V) benchmark on same 10 KB doc */
        double tg0 = e08_now_ms();
        uint32_t n_grd = legacy_greedy_encode(&bpe, doc10k, doc_len, ids_grd, 16384u);
        double grd_ms = e08_now_ms() - tg0;
        size_t grd_dec_len = hash_bpe_decode(&bpe, ids_grd, n_grd, dec_buf, 16384u);
        int grd_rt = (grd_dec_len == doc_len && memcmp(dec_buf, doc10k, doc_len) == 0);

        /* Special token round-trip test */
        const char *chat = "<|im_start|>user\nHello 世界!<|im_end|>\n<|im_start|>assistant\n";
        uint32_t n_chat = hash_bpe_encode(&bpe, chat, strlen(chat), ids_bpe, 128u);
        size_t chat_dlen = hash_bpe_decode(&bpe, ids_bpe, n_chat, dec_buf, 16384u);
        int chat_rt = (chat_dlen == strlen(chat) && memcmp(dec_buf, chat, chat_dlen) == 0);

        printf("  Hash-BPE (O(N)):   %4u tokens in %6.3f ms (%9.1f tok/s, %.2f MB/s) | round-trip=%s | ChatML=%s\n",
               n_bpe, bpe_ms, (double)n_bpe * 1000.0 / bpe_ms, ((double)doc_len / 1e6) / (bpe_ms * 1e-3),
               exact_rt ? "EXACT PASS" : "FAIL", chat_rt ? "EXACT PASS" : "FAIL");
        printf("  Legacy Greedy O(NV):%4u tokens in %6.1f ms (%9.1f tok/s) | round-trip=%s | Hash-BPE Speedup: %.1fx\n",
               n_grd, grd_ms, (double)n_grd * 1000.0 / grd_ms,
               grd_rt ? "EXACT PASS" : "CORRUPTED/LOSSY",
               grd_ms / bpe_ms);

        free(ids_bpe); free(ids_grd); free(dec_buf);
        hash_bpe_free(&bpe);
    } else {
        printf("[WARN] Failed to load %s\n", asi_path);
    }

    /* 2. SentencePiece Unigram Viterbi DP (V = 32,000, add_bos=1, <0xNN> fallback) */
    printf("\n--- 2. SentencePiece Unigram Viterbi DP (V=32,000, add_bos=1, <0xNN> fallback) ---\n");
    {
        double ts0 = e08_now_ms();
        SpUnigramTok *sp = sp_build_synthetic_vocab(32000u);
        double sp_build_ms = e08_now_ms() - ts0;
        int32_t *ids_sp = (int32_t *)malloc(16384u * sizeof(int32_t));
        char    *dec_sp = (char *)malloc(16384u);

        uint32_t n_sp = sp_viterbi_encode(sp, doc10k, doc_len, 1, 1, ids_sp, 16384u);
        double tv0 = e08_now_ms();
        for (int r = 0; r < 20; ++r) {
            n_sp = sp_viterbi_encode(sp, doc10k, doc_len, 1, 1, ids_sp, 16384u);
        }
        double vit_ms = (e08_now_ms() - tv0) / 20.0;
        size_t dlen = sp_decode(sp, ids_sp, n_sp, 1, dec_sp, 16384u);
        int sp_rt = (dlen == doc_len && memcmp(dec_sp, doc10k, doc_len) == 0);
        int has_bos = (n_sp > 0u && ids_sp[0] == sp->bos_id);

        printf("  Vocab Build: %.1f ms | Viterbi 10KB: %u tokens in %.3f ms (%.1f tok/s, %.2f MB/s) | BOS=%d | round-trip=%s\n",
               sp_build_ms, n_sp, vit_ms, (double)n_sp * 1000.0 / vit_ms, ((double)doc_len / 1e6) / (vit_ms * 1e-3),
               has_bos, sp_rt ? "EXACT PASS" : "FAIL");

        free(ids_sp); free(dec_sp);
        sp_free(sp);
    }

    /* 3. Unified RoPE Scaling Frequency Generator + Scalar/AVX2 Parity */
    printf("\n--- 3. Unified RoPE Scaling Frequency Generator & Rotation Kernel Parity ---\n");
    printf("  %-14s | %4s | %8s | %6s | %6s | %10s | %10s | %10s\n",
           "Mode", "Dim", "Theta", "Factor", "mscale", "inv[0]", "inv[last]", "MaxRelErr");
    printf("  ---------------+------+----------+--------+--------+------------+------------+-----------\n");

    const RopeConfig rcfgs[] = {
        {ROPE_STANDARD, 128u,   10000.0f, 1.0f, 8192u, 32.0f, 1.0f, 1.0f, 1.0f, 4.0f},
        {ROPE_LINEAR,   128u,   10000.0f, 4.0f, 4096u, 32.0f, 1.0f, 1.0f, 1.0f, 4.0f},
        {ROPE_NTK,      128u,  500000.0f, 4.0f, 8192u, 32.0f, 1.0f, 1.0f, 1.0f, 4.0f},
        {ROPE_YARN,     128u, 1000000.0f, 8.0f, 4096u, 32.0f, 1.0f, 1.0f, 1.0f, 4.0f},
        {ROPE_LLAMA31,  128u,  500000.0f, 8.0f, 8192u, 32.0f, 1.0f, 1.0f, 1.0f, 4.0f},
    };
    const char *rnames[] = {"Standard", "Linear", "NTK-aware", "YaRN", "Llama-3.1"};

    for (size_t ri = 0; ri < sizeof(rcfgs) / sizeof(rcfgs[0]); ++ri) {
        float inv_f[64], mscale = 1.0f;
        rope_compute_inv_freq(&rcfgs[ri], inv_f, &mscale);
        /* Verify endpoints & exact double reference */
        double ref0 = 1.0;
        double theta = rcfgs[ri].theta, fac = rcfgs[ri].factor;
        double d = rcfgs[ri].rope_dim;
        if (rcfgs[ri].type == ROPE_LINEAR) ref0 = 1.0 / fac;
        else if (rcfgs[ri].type == ROPE_YARN || rcfgs[ri].type == ROPE_LLAMA31) ref0 = 1.0; /* high-freq i=0 unchanged! */
        double err0 = fabs((double)inv_f[0] - ref0) / ref0;

        /* Reference for lowest frequency i = 63 */
        double base_last = 1.0 / pow(theta, (d - 2.0) / d);
        double ref_last = base_last;
        if (rcfgs[ri].type == ROPE_LINEAR || rcfgs[ri].type == ROPE_YARN || rcfgs[ri].type == ROPE_LLAMA31) {
            ref_last = base_last / fac;
        } else if (rcfgs[ri].type == ROPE_NTK) {
            double adj_t = theta * pow(fac, d / (d - 2.0));
            ref_last = 1.0 / pow(adj_t, (d - 2.0) / d);
        }
        double err_last = fabs((double)inv_f[63] - ref_last) / ref_last;
        double max_err = (err0 > err_last) ? err0 : err_last;

        printf("  %-14s | %4u | %8.0f | %6.1f | %6.4f | %10.4e | %10.4e | %10.3e\n",
               rnames[ri], rcfgs[ri].rope_dim, rcfgs[ri].theta, rcfgs[ri].factor, mscale,
               inv_f[0], inv_f[63], max_err);
    }

    /* Scalar vs AVX2 RoPE Rotation Parity & Throughput (32 heads x 128 dim) */
    {
        const uint32_t nh = 32u, hd = 128u, half = 64u;
        float inv_f[64], cos_t[64], sin_t[64], mscale = 1.0f;
        rope_compute_inv_freq(&rcfgs[4], inv_f, &mscale);
        float pos = 12345.0f;
        for (uint32_t i = 0u; i < half; ++i) {
            float ang = pos * inv_f[i];
            cos_t[i] = cosf(ang) * mscale;
            sin_t[i] = sinf(ang) * mscale;
        }
        float *v_sc = (float *)e08_aligned_alloc(32u, (size_t)nh * hd * sizeof(float));
        float *v_av = (float *)e08_aligned_alloc(32u, (size_t)nh * hd * sizeof(float));
        uint64_t rng = 0x524F50455F544553ULL;
        for (uint32_t i = 0u; i < nh * hd; ++i) v_sc[i] = v_av[i] = e08_rand_normal(&rng);

        for (uint32_t h = 0u; h < nh; ++h) {
            rope_apply_neox_scalar(v_sc + (size_t)h * hd, cos_t, sin_t, hd);
#if E08_HAS_AVX2
            rope_apply_neox_avx2(v_av + (size_t)h * hd, cos_t, sin_t, hd);
#else
            rope_apply_neox_scalar(v_av + (size_t)h * hd, cos_t, sin_t, hd);
#endif
        }
        printf("\n  RoPE Rotation Parity (Scalar vs %s, 32x128): relL2 = %.3e\n",
               e08_build_isa_name(), e08_rel_l2(v_sc, v_av, (size_t)nh * hd));

        double tr0 = e08_now_ms();
        for (int it = 0; it < 10000; ++it) {
            for (uint32_t h = 0u; h < nh; ++h) {
#if E08_HAS_AVX2
                rope_apply_neox_avx2(v_av + (size_t)h * hd, cos_t, sin_t, hd);
#else
                rope_apply_neox_scalar(v_av + (size_t)h * hd, cos_t, sin_t, hd);
#endif
            }
        }
        double rope_us = (e08_now_ms() - tr0) * 1000.0 / 10000.0;
        printf("  RoPE Rotation Throughput (32 heads x 128 dim): %.2f us/layer\n", rope_us);
        e08_aligned_free(v_sc);
        e08_aligned_free(v_av);
    }

    free(doc10k);
    return 0;
}
