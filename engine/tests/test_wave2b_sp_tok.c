#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../asi/asi_tokenizer.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_sp_roundtrip(const LilaAsiTokenizer *tok,
                               const char *text,
                               uint32_t flags,
                               const char *label)
{
    int32_t ids[1024];
    char out[4096];
    int32_t n = lila_asi_tok_encode(tok, text, strlen(text), flags, ids, 1024);
    assert(n >= 0 && n <= 1024);
    if (strlen(text) > 0) assert(n > 0);
    int32_t dlen = lila_asi_tok_decode(tok, ids, (uint32_t)n, out, sizeof(out));
    assert(dlen == (int32_t)strlen(text));
    assert(memcmp(out, text, (size_t)dlen) == 0);
    printf("   [OK] %-24s -> %d tok, %d B exact round-trip\n", label, n, dlen);
}

static void test_asi_spm_json(void)
{
    printf("1. Testing ASI/GGUF SentencePiece JSON (Viterbi DP + <0xNN> + specials)...\n");
    /*
     * Viterbi optimality test:
     *   "▁abcd" (score -1.0) vs "▁ab" (-2.0) + "cd" (-2.0) -> sum -4.0.
     *   Wait: for "abcd": "▁abcd" (-1.0) > "▁ab"+"cd" (-4.0).
     *   For "▁xyz" (-8.0) vs "▁x" (-1.0) + "y" (-1.0) + "z" (-1.0) = -3.0:
     *     Greedy longest-match would pick "▁xyz" (-8.0),
     *     Viterbi DP MUST pick ["▁x", "y", "z"] (-3.0 > -8.0)!
     */
    char json[16384];
    size_t pos = 0;
    pos += (size_t)snprintf(json + pos, sizeof(json) - pos,
        "{"
        "\"model_type\":\"spm\","
        "\"bos_token_id\":1,"
        "\"eos_token_id\":2,"
        "\"unk_token_id\":0,"
        "\"add_bos_token\":false,"
        "\"tokens\":[\"<unk>\",\"<s>\",\"</s>\",");
    /* IDs 3..258: <0x00>..<0xFF> */
    for (int b = 0; b < 256; ++b)
    {
        pos += (size_t)snprintf(json + pos, sizeof(json) - pos, "\"<0x%02X>\",", b);
    }
    const char *extra_pieces[] = {
        "\\u2581",          /* 259 */
        "\\u2581hello",     /* 260 */
        "\\u2581world",     /* 261 */
        "\\u2581xyz",       /* 262: trap for greedy (-8.0) */
        "\\u2581x",         /* 263 */
        "y",                /* 264 */
        "z",                /* 265 */
        "!",                /* 266 */
        ",",                /* 267 */
        "\\u2581Caf",       /* 268 */
        "a", "b", "c", "d", "e", "h", "l", "o", "r", "w", /* 269..278 */
        "\\u2581a", "\\u2581b", "\\u2581c",                /* 279..281 */
        "<|im_end|>"        /* 282 */
    };
    const float extra_scores[] = {
        -3.5f, -1.2f, -1.3f, -8.0f, -1.0f, -1.0f, -1.0f, -2.5f, -2.5f, -2.0f,
        -6.0f, -6.0f, -6.0f, -6.0f, -6.0f, -6.0f, -6.0f, -6.0f, -6.0f, -6.0f,
        -4.0f, -4.0f, -4.0f, -0.5f
    };
    const int extra_tt[] = {
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 3
    };
    size_t n_extra = sizeof(extra_pieces) / sizeof(extra_pieces[0]);
    for (size_t i = 0; i < n_extra; ++i)
    {
        pos += (size_t)snprintf(json + pos, sizeof(json) - pos, "\"%s\"%s",
                                extra_pieces[i], (i + 1 < n_extra) ? "," : "");
    }
    pos += (size_t)snprintf(json + pos, sizeof(json) - pos, "],\"scores\":[0.0,0.0,0.0,");
    for (int b = 0; b < 256; ++b)
        pos += (size_t)snprintf(json + pos, sizeof(json) - pos, "-15.0,");
    for (size_t i = 0; i < n_extra; ++i)
        pos += (size_t)snprintf(json + pos, sizeof(json) - pos, "%.2f%s",
                                (double)extra_scores[i], (i + 1 < n_extra) ? "," : "");
    pos += (size_t)snprintf(json + pos, sizeof(json) - pos, "],\"token_type\":[2,3,3,");
    for (int b = 0; b < 256; ++b)
        pos += (size_t)snprintf(json + pos, sizeof(json) - pos, "6,");
    for (size_t i = 0; i < n_extra; ++i)
        pos += (size_t)snprintf(json + pos, sizeof(json) - pos, "%d%s",
                                extra_tt[i], (i + 1 < n_extra) ? "," : "");
    pos += (size_t)snprintf(json + pos, sizeof(json) - pos, "]}");
    assert(pos < sizeof(json));

    LilaAsiTokenizer *tok = lila_asi_tok_create_from_json(json, pos);
    assert(tok != NULL);
    assert(lila_asi_tok_vocab_size(tok) == (uint32_t)(259 + n_extra));
    assert(lila_asi_tok_eos_id(tok) == 2);
    assert(lila_asi_tok_find_id(tok, "<s>", 3) == 1);
    assert(lila_asi_tok_find_id(tok, "</s>", 4) == 2);
    assert(lila_asi_tok_find_id(tok, "<|im_end|>", 10) == 282);

    /* Verify Viterbi beats greedy longest-match on "xyz" */
    int32_t vit_ids[32];
    int32_t n_vit = lila_asi_tok_encode(tok, "xyz", 3, LILA_ASI_TOK_ENCODE_RAW, vit_ids, 32);
    assert(n_vit == 3);
    assert(vit_ids[0] == 263 && vit_ids[1] == 264 && vit_ids[2] == 265);
    printf("   [OK] Viterbi optimality   -> [263, 264, 265] (-3.0 > -8.0 greedy)\n");

    check_sp_roundtrip(tok, "hello world!", LILA_ASI_TOK_ENCODE_RAW, "ascii_basic");
    check_sp_roundtrip(tok, " hello  world ", LILA_ASI_TOK_ENCODE_RAW, "leading_double_spaces");
    check_sp_roundtrip(tok, "Café 🚀🔥✨ 中文", LILA_ASI_TOK_ENCODE_RAW, "utf8_emoji_fallback");
    check_sp_roundtrip(tok, "<s>hello world</s>", LILA_ASI_TOK_ENCODE_SPECIALS, "bos_eos_specials");
    check_sp_roundtrip(tok, "hello<|im_end|>world", LILA_ASI_TOK_ENCODE_SPECIALS, "custom_special");
    check_sp_roundtrip(tok, "<s>untrusted</s>", LILA_ASI_TOK_ENCODE_RAW, "untrusted_raw");
    check_sp_roundtrip(tok, "", LILA_ASI_TOK_ENCODE_SPECIALS, "empty");

    /* Verify raw mode does NOT emit atomic <s> or </s> */
    int32_t raw_ids[64];
    int32_t n_raw = lila_asi_tok_encode(tok, "<s></s>", 7, LILA_ASI_TOK_ENCODE_RAW, raw_ids, 64);
    assert(n_raw > 2);
    for (int32_t i = 0; i < n_raw; ++i)
        assert(raw_ids[i] != 1 && raw_ids[i] != 2);

    /* Verify two-pass sizing & decode buffer truncation */
    const char *probe = "hello world 🚀!";
    int32_t need = lila_asi_tok_encode(tok, probe, strlen(probe), LILA_ASI_TOK_ENCODE_RAW, NULL, 0);
    assert(need > 0);
    int32_t *dyn = (int32_t *)malloc((size_t)need * sizeof(int32_t));
    int32_t got = lila_asi_tok_encode(tok, probe, strlen(probe), LILA_ASI_TOK_ENCODE_RAW, dyn, (uint32_t)need);
    assert(got == need);

    char small_buf[6];
    int32_t full_dlen = lila_asi_tok_decode(tok, dyn, (uint32_t)got, small_buf, sizeof(small_buf));
    assert(full_dlen == (int32_t)strlen(probe));
    assert(small_buf[5] == '\0');
    assert(memcmp(small_buf, "hello", 5) == 0);
    free(dyn);

    lila_asi_tok_free(tok);
}

static void test_hf_unigram_json(void)
{
    printf("2. Testing HuggingFace Unigram tokenizer.json + add_bos_token...\n");
    const char *hf_json =
        "{"
        "\"version\":\"1.0\","
        "\"add_bos_token\":true,"
        "\"bos_token_id\":1,"
        "\"eos_token_id\":2,"
        "\"added_tokens\":["
          "{\"id\":0,\"content\":\"<unk>\",\"special\":true},"
          "{\"id\":1,\"content\":\"<s>\",\"special\":true},"
          "{\"id\":2,\"content\":\"</s>\",\"special\":true},"
          "{\"id\":13,\"content\":\"<custom>\",\"special\":true}"
        "],"
        "\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":[]},"
        "\"model\":{"
          "\"type\":\"Unigram\","
          "\"unk_id\":0,"
          "\"vocab\":["
            "[\"<unk>\",0.0],"
            "[\"<s>\",0.0],"
            "[\"</s>\",0.0],"
            "[\"<0xF0>\",-12.0],"
            "[\"<0x9F>\",-12.0],"
            "[\"<0x9A>\",-12.0],"
            "[\"<0x80>\",-12.0],"
            "[\"\\u2581\",-4.0],"
            "[\"\\u2581test\",-1.5],"
            "[\"t\",-5.0],"
            "[\"e\",-5.0],"
            "[\"s\",-5.0],"
            "[\"\\u2581hi\",-1.0]"
          "]"
        "}"
        "}";

    LilaAsiTokenizer *tok = lila_asi_tok_create_from_json(hf_json, strlen(hf_json));
    assert(tok != NULL);
    assert(lila_asi_tok_vocab_size(tok) == 14u);
    assert(lila_asi_tok_eos_id(tok) == 2);
    assert(lila_asi_tok_find_id(tok, "<custom>", 8) == 13);

    /* With add_bos_token=true and ENCODE_SPECIALS, BOS (1) is prepended */
    int32_t ids[64];
    int32_t n = lila_asi_tok_encode(tok, "hi test 🚀", strlen("hi test 🚀"), LILA_ASI_TOK_ENCODE_SPECIALS, ids, 64);
    assert(n > 0);
    assert(ids[0] == 1);
    assert(ids[1] == 12); /* ▁hi */
    assert(ids[2] == 8);  /* ▁test */
    char out[256];
    int32_t dlen = lila_asi_tok_decode(tok, ids, (uint32_t)n, out, sizeof(out));
    assert(dlen == (int32_t)strlen("<s>hi test 🚀"));
    assert(memcmp(out, "<s>hi test 🚀", (size_t)dlen) == 0);
    printf("   [OK] HF Unigram BOS+emoji -> %d tok, %d B exact ('%s')\n", n, dlen, out);

    /* With ENCODE_RAW, BOS is NOT prepended and <custom> is not atomic */
    check_sp_roundtrip(tok, "test hi 🚀", LILA_ASI_TOK_ENCODE_RAW, "hf_raw_no_bos");
    {
        int32_t raw_sp[32];
        int32_t nr = lila_asi_tok_encode(tok, "<custom>", 8, LILA_ASI_TOK_ENCODE_RAW, raw_sp, 32);
        assert(nr > 0);
        for (int32_t i = 0; i < nr; ++i) assert(raw_sp[i] != 1 && raw_sp[i] != 13);
        printf("   [OK] hf_raw_no_special    -> %d tok (never emits BOS/custom)\n", nr);
    }
    /* With add_bos_token=true and ENCODE_SPECIALS, BOS is prepended before "hi<custom>test" */
    {
        const char *mid = "hi<custom>test";
        int32_t mn = lila_asi_tok_encode(tok, mid, strlen(mid), LILA_ASI_TOK_ENCODE_SPECIALS, ids, 64);
        assert(mn >= 4 && ids[0] == 1);
        int32_t md = lila_asi_tok_decode(tok, ids, (uint32_t)mn, out, sizeof(out));
        assert(md == (int32_t)strlen("<s>hi<custom>test"));
        assert(memcmp(out, "<s>hi<custom>test", (size_t)md) == 0);
        printf("   [OK] hf_added_special_mid -> %d tok, %d B exact ('%s')\n", mn, md, out);
    }

    lila_asi_tok_free(tok);
}

int main(void)
{
    test_asi_spm_json();
    test_hf_unigram_json();
    printf("ALL SENTENCEPIECE UNIGRAM VITERBI TESTS PASSED.\n");
    return 0;
}
