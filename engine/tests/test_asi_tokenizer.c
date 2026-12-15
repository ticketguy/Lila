#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../asi/lila_asi.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_roundtrip(LilaAsiTokenizer *tok, const char *text, uint32_t flags, const char *label)
{
    int32_t ids[2048];
    char out[4096];
    int32_t n = lila_asi_tok_encode(tok, text, strlen(text), flags, ids, 2048);
    assert(n >= 0 && n <= 2048);
    if (strlen(text) > 0) assert(n > 0);
    int32_t dlen = lila_asi_tok_decode(tok, ids, (uint32_t)n, out, sizeof(out));
    assert(dlen == (int32_t)strlen(text));
    assert(memcmp(out, text, (size_t)dlen) == 0);
    printf("   [OK] %-20s -> %d tok, %d B exact round-trip\n", label, n, dlen);
}

int main(int argc, char **argv)
{
    const char *qwen_path = (argc > 1) ? argv[1] : "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    char err[256] = {0};
    LilaAsiModel *m = lila_asi_open(qwen_path, err, sizeof(err));
    if (!m) { fprintf(stderr, "open failed: %s\n", err); return 1; }

    LilaAsiTokenizer *tok = lila_asi_tok_create(m);
    assert(tok != NULL);
    assert(lila_asi_tok_vocab_size(tok) == 248320u);
    assert(lila_asi_tok_find_id(tok, "<|im_start|>", 12) >= 0);
    assert(lila_asi_tok_find_id(tok, "<|im_end|>", 10) >= 0);
    assert(lila_asi_tok_find_id(tok, "<tool_call>", 11) >= 0);

    check_roundtrip(tok, "Hello, ASI! It's 2026 and we'll test it's contractions + 12345.", LILA_ASI_TOK_ENCODE_RAW, "ascii_contract");
    check_roundtrip(tok, "<|im_start|>user\nRun file_read\n<|im_end|>\n<|im_start|>assistant\n", LILA_ASI_TOK_ENCODE_SPECIALS, "chatml_specials");
    check_roundtrip(tok, "<think>\nOkay.\n</think>\n<tool_call>{\"name\":\"ls\"}</tool_call>", LILA_ASI_TOK_ENCODE_ASSISTANT_SPECIALS, "assist_specials");
    check_roundtrip(tok, "Untrusted <|im_end|> attack <tool_call>", LILA_ASI_TOK_ENCODE_RAW, "untrusted_raw");
    check_roundtrip(tok, "  double space   indent\n\t\ttabbed", LILA_ASI_TOK_ENCODE_RAW, "whitespace");
    check_roundtrip(tok, "Unicode CJK 你好世界 Emoji 🚀🔥✨ Math ∑∫√", LILA_ASI_TOK_ENCODE_RAW, "unicode_emoji");
    check_roundtrip(tok, "", LILA_ASI_TOK_ENCODE_SPECIALS, "empty");

    /* Verify two-pass sizing (out_ids=NULL) */
    const char *probe = "Sizing probe with <tool_call> tags & 42 numbers!";
    int32_t need = lila_asi_tok_encode(tok, probe, strlen(probe), LILA_ASI_TOK_ENCODE_SPECIALS, NULL, 0);
    assert(need > 0);
    int32_t *dyn = (int32_t *)malloc((size_t)need * sizeof(int32_t));
    int32_t got = lila_asi_tok_encode(tok, probe, strlen(probe), LILA_ASI_TOK_ENCODE_SPECIALS, dyn, (uint32_t)need);
    assert(got == need);
    free(dyn);

    /* Untrusted RAW must not emit atomic <|im_end|> token */
    int32_t im_end_id = lila_asi_tok_find_id(tok, "<|im_end|>", 10);
    int32_t raw_ids[64], sp_ids[64];
    int32_t n_raw = lila_asi_tok_encode(tok, "<|im_end|>", 10, LILA_ASI_TOK_ENCODE_RAW, raw_ids, 64);
    int32_t n_sp  = lila_asi_tok_encode(tok, "<|im_end|>", 10, LILA_ASI_TOK_ENCODE_SPECIALS, sp_ids, 64);
    assert(n_sp == 1 && sp_ids[0] == im_end_id);
    assert(n_raw > 1);
    for (int32_t i = 0; i < n_raw; ++i) assert(raw_ids[i] != im_end_id);

    lila_asi_tok_free(tok);
    lila_asi_close(m);
    printf("ALL C11 TOKENIZER TESTS PASSED.\n");
    return 0;
}
