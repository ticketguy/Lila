#include "asi_state_centric.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static void hex_encode(const uint8_t *in, size_t n, char *out)
{
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i)
    {
        out[i * 2] = hex[(in[i] >> 4) & 0xF];
        out[i * 2 + 1] = hex[in[i] & 0xF];
    }
    out[n * 2] = '\0';
}

static int test_sha256_and_sample_ex(void)
{
    printf("=== [Test 1] SHA-256 & lila_asi_sample_ex ===\n");
    uint8_t digest[32];
    char hex[65];

    lila_asi_sha256("", 0, digest);
    hex_encode(digest, 32, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
          "SHA-256 empty string mismatch");

    lila_asi_sha256("abc", 3, digest);
    hex_encode(digest, 32, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
          "SHA-256 'abc' mismatch");

    /* Synthetic logits with 4 finite values + non-finite entries */
    float logits[8] = { -INFINITY, 3.0f, 1.5f, 1.5f, -0.5f, NAN, -10.0f, -INFINITY };
    AsiSampleStats st;
    uint64_t rng1 = 0x123456789ABCDEF0ULL;
    uint64_t rng2 = rng1;

    int32_t g_tok = lila_asi_sample_ex(logits, 8, 0.0f, 64, 0.9f, &rng1, &st);
    int32_t g_ref = lila_asi_sample(logits, 8, 0.0f, 64, 0.9f, &rng2);
    CHECK(g_tok == 1 && g_tok == g_ref, "Greedy token mismatch");
    CHECK(st.token_id == 1, "stats.token_id mismatch");
    CHECK(st.n_finite == 5, "stats.n_finite should be 5");
    CHECK(fabsf(st.top1_logit - 3.0f) < 1e-6f, "top1_logit mismatch");
    CHECK(fabsf(st.top2_logit - 1.5f) < 1e-6f, "top2_logit mismatch");
    CHECK(fabsf(st.margin - 1.5f) < 1e-6f, "margin mismatch");

    /* Independent FP64 check for top1_logprob and entropy */
    double vals[5] = { 3.0, 1.5, 1.5, -0.5, -10.0 };
    double sum_e = 0.0;
    for (int i = 0; i < 5; ++i) sum_e += exp(vals[i] - 3.0);
    double lse = 3.0 + log(sum_e);
    double exp_lp = 3.0 - lse;
    double exp_ent = 0.0;
    for (int i = 0; i < 5; ++i)
    {
        double p = exp(vals[i] - lse);
        exp_ent -= p * (vals[i] - lse);
    }
    CHECK(fabs((double)st.top1_logprob - exp_lp) < 1e-5, "top1_logprob mismatch");
    CHECK(fabs((double)st.entropy - exp_ent) < 1e-5, "entropy mismatch");

    /* Sampled parity with lila_asi_sample */
    float slogits[8] = { 0.1f, 3.0f, 2.5f, 1.0f, -0.5f, -2.0f, 0.5f, -1.0f };
    int32_t s_tok = lila_asi_sample_ex(slogits, 8, 0.7f, 4, 0.9f, &rng1, &st);
    int32_t s_ref = lila_asi_sample(slogits, 8, 0.7f, 4, 0.9f, &rng2);
    CHECK(s_tok == s_ref && rng1 == rng2 && st.token_id == s_tok, "Sampled parity mismatch");

    printf("  PASS: SHA-256 + lila_asi_sample_ex (margin=%.4f, logprob=%.6f, entropy=%.6f)\n",
           st.margin, st.top1_logprob, st.entropy);
    return 0;
}

static int flip_one_bit_in_file(const char *src, const char *dst, size_t byte_offset)
{
    FILE *fi = fopen(src, "rb");
    if (!fi) return -1;
    fseek(fi, 0, SEEK_END);
    long sz = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    if (sz <= 0 || byte_offset >= (size_t)sz) { fclose(fi); return -1; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fi); return -1; }
    if (fread(buf, 1, (size_t)sz, fi) != (size_t)sz) { free(buf); fclose(fi); return -1; }
    fclose(fi);

    buf[byte_offset] ^= 0x01u;

    FILE *fo = fopen(dst, "wb");
    if (!fo) { free(buf); return -1; }
    int ok = (fwrite(buf, 1, (size_t)sz, fo) == (size_t)sz);
    fclose(fo);
    free(buf);
    return ok ? 0 : -1;
}

int main(int argc, char **argv)
{
    const char *asi_path = (argc > 1) ? argv[1] : "/tmp/qwen35_0.8b.asi";
    const char *tmp_dir  = (argc > 2) ? argv[2] : "/tmp/e06_sc_test";

    /* Disable speculative decoding for deterministic step-by-step verification */
    setenv("LILA_ASI_SPECULATIVE", "0", 1);

    if (test_sha256_and_sample_ex() != 0) return 1;

    printf("=== [Test 2] Real Model Fork / Branch A / Restore / Branch B + Provenance ===\n");
    char err[256] = {0};
    LilaAsiModel *model = lila_asi_open(asi_path, err, sizeof(err));
    CHECK(model != NULL, err[0] ? err : "lila_asi_open failed");

    AsiV2ModelConfig cfg;
    CHECK(lila_asi_model_info(model, &cfg) == 0, "lila_asi_model_info failed");
    uint32_t V = cfg.vocab_size;

    LilaAsiSession *s_main  = lila_asi_session_create(model, 256, 2, err, sizeof(err));
    LilaAsiSession *s_clean = lila_asi_session_create(model, 256, 2, err, sizeof(err));
    CHECK(s_main != NULL && s_clean != NULL, "session create failed");

    float *logits_main  = (float *)malloc((size_t)V * sizeof(float));
    float *logits_clean = (float *)malloc((size_t)V * sizeof(float));
    float *logits_disk  = (float *)malloc((size_t)V * sizeof(float));
    CHECK(logits_main && logits_clean && logits_disk, "OOM logits");

    /* 20-token prompt (> 16 KV page tokens so CoW page sharing is exercised!) */
    const int32_t prompt[20] = {
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645,
        198, 151644, 872, 198, 3838, 374, 220, 17, 10, 17
    };
    const uint32_t P = 20;

    CHECK(lila_asi_eval_batch(s_main, prompt, P, 0, logits_main) == 0, "prefill s_main failed");
    CHECK(lila_asi_eval_batch(s_clean, prompt, P, 0, logits_clean) == 0, "prefill s_clean failed");
    CHECK(memcmp(logits_main, logits_clean, (size_t)V * sizeof(float)) == 0,
          "initial prefill logits differ");

    uint64_t root_rng = 0xCAFEBABE12345678ULL;
    uint32_t cp_root = 0;
    CHECK(lila_asi_cp_fork(s_main, P, root_rng, "root", &cp_root) == 0, "fork cp_root failed");

    /* Branch A: force a diverging token + generate 9 more (total 10 tokens) */
    int32_t tok_a = 1000; /* arbitrary diverging token */
    for (uint32_t i = 0; i < 10; ++i)
    {
        CHECK(lila_asi_eval_token(s_main, tok_a, P + i, logits_main) == 0, "branch A step failed");
        tok_a = lila_asi_sample(logits_main, V, 0.0f, 0, 1.0f, &root_rng);
    }
    uint32_t cp_branch_a = 0;
    CHECK(lila_asi_cp_fork(s_main, P + 10, root_rng, "branch_a", &cp_branch_a) == 0, "fork branch_a failed");

    /* Verify CoW KV page sharing between cp_root (20 tok -> page 0 full [0..15]) and cp_branch_a */
    AsiCowStats cow;
    CHECK(lila_asi_cp_cow_stats(s_main, &cow) == 0, "cow stats failed");
    printf("  CoW stats after Branch A: live_slots=%u phys=%u logical=%u shared=%u reuses=%llu\n",
           cow.live_slots, cow.physical_kv_pages, cow.logical_kv_pages,
           cow.shared_kv_pages, (unsigned long long)cow.cow_reuses);
    CHECK(cow.cow_reuses > 0 && cow.shared_kv_pages > 0, "expected CoW KV page reuse on prefix page 0");

    /* Restore cp_root: must mark cp_branch_a as ABANDONED */
    uint32_t rest_n = 0;
    uint64_t rest_rng = 0;
    CHECK(lila_asi_cp_restore(s_main, cp_root, &rest_n, &rest_rng) == 0, "restore cp_root failed");
    CHECK(rest_n == P && rest_rng == 0xCAFEBABE12345678ULL, "restored metadata mismatch");

    AsiCheckpointInfo info_a;
    CHECK(lila_asi_cp_get_info(s_main, cp_branch_a, &info_a) == 0, "get_info branch_a failed");
    CHECK(info_a.prov.status == ASI_BRANCH_ABANDONED, "branch_a must be marked ABANDONED after rollback");
    CHECK(lila_asi_cp_commit(s_main, cp_branch_a) != 0, "committing ABANDONED branch_a MUST fail");

    /* Branch B: generate 10 greedy tokens starting from restored cp_root, compare vs s_clean */
    int32_t tok_b_main  = lila_asi_sample(logits_clean, V, 0.0f, 0, 1.0f, &rest_rng);
    int32_t tok_b_clean = tok_b_main;
    int32_t branch_b_tokens[10];
    for (uint32_t i = 0; i < 10; ++i)
    {
        branch_b_tokens[i] = tok_b_main;
        CHECK(lila_asi_eval_token(s_main, tok_b_main, P + i, logits_main) == 0, "branch B main step failed");
        CHECK(lila_asi_eval_token(s_clean, tok_b_clean, P + i, logits_clean) == 0, "branch B clean step failed");
        CHECK(memcmp(logits_main, logits_clean, (size_t)V * sizeof(float)) == 0,
              "CROSS-BRANCH POLLUTION DETECTED: logits_main != logits_clean");
        tok_b_main  = lila_asi_sample(logits_main, V, 0.0f, 0, 1.0f, &rest_rng);
        tok_b_clean = lila_asi_sample(logits_clean, V, 0.0f, 0, 1.0f, &rest_rng);
        CHECK(tok_b_main == tok_b_clean, "branch B token diverged from clean run");
    }

    /* Verify raw DeltaNet + FP16 KV state bytes SHA-256 == clean run (memcmp == 0) */
    uint8_t sha_main[32], sha_clean[32];
    CHECK(lila_asi_session_state_sha256(s_main, P + 10, sha_main) == 0, "state sha256 main failed");
    CHECK(lila_asi_session_state_sha256(s_clean, P + 10, sha_clean) == 0, "state sha256 clean failed");
    CHECK(memcmp(sha_main, sha_clean, 32) == 0, "DeltaNet+KV raw state digest differs from clean run!");

    uint32_t cp_branch_b = 0;
    CHECK(lila_asi_cp_fork(s_main, P + 10, rest_rng, "branch_b", &cp_branch_b) == 0, "fork branch_b failed");
    CHECK(lila_asi_cp_commit(s_main, cp_branch_b) == 0, "commit branch_b failed");

    AsiCheckpointInfo info_b;
    CHECK(lila_asi_cp_get_info(s_main, cp_branch_b, &info_b) == 0, "get_info branch_b failed");
    CHECK(info_b.prov.status == ASI_BRANCH_COMMITTED, "branch_b status must be COMMITTED");
    CHECK(info_b.prov.n_tokens == P + 10, "branch_b n_tokens mismatch");
    CHECK(memcmp(info_b.prov.token_trajectory_sha256, info_a.prov.token_trajectory_sha256, 32) != 0,
          "branch_a and branch_b trajectory hashes must differ");
    printf("  PASS: Zero cross-branch DeltaNet+KV pollution (memcmp == 0), ABANDONED commit blocked, COMMITTED ok\n");

    printf("=== [Test 3] ASITREE1 Disk Round-Trip & 1-Bit Tamper Rejection ===\n");
    uint8_t key_hash[32];
    uint8_t wrong_key[32];
    lila_asi_sha256("e06-session-key", 15, key_hash);
    lila_asi_sha256("wrong-key", 9, wrong_key);

    char ckpt_path[512], tamper_hdr[512], tamper_pay[512];
    snprintf(ckpt_path, sizeof(ckpt_path), "%s.asitree1", tmp_dir);
    snprintf(tamper_hdr, sizeof(tamper_hdr), "%s.tamper_hdr.asitree1", tmp_dir);
    snprintf(tamper_pay, sizeof(tamper_pay), "%s.tamper_pay.asitree1", tmp_dir);

    CHECK(lila_asi_cp_save_file(s_main, cp_branch_b, key_hash, ckpt_path) == 0, "cp_save_file failed");

    LilaAsiSession *s_disk = lila_asi_session_create(model, 256, 2, err, sizeof(err));
    CHECK(s_disk != NULL, "s_disk create failed");
    uint32_t cp_loaded = 0;
    CHECK(lila_asi_cp_load_file(s_disk, key_hash, ckpt_path, "from_disk", &cp_loaded) == 0,
          "cp_load_file failed");

    AsiCheckpointInfo info_disk;
    CHECK(lila_asi_cp_get_info(s_disk, cp_loaded, &info_disk) == 0, "get_info disk failed");
    CHECK(info_disk.prov.branch_id == info_b.prov.branch_id &&
          info_disk.prov.parent_branch_id == info_b.prov.parent_branch_id &&
          info_disk.prov.status == ASI_BRANCH_COMMITTED &&
          memcmp(info_disk.prov.token_trajectory_sha256, info_b.prov.token_trajectory_sha256, 32) == 0,
          "loaded provenance mismatch");

    uint32_t dn = 0;
    uint64_t drng = 0;
    CHECK(lila_asi_cp_restore(s_disk, cp_loaded, &dn, &drng) == 0, "restore loaded cp failed");
    CHECK(dn == P + 10 && drng == rest_rng, "loaded restore meta mismatch");
    CHECK(lila_asi_eval_token(s_disk, tok_b_main, P + 10, logits_disk) == 0, "eval after disk restore failed");
    CHECK(lila_asi_eval_token(s_clean, tok_b_clean, P + 10, logits_clean) == 0, "eval clean +1 failed");
    CHECK(memcmp(logits_disk, logits_clean, (size_t)V * sizeof(float)) == 0,
          "disk-restored next-token logits differ from clean run!");

    /* 1-bit tamper tests */
    CHECK(flip_one_bit_in_file(ckpt_path, tamper_hdr, 32) == 0, "flip header bit failed");
    CHECK(flip_one_bit_in_file(ckpt_path, tamper_pay, sizeof(AsiTreeFileHeader) + 64) == 0, "flip payload bit failed");
    uint32_t bad_cp = 0;
    CHECK(lila_asi_cp_load_file(s_disk, key_hash, tamper_hdr, "bad1", &bad_cp) != 0,
          "1-bit header tamper was NOT rejected!");
    CHECK(lila_asi_cp_load_file(s_disk, key_hash, tamper_pay, "bad2", &bad_cp) != 0,
          "1-bit payload tamper was NOT rejected!");
    CHECK(lila_asi_cp_load_file(s_disk, wrong_key, ckpt_path, "bad3", &bad_cp) != 0,
          "wrong key_hash was NOT rejected!");
    unlink(ckpt_path);
    unlink(tamper_hdr);
    unlink(tamper_pay);
    lila_asi_session_free(s_disk);
    printf("  PASS: ASITREE1 disk round-trip bit-exact; 1-bit header/payload tamper & wrong key rejected\n");

    printf("=== [Test 4] 16-Slot Capacity & Deletion ===\n");
    LilaAsiSession *s_cap = lila_asi_session_create(model, 128, 2, err, sizeof(err));
    CHECK(s_cap != NULL, "s_cap create failed");
    CHECK(lila_asi_eval_batch(s_cap, prompt, 8, 0, logits_main) == 0, "prefill s_cap failed");
    uint32_t slot_ids[16];
    for (int i = 0; i < 16; ++i)
    {
        CHECK(lila_asi_cp_fork(s_cap, 8, (uint64_t)i + 1, "cap_slot", &slot_ids[i]) == 0,
              "fork within 16 slots failed");
    }
    uint32_t overflow_id = 0;
    CHECK(lila_asi_cp_fork(s_cap, 8, 99, "overflow", &overflow_id) != 0,
          "17th live slot should fail");
    CHECK(lila_asi_cp_delete(s_cap, slot_ids[5]) == 0, "delete slot 5 failed");
    CHECK(lila_asi_cp_fork(s_cap, 8, 100, "reused", &overflow_id) == 0,
          "fork after delete failed");
    for (int i = 0; i < 16; ++i)
    {
        if (i != 5) CHECK(lila_asi_cp_delete(s_cap, slot_ids[i]) == 0, "delete slot failed");
    }
    CHECK(lila_asi_cp_delete(s_cap, overflow_id) == 0, "delete reused slot failed");
    CHECK(lila_asi_cp_cow_stats(s_cap, &cow) == 0 && cow.live_slots == 0 && cow.physical_kv_pages == 0,
          "all slots & CoW pages should be freed");
    lila_asi_session_free(s_cap);
    printf("  PASS: 16-slot limit enforced, slot reuse & full CoW page release verified\n");

    printf("=== [Test 5] Crash-Recoverable Session WAL (Real Qwen3.5-0.8B) ===\n");
    char wal_dir[512];
    snprintf(wal_dir, sizeof(wal_dir), "%s_wal", tmp_dir);
    /* Remove any stale WAL file */
    char old_wal[700];
    snprintf(old_wal, sizeof(old_wal), "%s/sess_crash.wal", wal_dir);
    unlink(old_wal);

    LilaAsiWal *wal = lila_asi_wal_open(wal_dir, "sess_crash", key_hash);
    CHECK(wal != NULL, "wal_open failed");

    LilaAsiSession *s_live = lila_asi_session_create(model, 256, 2, err, sizeof(err));
    CHECK(s_live != NULL, "s_live create failed");
    uint64_t rng_live = 0xDEADBEEFCAFEBABEULL;
    CHECK(lila_asi_eval_batch(s_live, prompt, P, 0, logits_main) == 0, "wal prefill failed");

    uint32_t wal_cp = 0;
    CHECK(lila_asi_wal_checkpoint(wal, s_live, P, rng_live, "wal_root", &wal_cp) == 0,
          "wal_checkpoint failed");

    /* Generate 4 sampled tail tokens and durably append to WAL */
    uint32_t pos = P;
    int32_t next_tok = lila_asi_sample(logits_main, V, 0.7f, 40, 0.95f, &rng_live);
    for (int i = 0; i < 4; ++i)
    {
        CHECK(lila_asi_eval_token(s_live, next_tok, pos, logits_main) == 0, "wal tail eval failed");
        int32_t emitted = next_tok;
        next_tok = lila_asi_sample(logits_main, V, 0.7f, 40, 0.95f, &rng_live);
        CHECK(lila_asi_wal_append_tokens(wal, wal_cp, &emitted, 1, rng_live) == 0,
              "wal_append_tokens failed");
        pos++;
    }
    /* Note: rng_live is now the exact state AFTER sampling next_tok at pos-1.
       Wait: on resume, wal_resume replays the 4 emitted tokens and produces logits_disk
       at pos-1, so we should save rng BEFORE sampling next_tok OR sample from logits_disk!
       Let's test the clean pattern: log (emitted_tok, rng_after_sampling_emitted_tok),
       so after replaying emitted_toks, we sample next_tok using the restored rng! */
    /* Actually let's record the exact rng right before sampling the 5th token: */
    /* We already sampled next_tok above; let's instead continue 6 steps from the
       exact post-crash state by saving a clean WAL record with rng_before_next. */
    lila_asi_wal_close(wal);
    lila_asi_session_free(s_live);

    /* Clean WAL test with exact pre-sample rng semantics */
    unlink(old_wal);
    wal = lila_asi_wal_open(wal_dir, "sess_crash", key_hash);
    s_live = lila_asi_session_create(model, 256, 2, err, sizeof(err));
    rng_live = 0xDEADBEEFCAFEBABEULL;
    CHECK(lila_asi_eval_batch(s_live, prompt, P, 0, logits_main) == 0, "wal prefill 2 failed");
    CHECK(lila_asi_wal_checkpoint(wal, s_live, P, rng_live, "wal_root", &wal_cp) == 0,
          "wal_checkpoint 2 failed");

    pos = P;
    for (int i = 0; i < 4; ++i)
    {
        int32_t tok = lila_asi_sample(logits_main, V, 0.7f, 40, 0.95f, &rng_live);
        CHECK(lila_asi_eval_token(s_live, tok, pos, logits_main) == 0, "wal tail eval 2 failed");
        CHECK(lila_asi_wal_append_tokens(wal, wal_cp, &tok, 1, rng_live) == 0,
              "wal_append_tokens 2 failed");
        pos++;
    }

    /* Simulate abrupt crash mid-write: append torn corrupt line to WAL */
    {
        FILE *fcrash = fopen(old_wal, "a");
        CHECK(fcrash != NULL, "open wal for torn write failed");
        fputs("deadbeef|T|999|1|partial_torn_record", fcrash);
        fclose(fcrash);
    }

    /* Continue uninterrupted reference session for 6 more tokens */
    int32_t ref_post_crash[6];
    for (int i = 0; i < 6; ++i)
    {
        ref_post_crash[i] = lila_asi_sample(logits_main, V, 0.7f, 40, 0.95f, &rng_live);
        CHECK(lila_asi_eval_token(s_live, ref_post_crash[i], pos + (uint32_t)i, logits_main) == 0,
              "ref post crash eval failed");
    }
    uint64_t ref_final_rng = rng_live;
    lila_asi_wal_close(wal);
    lila_asi_session_free(s_live);

    /* Recover into a brand-new session from WAL */
    LilaAsiWal *wal_rec = lila_asi_wal_open(wal_dir, "sess_crash", key_hash);
    LilaAsiSession *s_rec = lila_asi_session_create(model, 256, 2, err, sizeof(err));
    CHECK(wal_rec && s_rec, "wal_rec/s_rec create failed");

    AsiWalResumeInfo rinfo;
    CHECK(lila_asi_wal_resume(wal_rec, s_rec, logits_disk, &rinfo) == 0, "wal_resume failed");
    CHECK(rinfo.checkpoint_n_tokens == P && rinfo.replayed_tail_tokens == 4 &&
          rinfo.total_n_tokens == P + 4 && rinfo.corrupt_tail_records_ignored == 1,
          "wal_resume info mismatch");

    uint64_t rng_rec = rinfo.rng_state;
    for (int i = 0; i < 6; ++i)
    {
        int32_t tok = lila_asi_sample(logits_disk, V, 0.7f, 40, 0.95f, &rng_rec);
        CHECK(tok == ref_post_crash[i], "WAL resumed token diverged from uninterrupted run!");
        CHECK(lila_asi_eval_token(s_rec, tok, rinfo.total_n_tokens + (uint32_t)i, logits_disk) == 0,
              "rec post crash eval failed");
    }
    CHECK(rng_rec == ref_final_rng, "WAL resumed final rng_state mismatch!");
    lila_asi_wal_close(wal_rec);
    lila_asi_session_free(s_rec);
    printf("  PASS: WAL crash recovery bit-identical (6/6 post-crash tokens + exact rng_state, 1 torn record ignored)\n");

    printf("=== [Test 6] Bit-Exact Rewind & lila_asi_sample_ex Parity on Real Qwen3.5-0.8B ===\n");
    CHECK(lila_asi_cp_restore(s_main, cp_root, &rest_n, &rest_rng) == 0, "restore cp_root for rewind test failed");
    CHECK(rest_n == P && rest_rng == 0xCAFEBABE12345678ULL, "rewind restore metadata mismatch");
    LilaAsiSession *s_fresh = lila_asi_session_create(model, 256, 2, err, sizeof(err));
    CHECK(s_fresh != NULL, "s_fresh create failed");
    CHECK(lila_asi_eval_batch(s_fresh, prompt, P, 0, logits_clean) == 0, "prefill s_fresh failed");
    uint64_t rng_main_rw = 0x1122334455667788ULL;
    uint64_t rng_fresh_rw = rng_main_rw;
    int32_t atok_main = branch_b_tokens[0];
    int32_t atok_fresh = branch_b_tokens[0];
    for (uint32_t i = 0; i < 5; ++i)
    {
        CHECK(lila_asi_eval_token(s_main, atok_main, P + i, logits_main) == 0, "rewind eval main failed");
        CHECK(lila_asi_eval_token(s_fresh, atok_fresh, P + i, logits_clean) == 0, "rewind eval fresh failed");
        CHECK(memcmp(logits_main, logits_clean, (size_t)V * sizeof(float)) == 0,
              "rewound run logits differ from fresh run!");
        AsiSampleStats ast;
        uint64_t rng_ref = rng_main_rw;
        atok_main = lila_asi_sample_ex(logits_main, V, 0.7f, 40, 0.95f, &rng_main_rw, &ast);
        int32_t ref_tok = lila_asi_sample(logits_clean, V, 0.7f, 40, 0.95f, &rng_fresh_rw);
        CHECK(atok_main == ref_tok && rng_main_rw == rng_fresh_rw && ast.token_id == atok_main,
              "lila_asi_sample_ex diverged from lila_asi_sample on real model logits");
        CHECK(isfinite(ast.margin) && isfinite(ast.entropy) && ast.entropy >= 0.0f && rng_ref != rng_main_rw,
              "invalid confidence stats from lila_asi_sample_ex");
        atok_fresh = ref_tok;
    }
    lila_asi_session_free(s_fresh);
    printf("  PASS: Bit-for-bit identical logits after rewind (5/5 steps memcmp==0) + sample_ex exact parity\n");

    free(logits_main);
    free(logits_clean);
    free(logits_disk);
    lila_asi_session_free(s_main);
    lila_asi_session_free(s_clean);
    lila_asi_close(model);

    printf("\nALL E06 STATE-CENTRIC C11 TESTS PASSED!\n");
    return 0;
}
