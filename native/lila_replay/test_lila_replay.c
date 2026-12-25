/*
 * test_lila_replay.c — real trajectory replay / observer tests
 *
 * Builds real harness traces and a real hash-chained ledger on disk through
 * the production writers, then runs replay/observer analysis over the files.
 */
#include "lila_replay.h"
#include "../lila_harness/lila_ledger.h"
#include "../lila_runtime/rt_sha256.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; printf("FAIL line %d: %s\n", __LINE__, msg); } \
} while (0)

static uint64_t fake_now = 1797730000000ULL;

int main(void) {
    char tmpl[] = "/tmp/lila_replay_test_XXXXXX";
    char *dir = mkdtemp(tmpl);
    if (!dir) { printf("mkdtemp failed\n"); return 1; }
    char lpath[512], tpath[512], kpath[512], jbuf[8192];
    snprintf(lpath, sizeof(lpath), "%s/ledger.jsonl", dir);
    snprintf(tpath, sizeof(tpath), "%s/traces.jsonl", dir);
    snprintf(kpath, sizeof(kpath), "%s/blue_knight.jsonl", dir);

    /* Write a real ledger chain via the production writer. */
    LilaLedger led;
    lila_ledger_init(&led);
    lila_ledger_append_file(&led, lpath, "run-1", 1, "file_write", "verified", "readback", "read-back content verified", fake_now);
    lila_ledger_append_file(&led, lpath, "run-1", 2, "bash", "unverified", "harness", "exit code is a fact, not proof", fake_now + 1);
    lila_ledger_append_file(&led, lpath, "run-1", 3, "device_act", "contradicted", "frame", "screen_unchanged", fake_now + 2);
    lila_ledger_append_file(&led, lpath, "run-2", 1, "file_write", "verified", "readback", "read-back content verified", fake_now + 3);
    lila_ledger_append_file(&led, lpath, "run-2", 2, "file_write", "verified", "readback", "read-back content verified", fake_now + 4);
    lila_ledger_append_file(&led, lpath, "run-2", 3, "bash", "unverified", "harness", "exit code is a fact, not proof", fake_now + 5);

    /* Verify via engine loader (resume across restart). */
    LilaLedger loaded;
    int bad = 0;
    CHECK(lila_ledger_load_file(&loaded, lpath, &bad) == 0 && loaded.count == 6,
          "ledger loader resumes persisted chain with 6 entries");
    CHECK(lila_ledger_verify_chain(&loaded) == 0, "reloaded ledger chain verifies");
    CHECK(loaded.entries[2].seq == 3 && strcmp(loaded.entries[2].run_id, "run-1") == 0 &&
          strcmp(loaded.entries[2].verdict, "contradicted") == 0, "reloaded entry fields intact");
    /* Appending after reload continues the chain with unchanged head hash. */
    char head_before[LILA_LEDGER_HASH_CAP];
    snprintf(head_before, sizeof(head_before), "%s", loaded.head_hash);
    uint64_t nseq = lila_ledger_append_file(&loaded, lpath, "run-3", 1, "file_read", "verified", "observation", "direct tool observation", fake_now + 6);
    CHECK(nseq == 7, "append after reload continues sequence");
    CHECK(lila_ledger_load_file(&loaded, lpath, &bad) == 0 && loaded.count == 7,
          "chain still verifies after post-reload append");
    CHECK(lila_ledger_verify_file(lpath, &bad) == 0 && bad == 0, "verify_file reports intact chain");

    /* Write real trace lines matching the harness trace format. */
    FILE *tf = fopen(tpath, "wb");
    fprintf(tf, "{\"run_id\":\"run-1\",\"seq\":1,\"ts_ms\":%llu,\"tool\":\"file_read\",\"status\":\"ok\",\"verified\":true,\"exit_code\":0,\"duration_ms\":2}\n", (unsigned long long)fake_now);
    fprintf(tf, "{\"run_id\":\"run-1\",\"seq\":2,\"ts_ms\":%llu,\"tool\":\"bash\",\"status\":\"ok\",\"verified\":false,\"exit_code\":0,\"duration_ms\":45}\n", (unsigned long long)fake_now + 10);
    fprintf(tf, "{\"run_id\":\"run-1\",\"seq\":3,\"ts_ms\":%llu,\"tool\":\"bash\",\"status\":\"error\",\"verified\":false,\"exit_code\":1,\"duration_ms\":12}\n", (unsigned long long)fake_now + 20);
    fprintf(tf, "{\"run_id\":\"run-2\",\"seq\":4,\"ts_ms\":%llu,\"tool\":\"web_fetch\",\"status\":\"denied\",\"verified\":false,\"exit_code\":-1,\"duration_ms\":0}\n", (unsigned long long)fake_now + 30);
    fprintf(tf, "{\"run_id\":\"run-2\",\"seq\":5,\"ts_ms\":%llu,\"tool\":\"file_write\",\"status\":\"ok\",\"verified\":true,\"exit_code\":0,\"duration_ms\":3}\n", (unsigned long long)fake_now + 40);
    fprintf(tf, "{\"run_id\":\"run-2\",\"seq\":6,\"ts_ms\":%llu,\"tool\":\"host_open\",\"status\":\"approval_pending\",\"verified\":false,\"exit_code\":0,\"duration_ms\":0}\n", (unsigned long long)fake_now + 50);
    fclose(tf);

    /* Real 6-clock records. */
    FILE *kf = fopen(kpath, "wb");
    fprintf(kf, "{\"seq\":1,\"action\":\"turn_infer\",\"observe_ms\":0.00,\"transport_ms\":0.00,\"infer_ms\":220.00,\"dispatch_ms\":0.00,\"app_resp_ms\":0.00,\"feedback_ms\":0.00,\"ok\":true}\n");
    fprintf(kf, "{\"seq\":2,\"action\":\"turn_infer\",\"observe_ms\":0.00,\"transport_ms\":0.00,\"infer_ms\":900.00,\"dispatch_ms\":0.00,\"app_resp_ms\":0.00,\"feedback_ms\":0.00,\"ok\":false}\n");
    fclose(kf);

    LilaReplaySummary s;
    CHECK(lila_replay_analyze(dir, &s) == 0, "replay analyze succeeds over real files");
    CHECK(s.ledger_entries == 7 && s.ledger_chain_ok == 1 && s.ledger_bad_seq == 0,
          "observer sees intact 7-entry ledger chain");
    CHECK(s.ledger_by_verdict_verified == 4 && s.ledger_by_verdict_unverified == 2 &&
          s.ledger_by_verdict_contradicted == 1, "observer counts ledger verdicts");
    CHECK(s.trace_entries == 6 && s.trace_ok == 3 && s.trace_error == 1 &&
          s.trace_denied == 1 && s.trace_approval_pending == 1, "observer counts trace outcomes");
    CHECK(s.trace_verified == 2, "observer counts verified traces");
    CHECK(s.clocks_entries == 2 && s.clocks_failed == 1, "observer counts clock failures");
    CHECK(s.runs_seen == 2, "observer sees both runs");
    CHECK(strcmp(s.top_tool, "bash") == 0 && s.top_tool_failures >= 3,
          "top failure tool is bash (ledger unverified + trace unverified/error)");
    CHECK(strstr(s.top_component, "tool.bash") != NULL, "top cluster maps to tool.bash component");
    CHECK(strstr(s.top_evidence, "ledger:") != NULL && strstr(s.top_evidence, "trace:") != NULL,
          "cluster evidence cites ledger and trace ids");
    CHECK(lila_replay_summary_json(dir, jbuf, sizeof(jbuf)) > 0 &&
          strstr(jbuf, "\"chain_ok\":true") && strstr(jbuf, "\"top_component\":\"tool.bash\""),
          "replay summary JSON");
    CHECK(lila_replay_classify_trace_line("{\"tool\":\"file_read\",\"status\":\"ok\",\"verified\":true}", NULL, 0, NULL, 0, NULL) == 0,
          "verified observation classifies as verified evidence");
    CHECK(lila_replay_classify_trace_line("{\"tool\":\"bash\",\"status\":\"ok\",\"verified\":false}", NULL, 0, NULL, 0, NULL) == 1,
          "ok-but-unverified trace classifies as not-proof");
    CHECK(lila_replay_classify_trace_line("{\"tool\":\"bash\",\"status\":\"error\",\"verified\":false}", NULL, 0, NULL, 0, NULL) == 2,
          "error trace classifies as failure");
    CHECK(lila_replay_classify_trace_line("not json", NULL, 0, NULL, 0, NULL) == -1,
          "malformed trace line rejected");

    /* Tamper a ledger line and confirm the observer reports the bad sequence. */
    FILE *lf = fopen(lpath, "rb");
    char *all = (char *)calloc(1, 65536);
    size_t n = fread(all, 1, 65535, lf);
    fclose(lf);
    all[n] = '\0';
    char *hit = strstr(all, "\"evidence\":\"screen_unchanged\"");
    if (hit) memcpy(hit, "\"evidence\":\"screen_CHANGED__\"", 24);
    lf = fopen(lpath, "wb");
    fwrite(all, 1, strlen(all), lf);
    fclose(lf);
    free(all);
    CHECK(lila_ledger_verify_file(lpath, &bad) != 0 && bad == 3, "tampered ledger detected at seq 3");
    LilaReplaySummary s2;
    CHECK(lila_replay_analyze(dir, &s2) == 0 && s2.ledger_chain_ok == 0 && s2.ledger_bad_seq > 0,
          "observer flags tampered ledger");

    /* Empty/missing files are handled cleanly. */
    char empty_dir[] = "/tmp/lila_replay_empty_XXXXXX";
    char *edir = mkdtemp(empty_dir);
    if (edir) {
        LilaReplaySummary s3;
        CHECK(lila_replay_analyze(edir, &s3) == 0 && s3.ledger_entries == 0 &&
              s3.trace_entries == 0 && s3.ledger_chain_ok == 1,
              "missing run files produce an empty healthy summary");
    }

    /* Continuous regression monitor check. */
    {
        char rdir_buf[] = "/tmp/lila_replay_reg_XXXXXX";
        char *rdir = mkdtemp(rdir_buf);
        if (rdir) {
            char tpath[512];
            snprintf(tpath, sizeof(tpath), "%s/traces.jsonl", rdir);
            FILE *tf = fopen(tpath, "wb");
            if (tf) {
                for (int i = 0; i < 6; ++i)
                    fprintf(tf, "{\"seq\":%d,\"tool\":\"file_read\",\"status\":\"ok\"}\n", i + 1);
                for (int i = 0; i < 5; ++i)
                    fprintf(tf, "{\"seq\":%d,\"tool\":\"file_read\",\"status\":\"error\"}\n", i + 7);
                fclose(tf);
            }
            LilaRegressionReport rr;
            char rjs[512] = {0};
            CHECK(lila_replay_regression_check(rdir, 5, 0.15, &rr) == 0 &&
                  rr.baseline_total == 6 && rr.baseline_failed == 0 &&
                  rr.recent_total == 5 && rr.recent_failed == 5 &&
                  rr.regression_detected == 1,
                  "regression monitor detects failure-rate spike");
            CHECK(lila_replay_regression_json(rdir, 5, 0.15, rjs, sizeof(rjs)) > 0 &&
                  strstr(rjs, "\"regression_detected\":true") != NULL,
                  "regression monitor JSON serializes alert");
        }
    }

    printf("\n=== lila_replay tests: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
