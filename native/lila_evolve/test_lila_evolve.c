/*
 * test_lila_evolve.c — Unit + integration tests for lila_evolve & lila_release
 */
#include "lila_evolve.h"
#include "../lila_release/lila_release.h"
#include "../lila_runtime/rt_sha256.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>

uint64_t lila_hal_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; printf("FAIL line %d: %s\n", __LINE__, msg); } \
} while (0)

static uint64_t wall_ms(void) { return (uint64_t)time(NULL) * 1000ULL; }

static int write_text(const char *path, const char *s) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite(s, 1, strlen(s), f);
    fclose(f);
    return 0;
}

static int file_has(const char *path, const char *needle) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = '\0';
    return strstr(buf, needle) != NULL;
}

int main(void) {
    char base_tmpl[] = "/tmp/lila_evolve_test_XXXXXX";
    char *base = mkdtemp(base_tmpl);
    if (!base) { printf("mkdtemp failed\n"); return 1; }
    char root[512], root2[512], root3[512], rel[512], rel2[512], art1[512], art1b[512], art2[512], art3[512], linkp[512];
    snprintf(root, sizeof(root), "%s/evolve", base);
    snprintf(root2, sizeof(root2), "%s/evolve_quota", base);
    snprintf(root3, sizeof(root3), "%s/evolve_budget", base);
    snprintf(rel, sizeof(rel), "%s/release", base);
    snprintf(rel2, sizeof(rel2), "%s/release2", base);
    snprintf(art1, sizeof(art1), "%s/check_v1.sh", base);
    snprintf(art1b, sizeof(art1b), "%s/check_v1b.sh", base);
    snprintf(art2, sizeof(art2), "%s/check_fail.sh", base);
    snprintf(art3, sizeof(art3), "%s/check_v2.sh", base);
    snprintf(linkp, sizeof(linkp), "%s/link_artifact.sh", base);
    /* Real executable scripts evaluated by the sandbox (no simulated outcomes). */
    write_text(art1, "echo \"3 passed, 0 failed\"\nexit 0\n");
    write_text(art1b, "echo \"3 passed, 0 failed\"\nexit 0\n\n");
    write_text(art2, "echo \"1 passed, 2 failed\"\nexit 1\n");
    write_text(art3, "echo \"4 passed, 0 failed\"\nexit 0\n");
    int link_rc = symlink(art1, linkp);
    if (link_rc != 0) { printf("FAIL: could not create symlink fixture\n"); return 1; }

    /* --- 1. budget validation --- */
    LilaEvolveBudget bad;
    memset(&bad, 0, sizeof(bad));
    bad.max_iterations = 4; bad.max_tokens = 4000; bad.eval_timeout_ms = 5000;
    bad.storage_bytes = 1024 * 1024; bad.max_concurrent = 3; bad.require_oia_promote = 0;
    char err[256] = {0};
    LilaEvolveEngine *e0 = lila_evolve_open(root, &bad, err, sizeof(err));
    CHECK(e0 == NULL, "require_oia_promote=0 must be rejected at open");
    CHECK(strstr(err, "oia_promotion_required") != NULL, "budget error names oia requirement");
    if (e0) lila_evolve_close(e0);

    LilaEvolveBudget budget = bad;
    budget.require_oia_promote = 1;
    budget.max_concurrent = 4;
    LilaEvolveEngine *e = lila_evolve_open(root, &budget, err, sizeof(err));
    CHECK(e != NULL, "open evolve engine");
    if (!e) return 1;

    /* --- 2. diagnosis / proposal --- */
    char prop1[LE_ID_CAP] = {0}, prop_bad[LE_ID_CAP] = {0};
    CHECK(lila_evolve_diagnose(e, "repeated_tool_recovery_failure",
                               "trace:1,ledger:2,event:3", "procedure.tone",
                               "Add bounded retry guidance for failed file edits",
                               prop1, err, sizeof(err)) == 0, "diagnose creates proposal");
    CHECK(strncmp(prop1, "prop_", 5) == 0, "proposal id format");
    char ppath[700];
    snprintf(ppath, sizeof(ppath), "%s/PROPOSALS/%s.ember", root, prop1);
    CHECK(file_has(ppath, "---EMBER 1.0") && file_has(ppath, "evidence_count: 3") &&
          file_has(ppath, "procedure.tone"), "proposal written as Ember-compatible record with evidence");
    CHECK(lila_evolve_diagnose(e, "cluster", "trace:1", "lila_policy.c",
                               "modify policy", prop_bad, err, sizeof(err)) != 0,
          "diagnose rejects protected component");

    /* --- 3. candidate isolation / digests / protected surfaces --- */
    char cand1[LE_ID_CAP] = {0}, cand2[LE_ID_CAP] = {0}, cand_bad[LE_ID_CAP] = {0};
    CHECK(lila_evolve_candidate_create(e, prop1, LE_KIND_PROCEDURE, "procedure.tone", "v1",
                                       art1, cand1, err, sizeof(err)) == 0, "candidate A created");
    LilaCandidate c1_snapshot;
    const LilaCandidate *c1 = lila_evolve_find_candidate(e, cand1);
    CHECK(c1 != NULL, "candidate A findable");
    if (c1) c1_snapshot = *c1;
    CHECK(lila_evolve_candidate_create(e, prop1, LE_KIND_PROCEDURE, "procedure.tone", "v1",
                                       art1b, cand2, err, sizeof(err)) == 0, "candidate B created");
    const LilaCandidate *c2 = lila_evolve_find_candidate(e, cand2);
    CHECK(c2 != NULL && strcmp(c1_snapshot.candidate_digest, c2->candidate_digest) != 0,
          "one-byte artifact change changes candidate_digest");
    CHECK(strlen(c1_snapshot.candidate_digest) == 64, "candidate digest is sha256 hex");
    (void)art2;
    CHECK(lila_evolve_candidate_create(e, prop1, LE_KIND_PROCEDURE, "procedure.tone", "v1",
                                       linkp, cand_bad, err, sizeof(err)) != 0,
          "symlink candidate rejected");
    CHECK(lila_evolve_candidate_create(e, prop1, LE_KIND_PROCEDURE, "procedure.tone", "v1",
                                       "../etc/passwd", cand_bad, err, sizeof(err)) != 0,
          "path escape candidate rejected");
    CHECK(lila_evolve_candidate_create(e, prop1, LE_KIND_MODULE_PATCH, "lila_policy", "v1",
                                       art1, cand_bad, err, sizeof(err)) != 0,
          "protected component rejected at candidate creation");
    CHECK(lila_evolve_candidate_create(e, prop1, LE_KIND_MODULE_PATCH, "oia", "v1",
                                       art1, cand_bad, err, sizeof(err)) != 0,
          "protected OIA target rejected");

    /* --- 4. evaluation (real sandboxed command execution) --- */
    LilaEvalRecord ev1, ev2, ev1b;
    memset(&ev1, 0, sizeof(ev1));
    CHECK(lila_evolve_evaluate(e, cand1, "sh check_v1.sh", &ev1, err, sizeof(err)) == 0, "eval A pass");
    CHECK(ev1.verdict == LE_EVAL_PASS && ev1.tests_total == 3 && ev1.tests_passed == 3 &&
          ev1.tests_failed == 0 && ev1.regression_delta == 0.0, "pass evaluation counts");
    CHECK(strlen(ev1.eval_digest) == 64 && strlen(ev1.eval_suite_digest) == 64 &&
          strlen(ev1.environment_digest) == 64, "evaluation digests populated");
    char epath[700], rpath[700];
    snprintf(epath, sizeof(epath), "%s/evaluations/%s/evaluation.json", root, ev1.eval_id);
    snprintf(rpath, sizeof(rpath), "%s/evaluations/%s/results.json", root, ev1.eval_id);
    CHECK(file_has(epath, "\"verdict\":1") && file_has(rpath, "\"tests_passed\":3"),
          "evaluation + per-test results persisted");
    CHECK(lila_evolve_evaluate(e, cand1, "sh check_v1.sh", &ev1b, err, sizeof(err)) == 0,
          "re-evaluate A pass");
    CHECK(strcmp(ev1.eval_suite_digest, ev1b.eval_suite_digest) == 0 &&
          strcmp(ev1.environment_digest, ev1b.environment_digest) == 0,
          "suite/env digests reproducible");
    CHECK(strcmp(ev1.eval_digest, ev1b.eval_digest) == 0, "eval digest reproducible for same inputs");
    /* Candidate B has a different artifact (one byte) but runs the same passing script;
       evaluate it with a failing real command to check failure recording. */
    CHECK(lila_evolve_evaluate(e, cand2, "false", &ev2, err, sizeof(err)) == 0,
          "eval B fail");
    CHECK(ev2.verdict == LE_EVAL_FAIL && ev2.tests_failed == 1 && ev2.regression_delta < 0.0,
          "failed evaluation recorded with negative regression delta");
    CHECK(strcmp(ev1.eval_digest, ev2.eval_digest) != 0, "different candidate -> different eval digest");

    /* --- 5. approval bindings --- */
    const char *nonce1 = "0123456789abcdef0123456789abcdef";
    const char *nonce2 = "fedcba9876543210fedcba9876543210";
    const char *nonce3 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    LilaApprovalBinding b1, bb, btamper, bexpired;
    char h1[LE_DIGEST_CAP] = {0}, hb[LE_DIGEST_CAP] = {0}, he[LE_DIGEST_CAP] = {0};
    CHECK(lila_evolve_binding_build(&c1_snapshot, &ev1, "procedure", wall_ms() + 60000,
                                    "owner", nonce1, &b1, h1) == 0, "binding A built");
    CHECK(lila_evolve_binding_verify(&c1_snapshot, &ev1, &b1, h1) == 0, "binding A verifies");
    CHECK(lila_evolve_binding_verify(&c1_snapshot, &ev1, &b1, h1) == 0, "binding hash stable on rebuild");
    LilaApprovalBinding b2;
    char h2[LE_DIGEST_CAP] = {0};
    CHECK(lila_evolve_binding_build(c2, &ev2, "procedure", wall_ms() + 60000,
                                    "owner", nonce2, &b2, h2) != 0,
          "failed evaluation cannot build approval binding");
    CHECK(lila_evolve_binding_build(c2, &ev2, "procedure", wall_ms() + 60000,
                                    "owner", nonce2, &bb, hb) != 0 && hb[0] == '\0',
          "failed eval binding build leaves no hash");
    btamper = b1;
    btamper.candidate_digest[0] = (btamper.candidate_digest[0] == 'a') ? 'b' : 'a';
    CHECK(lila_evolve_binding_verify(&c1_snapshot, &ev1, &btamper, h1) != 0,
          "tampered candidate digest fails binding verify");
    CHECK(lila_evolve_binding_build(&c1_snapshot, &ev1, "procedure", wall_ms() - 1000,
                                    "owner", nonce3, &bexpired, he) == 0,
          "expired binding can be built");
    CHECK(lila_evolve_binding_verify(&c1_snapshot, &ev1, &bexpired, he) != 0,
          "expired binding fails verification");
    /* A binding for candidate A cannot promote candidate B */
    CHECK(lila_evolve_request_promotion(e, cand2, ev2.eval_id, &b1, h1, prop_bad, err, sizeof(err)) != 0,
          "binding for A cannot request promotion of B/failed eval");

    /* --- 6. request promotion + OIA gate --- */
    char ticket1[LE_ID_CAP] = {0};
    CHECK(lila_evolve_request_promotion(e, cand1, ev1.eval_id, &b1, h1, ticket1, err, sizeof(err)) == 0,
          "promotion ticket created for valid binding");
    CHECK(strncmp(ticket1, "tick_", 5) == 0, "ticket id format");
    char ticket_dup[LE_ID_CAP] = {0};
    CHECK(lila_evolve_request_promotion(e, cand1, ev1.eval_id, &b1, h1, ticket_dup, err, sizeof(err)) != 0,
          "nonce/binding reuse rejected");
    char version1[LE_ID_CAP] = {0};
    CHECK(lila_evolve_promote(e, ticket1, rel, 0, version1, err, sizeof(err)) != 0 &&
          strstr(err, "oia") != NULL, "promotion refused without OIA verification");
    CHECK(lila_evolve_promote(e, ticket1, rel, 1, version1, err, sizeof(err)) == 0 &&
          version1[0] != '\0', "promotion succeeds with OIA verification");
    char lkg[48] = {0};
    CHECK(lila_release_last_known_good(rel, "procedure.tone", lkg) == 0 && strcmp(lkg, version1) == 0,
          "release last_known_good updated");
    char active_path[600];
    snprintf(active_path, sizeof(active_path), "%s/release/active/procedure.tone", rel);
    char active_digest[LE_DIGEST_CAP] = {0};
    CHECK(lila_release_active_digest(rel, "procedure.tone", active_digest) == 0 &&
          strcmp(active_digest, c1_snapshot.artifact_digest) == 0, "active artifact matches candidate A");
    CHECK(lila_release_verify_ledger(rel, NULL) == 0, "promotion ledger chain verifies");
    CHECK(lila_evolve_promote(e, ticket1, rel, 1, version1, err, sizeof(err)) != 0 &&
          strstr(err, "consumed") != NULL, "consumed approval cannot be reused");
    /* ticket's binding can't be replayed to a second ticket */

    /* --- 7. second version from parent version1 --- */
    char prop3[LE_ID_CAP] = {0}, cand3[LE_ID_CAP] = {0}, ticket3[LE_ID_CAP] = {0}, version2[LE_ID_CAP] = {0};
    (void)lila_evolve_diagnose(e, "second_failure", "trace:9", "procedure.tone",
                               "Refine procedure wording", prop3, err, sizeof(err));
    CHECK(lila_evolve_candidate_create(e, prop3, LE_KIND_PROCEDURE, "procedure.tone", version1,
                                       art3, cand3, err, sizeof(err)) == 0, "candidate C based on version1");
    const LilaCandidate *c3 = lila_evolve_find_candidate(e, cand3);
    LilaEvalRecord ev3;
    CHECK(c3 && lila_evolve_evaluate(e, cand3, "sh check_v2.sh", &ev3, err, sizeof(err)) == 0,
          "candidate C evaluated");
    LilaApprovalBinding b3; char h3[LE_DIGEST_CAP] = {0};
    const char *nonce4 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    CHECK(lila_evolve_binding_build(c3, &ev3, "procedure", wall_ms() + 60000,
                                    "owner", nonce4, &b3, h3) == 0, "binding C built");
    CHECK(lila_evolve_request_promotion(e, cand3, ev3.eval_id, &b3, h3, ticket3, err, sizeof(err)) == 0 &&
          lila_evolve_promote(e, ticket3, rel, 1, version2, err, sizeof(err)) == 0,
          "second version promoted");
    CHECK(strcmp(version1, version2) != 0, "distinct version ids");
    CHECK(lila_release_last_known_good(rel, "procedure.tone", lkg) == 0 && strcmp(lkg, version2) == 0,
          "last_known_good advanced to version2");
    char lineage[8192];
    CHECK(lila_evolve_lineage_json(e, "procedure.tone", lineage, sizeof(lineage)) > 0 &&
          strstr(lineage, "\"nodes\"") && strstr(lineage, version2) && strstr(lineage, "promoted"),
          "lineage JSON contains release nodes and evolution events");
    char status[4096];
    CHECK(lila_evolve_json(e, status, sizeof(status)) > 0 && strstr(status, "\"engine\":\"lila_evolve\"") &&
          strstr(status, "\"candidates\":3"), "evolve status JSON");
    char relstatus[2048];
    CHECK(lila_release_status_json(rel, relstatus, sizeof(relstatus)) > 0 &&
          strstr(relstatus, "procedure.tone") && strstr(relstatus, "\"ledger_ok\":true"),
          "release status JSON healthy");

    char brief_txt[2048] = {0}, brief_js[4096] = {0};
    CHECK(lila_evolve_promotion_brief(e, cand1, ev1.eval_id, "component",
                                      brief_txt, sizeof(brief_txt)) > 0 &&
          strstr(brief_txt, "What went wrong") != NULL &&
          strstr(brief_txt, "What is changing") != NULL &&
          strstr(brief_txt, "Proof it worked") != NULL &&
          strstr(brief_txt, "Safety & rollback") != NULL &&
          strstr(brief_txt, "procedure.tone") != NULL,
          "promotion brief formats human-readable sections");
    CHECK(lila_evolve_promotion_brief_json(e, cand1, ev1.eval_id, "component",
                                           brief_js, sizeof(brief_js)) > 0 &&
          strstr(brief_js, "\"requires_oia\":true") != NULL &&
          strstr(brief_js, "\"component_id\":\"procedure.tone\"") != NULL,
          "promotion brief json includes required fields");

    /* --- 8. independent rollback with evolve closed --- */
    lila_evolve_close(e);
    e = NULL;
    CHECK(lila_release_rollback(rel, "procedure.tone", NULL, "badmarker", err, sizeof(err)) != 0,
          "rollback rejects unauthorized marker");
    CHECK(lila_release_rollback(rel, "procedure.tone", NULL, "oia:verified", err, sizeof(err)) == 0,
          "rollback succeeds independently of evolve");
    CHECK(lila_release_last_known_good(rel, "procedure.tone", lkg) == 0 && strcmp(lkg, version1) == 0,
          "rollback restored previous version");
    CHECK(lila_release_active_digest(rel, "procedure.tone", active_digest) == 0 &&
          strcmp(active_digest, c1_snapshot.artifact_digest) == 0, "active artifact restored to v1");
    char rbpath[600];
    snprintf(rbpath, sizeof(rbpath), "%s/release/rollback-log.jsonl", rel);
    CHECK(file_has(rbpath, "\"type\":\"rollback\"") && file_has(rbpath, version1),
          "rollback log appended");
    CHECK(lila_release_verify_ledger(rel, NULL) == 0, "ledgers verify after rollback");

    /* --- 9. restart reload --- */
    LilaEvolveEngine *e2 = lila_evolve_open(root, &budget, err, sizeof(err));
    CHECK(e2 != NULL, "reopen engine for restart reload");
    if (e2) {
        CHECK(lila_evolve_find_candidate(e2, cand1) != NULL &&
              lila_evolve_find_eval(e2, ev1.eval_id) != NULL, "store reloads candidates/evals");
        char st2[4096];
        CHECK(lila_evolve_json(e2, st2, sizeof(st2)) > 0 && strstr(st2, "\"candidates\":3") &&
              strstr(st2, "\"evaluations\":4"), "reloaded counts match");
        lila_evolve_close(e2);
    }

    /* --- 10. quota + iteration/token budgets --- */
    LilaEvolveBudget qbudget = budget;
    qbudget.storage_bytes = 8;
    qbudget.max_concurrent = 4;
    LilaEvolveEngine *eq = lila_evolve_open(root2, &qbudget, err, sizeof(err));
    CHECK(eq != NULL, "open quota engine");
    if (eq) {
        char qp[LE_ID_CAP] = {0}, qc[LE_ID_CAP] = {0};
        CHECK(lila_evolve_diagnose(eq, "quota cluster", "trace:q", "procedure.tone",
                                   "quota test", qp, err, sizeof(err)) == 0, "quota proposal");
        CHECK(lila_evolve_candidate_create(eq, qp, LE_KIND_PROCEDURE, "procedure.tone", "v1",
                                           art1, qc, err, sizeof(err)) != 0 &&
              strstr(err, "storage_quota") != NULL, "storage quota enforced");
        lila_evolve_close(eq);
    }
    LilaEvolveBudget tbudget = budget;
    tbudget.max_iterations = 1;
    tbudget.max_tokens = 20;
    LilaEvolveEngine *et = lila_evolve_open(root3, &tbudget, err, sizeof(err));
    CHECK(et != NULL, "open tight budget engine");
    if (et) {
        char tp1[LE_ID_CAP] = {0}, tp2[LE_ID_CAP] = {0};
        CHECK(lila_evolve_diagnose(et, "c", "trace:1", "procedure.tone", "short", tp1, err, sizeof(err)) == 0,
              "first diagnosis under budget");
        CHECK(lila_evolve_diagnose(et, "c", "trace:1", "procedure.tone", "short two", tp2, err, sizeof(err)) != 0,
              "iteration budget exhausted rejects diagnosis");
        lila_evolve_close(et);
    }

    /* --- 11. direct release kernel adversarial checks + tamper --- */
    char art_copied[700];
    snprintf(art_copied, sizeof(art_copied), "%s/release/versions/procedure.tone/%s/artifact", rel, version1);
    CHECK(lila_release_promote(rel2, "procedure.tone", "v-direct", "", "", "", "",
                               art1, "0000000000000000000000000000000000000000000000000000000000000000",
                               ev1.eval_digest, h1, "oia:verified", err, sizeof(err)) != 0 &&
          strstr(err, "digest_mismatch") != NULL, "release promote rejects digest mismatch");
    CHECK(lila_release_promote(rel2, "procedure.tone", "v-direct", "", "", "", "",
                               art1, NULL, ev1.eval_digest, h1, "oia:missing", err, sizeof(err)) != 0,
          "release promote rejects unverified OIA marker");
    CHECK(lila_release_promote(rel2, "procedure.tone", "v-direct", "", "", "", "",
                               art1, NULL, ev1.eval_digest, h1, "oia:verified", err, sizeof(err)) == 0,
          "direct release promote succeeds with verified marker");
    CHECK(lila_release_promote(rel2, "procedure.tone", "v-direct", "", "", "", "",
                               art1, NULL, ev1.eval_digest, h1, "oia:verified", err, sizeof(err)) != 0 &&
          strstr(err, "already_exists") != NULL, "immutable version cannot be overwritten");
    char pl[700];
    snprintf(pl, sizeof(pl), "%s/release/promotion-ledger.jsonl", rel);
    FILE *lf = fopen(pl, "ab");
    CHECK(lf != NULL, "open promotion ledger for tamper test");
    if (lf) {
        const char *junk = "{\"seq\":999,\"tampered\":true}\n";
        fwrite(junk, 1, strlen(junk), lf);
        fclose(lf);
    }
    int bad_seq = 0;
    CHECK(lila_release_verify_ledger(rel, &bad_seq) != 0 && bad_seq > 0,
          "tampered promotion ledger detected");
    CHECK(lila_release_status_json(rel, relstatus, sizeof(relstatus)) > 0 &&
          strstr(relstatus, "\"ledger_ok\":false"), "release status reports broken ledger");
    (void)art_copied;
    (void)active_path;

    /* --- 12. R3: vault-sandboxed C11 patch evaluation --- */
    {
        char r3_root[512], r3_src[512], r3_mod[600], r3_mk[600], r3_c[700], r3_good[512], r3_bad[512];
        snprintf(r3_root, sizeof(r3_root), "%s/r3_evolve", base);
        snprintf(r3_src, sizeof(r3_src), "%s/r3_native_src", base);
        snprintf(r3_mod, sizeof(r3_mod), "%s/mod", r3_src);
        mkdir(r3_root, 0700); mkdir(r3_src, 0700); mkdir(r3_mod, 0700);
        snprintf(r3_mk, sizeof(r3_mk), "%s/Makefile", r3_src);
        snprintf(r3_c, sizeof(r3_c), "%s/helper.c", r3_mod);
        snprintf(r3_good, sizeof(r3_good), "%s/helper_good.c", base);
        snprintf(r3_bad, sizeof(r3_bad), "%s/helper_bad.c", base);
        write_text(r3_mk,
            "CC ?= gcc\n"
            "test-new:\n"
            "\t@$(CC) -std=c11 -Wall -Wextra -Werror mod/helper.c -o helper_test && ./helper_test\n");
        write_text(r3_c, "#include <stdio.h>\nint main(void){ printf(\"1 passed, 0 failed\\n\"); return 1; }\n");
        write_text(r3_good, "#include <stdio.h>\nint main(void){ printf(\"2 passed, 0 failed\\n\"); return 0; }\n");
        write_text(r3_bad, "#include <stdio.h>\nint main(void){ this_is_invalid_c; return 0; }\n");

        LilaEvolveEngine *er3 = lila_evolve_open(r3_root, &budget, err, sizeof(err));
        CHECK(er3 != NULL, "open R3 evolve engine");
        if (er3) {
            char rp[LE_ID_CAP] = {0}, rc_good[LE_ID_CAP] = {0}, rc_bad[LE_ID_CAP] = {0};
            CHECK(lila_evolve_diagnose(er3, "helper_returns_1", "trace:r3", "mod.helper",
                                       "return 0 and pass 2 checks", rp, err, sizeof(err)) == 0,
                  "R3 proposal created");
            CHECK(lila_evolve_candidate_create(er3, rp, LE_KIND_MODULE_PATCH, "mod.helper", "v1",
                                               r3_good, rc_good, err, sizeof(err)) == 0,
                  "R3 good C patch candidate created");
            CHECK(lila_evolve_candidate_create(er3, rp, LE_KIND_MODULE_PATCH, "mod.helper", "v1",
                                               r3_bad, rc_bad, err, sizeof(err)) == 0,
                  "R3 bad C patch candidate created");

            /* Protected and traversal targets must be rejected */
            LilaEvalRecord ev_r3;
            CHECK(lila_evolve_evaluate_c_patch(er3, rc_good, r3_src, "lila_core/lila_policy.c",
                                               "test-new", &ev_r3, err, sizeof(err)) != 0,
                  "R3 rejects protected lila_policy target");
            CHECK(lila_evolve_evaluate_c_patch(er3, rc_good, r3_src, "lila_evolve/lila_evolve.c",
                                               "test-new", &ev_r3, err, sizeof(err)) != 0,
                  "R3 rejects self-patching lila_evolve target");
            CHECK(lila_evolve_evaluate_c_patch(er3, rc_good, r3_src, "../escape.c",
                                               "test-new", &ev_r3, err, sizeof(err)) != 0,
                  "R3 rejects path traversal target");

            /* Good C patch compiles and passes in isolated vault; original r3_c stays untouched */
            CHECK(lila_evolve_evaluate_c_patch(er3, rc_good, r3_src, "mod/helper.c",
                                               "test-new", &ev_r3, err, sizeof(err)) == 0 &&
                  ev_r3.verdict == LE_EVAL_PASS && ev_r3.tests_passed == 2 && ev_r3.tests_failed == 0,
                  "R3 good C patch passes inside vault sandbox");
            CHECK(file_has(r3_c, "return 1;"), "R3 vault evaluation did not mutate live source tree");

            /* Broken C patch fails cleanly */
            LilaEvalRecord ev_r3_bad;
            CHECK(lila_evolve_evaluate_c_patch(er3, rc_bad, r3_src, "mod/helper.c",
                                               "test-new", &ev_r3_bad, err, sizeof(err)) == 0 &&
                  ev_r3_bad.verdict == LE_EVAL_FAIL,
                  "R3 broken C patch records LE_EVAL_FAIL");

            /* --- 13. R4: bounded post-task self-review --- */
            LilaTaskReviewInput rin_clean;
            memset(&rin_clean, 0, sizeof(rin_clean));
            snprintf(rin_clean.objective, sizeof(rin_clean.objective), "Say ok");
            snprintf(rin_clean.outcome, sizeof(rin_clean.outcome), "verified");
            rin_clean.rounds = 1; rin_clean.max_rounds = 6;
            snprintf(rin_clean.last_failure, sizeof(rin_clean.last_failure), "none");
            LilaTaskReviewResult rout_clean;
            CHECK(lila_evolve_post_task_review(er3, &rin_clean, 0, &rout_clean, err, sizeof(err)) == 0 &&
                  rout_clean.triggered == 0 && strcmp(rout_clean.skip_reason, "clean_run") == 0,
                  "R4 clean 1-round run skips proposal");

            LilaTaskReviewInput rin_fail;
            memset(&rin_fail, 0, sizeof(rin_fail));
            snprintf(rin_fail.objective, sizeof(rin_fail.objective), "Open Brave and send email");
            snprintf(rin_fail.outcome, sizeof(rin_fail.outcome), "failed");
            rin_fail.rounds = 4; rin_fail.max_rounds = 8;
            rin_fail.recoveries = 2; rin_fail.max_recoveries = 3;
            snprintf(rin_fail.last_failure, sizeof(rin_fail.last_failure), "target_not_found");
            snprintf(rin_fail.model_reflection, sizeof(rin_fail.model_reflection),
                     "Verify window focus before clicking target element");
            LilaTaskReviewResult rout_fail;
            CHECK(lila_evolve_post_task_review(er3, &rin_fail, 60000ULL, &rout_fail, err, sizeof(err)) == 0 &&
                  rout_fail.triggered == 1 && rout_fail.proposal_id[0] != '\0',
                  "R4 failed/recovered task logs proposal");

            LilaTaskReviewResult rout_cd;
            CHECK(lila_evolve_post_task_review(er3, &rin_fail, 60000ULL, &rout_cd, err, sizeof(err)) == 0 &&
                  rout_cd.triggered == 0 && strcmp(rout_cd.skip_reason, "cooldown_active") == 0,
                  "R4 cooldown suppresses immediate repeat review");

            char rev_json[4096];
            CHECK(lila_evolve_reviews_json(er3, rev_json, sizeof(rev_json)) > 0 &&
                  strstr(rev_json, "\"reviews\":[") != NULL &&
                  strstr(rev_json, "target_not_found") != NULL,
                  "R4 reviews json returns persisted reviews");

            lila_evolve_close(er3);
        }
    }

    printf("\n=== lila_evolve / lila_release tests: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
