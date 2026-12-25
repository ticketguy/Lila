/*
 * harness_eval.c — standalone harness evaluation suite (no daemon, no model)
 *
 * Runs named scenarios over the standalone harness engines: catalog/registry
 * policy gate, capability tokens, verifier ledger chain, and UI frame
 * verification. Emits human output and a JSON summary. Exit 0 iff all pass.
 */
#include "lila_harness/lila_catalog.h"
#include "lila_harness/lila_handlers.h"
#include "lila_harness/lila_registry.h"
#include "lila_harness/lila_tokens.h"
#include "lila_harness/lila_ledger.h"
#include "lila_harness/lila_ui_frame.h"
#include "lila_runtime/rt_sha256.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0, g_fail = 0;

static void check(int cond, const char *scenario, const char *label) {
    if (cond) { g_pass++; printf("  PASS  [%s] %s\n", scenario, label); }
    else { g_fail++; printf("  FAIL  [%s] %s\n", scenario, label); }
}

static int h_echo(const char *args, void *ctx, char *out, size_t cap, int *trunc) {
    (void)ctx; (void)args; (void)trunc;
    snprintf(out, cap, "{\"ok\":true}");
    return 0;
}

static int v_ok(const char *args, const char *res, char *ev, size_t cap) {
    (void)args;
    if (res && strstr(res, "\"ok\":true")) { snprintf(ev, cap, "ok_true"); return 1; }
    snprintf(ev, cap, "missing_ok"); return 0;
}

static int h_long(const char *args, void *ctx, char *out, size_t cap, int *trunc) {
    (void)args; (void)ctx; (void)trunc;
    if (cap < 1600) { if (cap > 1) snprintf(out, cap, "{}"); return 0; }
    memset(out, 'a', 1500);
    out[0] = '{'; out[1] = '"'; out[2] = 'x'; out[3] = '"'; out[4] = ':'; out[5] = '"';
    out[1499] = '"'; out[1500] = '}'; out[1501] = '\0';
    return 0;
}

static const char k_schema[] =
    "{\"type\":\"object\",\"description\":\"Read a file\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}";

int main(int argc, char **argv) {
    int json_only = (argc > 1 && strcmp(argv[1], "--json") == 0);

    /* scenario: catalog + registry policy gate */
    LilaToolRegistry reg;
    lila_registry_init(&reg);
    int n = lila_catalog_register(&reg);
    check(n >= 40 && lila_registry_count(&reg) == n, "catalog", "catalog registers all specs");
    check(lila_registry_find(&reg, "hub_cmd") == NULL && lila_registry_find(&reg, "mcp_call") != NULL &&
          lila_registry_find(&reg, "memory_remember") != NULL, "catalog", "catalog contains new tools and no dead hub_cmd");
    int bad = 0;
    for (int i = 0; i < reg.count; ++i) {
        const LilaToolSpec *s = reg.tools[i];
        if (!s || !s->schema_json || !strstr(s->schema_json, "\"description\":\"") ||
            !strstr(s->schema_json, "\"properties\"")) bad++;
    }
    check(bad == 0, "catalog", "every spec has schema, description, and properties");

    static const LilaToolSpec auto_spec = {
        "eval.read", 1, k_schema, "eval", LILA_EFFECT_READ, LILA_RISK_LOW,
        LILA_POLICY_AUTO, LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 1000, 1024, h_echo, v_ok
    };
    static const LilaToolSpec appr_spec = {
        "eval.write", 1, k_schema, "eval", LILA_EFFECT_WRITE, LILA_RISK_MODERATE,
        LILA_POLICY_APPROVAL, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 1000, 1024, h_echo, v_ok
    };
    static const LilaToolSpec dis_spec = {
        "eval.off", 1, k_schema, "eval", LILA_EFFECT_EXEC, LILA_RISK_HIGH,
        LILA_POLICY_DISABLED, LILA_ISOLATION_NONE, LILA_IDEM_ONCE, 1000, 1024, h_echo, v_ok
    };
    lila_registry_register(&reg, &auto_spec);
    int exp_bad = 0;
    exp_bad += (lila_registry_register(&reg, &appr_spec) != 0);
    exp_bad += (lila_registry_register(&reg, &dis_spec) != 0);
    exp_bad += (lila_registry_register(&reg, &auto_spec) == 0); /* duplicate must fail */
    check(exp_bad == 0, "registry", "registering specs and rejecting duplicate ids");
    char out[2048];
    LilaDispatchResult dr;
    int rc = lila_registry_dispatch(&reg, "no.such.tool", "{}", 0, NULL, out, sizeof(out), &dr);
    check(rc < 0 && strcmp(dr.status, "denied_unknown_tool") == 0, "policy", "unknown tools fail closed");
    rc = lila_registry_dispatch(&reg, "eval.write", "{\"path\":\"x\"}", 0, NULL, out, sizeof(out), &dr);
    check(rc == 1 && strcmp(dr.status, "approval_required") == 0, "policy", "approval-mode tool is blocked without approval");
    rc = lila_registry_dispatch(&reg, "eval.write", "{\"path\":\"x\"}", 1, NULL, out, sizeof(out), &dr);
    check(rc == 0 && strcmp(dr.status, "ok") == 0 && dr.arg_digest[0], "policy", "approved tool runs with SHA-256 digest");
    rc = lila_registry_dispatch(&reg, "eval.off", "{\"path\":\"x\"}", 1, NULL, out, sizeof(out), &dr);
    check(rc < 0 && strcmp(dr.status, "denied_by_policy") == 0, "policy", "disabled tool denied even when approved");
    rc = lila_registry_dispatch(&reg, "eval.read", "{\"path\":7}", 0, NULL, out, sizeof(out), &dr);
    check(rc < 0 && strcmp(dr.status, "invalid_args") == 0, "policy", "schema type mismatch rejected");
    rc = lila_registry_dispatch(&reg, "eval.read", "{\"path\":\"a\"}", 0, NULL, out, sizeof(out), &dr);
    check(rc == 0 && dr.verified == 1 && strstr(dr.evidence, "ok_true"), "verifier", "verifier verdict recorded on success");

    /* scenario: capability tokens */
    LilaTokenStore ts;
    lila_tokens_init(&ts);
    char tid[LILA_TOKEN_ID_CAP] = {0};
    uint64_t now = 1000000;
    check(lila_tokens_issue(&ts, "device_act", "local:click", "owner", 60000, 2, now, tid) == 0 && tid[0],
          "tokens", "issue exact token");
    check(lila_tokens_check_and_consume(&ts, "device_act", "local:click", now + 10) == 1,
          "tokens", "matching token consumed");
    check(lila_tokens_check_and_consume(&ts, "device_act", "local:type", now + 10) == 0,
          "tokens", "wrong target not matched by exact token");
    check(lila_tokens_check_and_consume(&ts, "device_act", "local:click", now + 20) == 1,
          "tokens", "second use allowed by max_uses=2");
    check(lila_tokens_check_and_consume(&ts, "device_act", "local:click", now + 30) == 0,
          "tokens", "third use denied after max_uses");
    lila_tokens_issue(&ts, "host_open", "*", "owner", 1000, 0, now, NULL);
    check(lila_tokens_check_and_consume(&ts, "host_open", "notepad", now + 500) == 1,
          "tokens", "wildcard target token matches");
    check(lila_tokens_check_and_consume(&ts, "host_open", "notepad", now + 2000) == 0,
          "tokens", "expired token denied");
    lila_tokens_issue(&ts, "host_control", "focus:*", "owner", 60000, 0, now, NULL);
    check(lila_tokens_check_and_consume(&ts, "host_control", "focus:Brave", now + 1) == 1,
          "tokens", "prefix target token matches");
    check(lila_tokens_revoke(&ts, "all") >= 1 && lila_tokens_count_active(&ts, now + 1) == 0,
          "tokens", "revoke all is safe on active store");
    lila_tokens_issue(&ts, "device_act", "*", "owner", 60000, 0, now, tid);
    int revoked = lila_tokens_revoke(&ts, tid);
    check(revoked == 1 && lila_tokens_check_and_consume(&ts, "device_act", "local:key", now + 2) == 0,
          "tokens", "revoked token cannot be consumed");
    char tjson[2048];
    lila_tokens_json(&ts, now + 2, tjson, sizeof(tjson));
    check(strstr(tjson, "\"tokens\":[") != NULL, "tokens", "tokens JSON serializes");

    /* scenario: structured Tool ABI + fallback handler + result handle */
    {
        static const LilaToolSpec fb_spec = {
            "eval.fallback", 1,
            "{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}",
            "eval", LILA_EFFECT_READ, LILA_RISK_LOW, LILA_POLICY_AUTO,
            LILA_ISOLATION_NONE, LILA_IDEM_IDEMPOTENT, 1000, 0, NULL, NULL
        };
        int rrc = lila_registry_register(&reg, &fb_spec);
        char fout[8192];
        LilaDispatchResult fdr;
        check(rrc == 0 && lila_registry_find(&reg, "result_read") != NULL &&
              lila_registry_find(&reg, "bash") != NULL, "tool_abi",
              "registry holds result_read and bash specs");
        int frc = lila_registry_dispatch_with(&reg, "eval.fallback", "{\"target\":\"x\"}", 0, h_long, NULL,
                                              fout, sizeof(fout), &fdr);
        check(frc == 0 && strcmp(fdr.status, "ok") == 0 && strlen(fdr.arg_digest) == 64 &&
              fdr.output_len == 1501 && strncmp(fdr.output_handle, "res_", 4) == 0,
              "tool_abi", "fallback handler runs through the registry and records digest + result handle");
        LilaDispatchResult bdr;
        frc = lila_registry_dispatch_with(&reg, "eval.fallback", "{\"target\":7}", 0, h_long, NULL,
                                          fout, sizeof(fout), &bdr);
        check(frc < 0 && strcmp(bdr.status, "invalid_args") == 0 && bdr.rc == -3,
              "tool_abi", "schema type mismatch rejected before the fallback handler runs");
    }

    /* scenario: declared postconditions + default verifier */
    {
        char pc_out[1024], pc_ev[256] = {0};
        LilaDispatchResult pdr;
        int prc = lila_registry_dispatch_with(&reg, "file_read", "{\"target\":\"/tmp/none\"}", 0, h_echo, NULL,
                                              pc_out, sizeof(pc_out), &pdr);
        check(prc == 0 && strcmp(pdr.postcondition, "") != 0 && pdr.verified == 1 &&
              strstr(pdr.evidence, "postcondition_met") != NULL,
              "verification", "direct observation tool is auto-verified by its declared postcondition");
        prc = lila_registry_dispatch_with(&reg, "sandbox_run", "{\"target\":\"true\"}", 0, h_echo, NULL,
                                          pc_out, sizeof(pc_out), &pdr);
        check(prc == 0 && pdr.verified == 0 && strstr(pdr.evidence, "ack_only") != NULL,
              "verification", "exec tool exit 0 is not counted as verified");
        check(lila_registry_default_verify("file_edit", "{}", "{\"ok\":false,\"warning\":\"read-back verification failed\"}", pc_ev, sizeof(pc_ev)) == -1,
              "verification", "read-back mismatch contradicts the postcondition");
        check(lila_registry_postcondition("file_write") != NULL &&
              lila_registry_default_verify("file_write", "{}", "wrote 5 bytes to /x (verified by read-back)", pc_ev, sizeof(pc_ev)) == 1,
              "verification", "read-back postcondition verifies file_write");
    }

    /* scenario: signed, per-principal, persisted tokens */
    {
        LilaTokenStore ts2;
        lila_tokens_init(&ts2);
        uint8_t key[32];
        for (int ki = 0; ki < 32; ++ki) key[ki] = (uint8_t)(ki * 7 + 3);
        lila_tokens_set_secret(&ts2, key);
        char oid[LILA_TOKEN_ID_CAP] = {0}, sid[LILA_TOKEN_ID_CAP] = {0};
        check(lila_tokens_issue_for(&ts2, "owner", "device_act", "local:click", "owner", 60000, 1, now, oid) == 0 &&
              lila_tokens_issue_for(&ts2, "subagent:engineering", "host_open", "notepad", "eng", 60000, 1, now, sid) == 0,
              "tokens", "issue per-principal tokens");
        check(lila_tokens_verify_token(&ts2, &ts2.toks[0]) == 1 && ts2.toks[0].sig[0],
              "tokens", "issued token carries a valid HMAC signature");
        char reason[32] = {0};
        check(lila_tokens_check_and_consume_for(&ts2, "subagent:engineering", "device_act", "local:click", now + 1, reason) == 0 &&
              strcmp(reason, "principal_mismatch") == 0,
              "tokens", "subagent cannot consume the owner's token (principal_mismatch)");
        check(lila_tokens_check_and_consume_for(&ts2, "owner", "host_open", "notepad", now + 1, reason) == 0,
              "tokens", "owner cannot consume a subagent-scoped token");
        check(lila_tokens_check_and_consume_for(&ts2, "subagent:engineering", "host_open", "notepad", now + 2, reason) == 1,
              "tokens", "matching principal consumes its own token");
        check(lila_tokens_count_active_for(&ts2, "owner", now + 2) == 1 &&
              lila_tokens_count_active_for(&ts2, "subagent:engineering", now + 2) == 0,
              "tokens", "active counts are per principal");
        /* Owner token survives; tamper detection on an unsigned/wrong-key store. */
        check(lila_tokens_check_and_consume_for(&ts2, "owner", "device_act", "local:click", now + 3, reason) == 1,
              "tokens", "owner token still valid and consumed");
        char save_path[256];
        snprintf(save_path, sizeof(save_path), "/tmp/lila_tokens_eval_%d.tsv", (int)now);
        lila_tokens_issue_for(&ts2, "owner", "host_control", "focus:*", "persist", 60000, 0, now, NULL);
        check(lila_tokens_save(&ts2, save_path) == 0, "tokens", "signed token store saves to disk");
        LilaTokenStore ts3;
        lila_tokens_init(&ts3);
        uint8_t wrong_key[32];
        memset(wrong_key, 0xAA, sizeof(wrong_key));
        lila_tokens_set_secret(&ts3, wrong_key);
        /* Load with the wrong key: the key file next to the store wins, so
           loading must restore the right key and verify; a tampered file fails. */
        int lrc = lila_tokens_load(&ts3, save_path);
        check(lrc == 0 && ts3.rejected_on_load == 0 && ts3.has_secret == 1 &&
              lila_tokens_check_and_consume_for(&ts3, "owner", "host_control", "focus:Brave", now + 4, reason) == 1,
              "tokens", "persisted signed store reloads and verifies with its key file");
        /* Tamper a line's target and confirm it is rejected on load. */
        FILE *tf = fopen(save_path, "rb");
        char tb[2048] = {0};
        size_t tn = tf ? fread(tb, 1, sizeof(tb) - 1, tf) : 0;
        if (tf) fclose(tf);
        tb[tn] = '\0';
        char *hit = strstr(tb, "focus:*");
        if (hit) memcpy(hit, "focus:X", 7);
        tf = fopen(save_path, "wb");
        if (tf) { fwrite(tb, 1, strlen(tb), tf); fclose(tf); }
        LilaTokenStore ts4;
        lila_tokens_init(&ts4);
        (void)lila_tokens_load(&ts4, save_path);
        check(ts4.rejected_on_load >= 1 &&
              lila_tokens_check_and_consume_for(&ts4, "owner", "host_control", "focus:Brave", now + 5, reason) == 0,
              "tokens", "tampered persisted token is rejected on load (bad_signature)");
        remove(save_path);
        char kpath[300];
        snprintf(kpath, sizeof(kpath), "%s.key", save_path);
        remove(kpath);
    }

    /* scenario: verifier ledger hash chain */
    LilaLedger led;
    lila_ledger_init(&led);
    uint64_t s1 = lila_ledger_append(&led, "run-1", 1, "file_write", "verified", "readback", "bytes match", now);
    uint64_t s2 = lila_ledger_append(&led, "run-1", 1, "sandbox_run", "unverified", "harness", "exit 0 is not proof", now + 1);
    uint64_t s3 = lila_ledger_append(&led, "run-2", 2, "device_act", "contradicted", "frame", "screen_unchanged", now + 2);
    check(s1 == 1 && s2 == 2 && s3 == 3, "ledger", "entries get monotonic seq");
    check(lila_ledger_verify_chain(&led) == 0, "ledger", "hash chain verifies intact");
    char ljson[4096];
    lila_ledger_json(&led, "run-1", NULL, ljson, sizeof(ljson));
    check(strstr(ljson, "\"count\":2") != NULL && strstr(ljson, "file_write") && !strstr(ljson, "device_act"),
          "ledger", "run_id filter returns only that run");
    check(lila_ledger_count_verdict(&led, "verified") == 1 && lila_ledger_count_verdict(&led, "contradicted") == 1,
          "ledger", "verdict counts");
    led.entries[1].evidence[0] = 'X'; /* tamper */
    int badidx = lila_ledger_verify_chain(&led);
    check(badidx == 2, "ledger", "tampering is detected at the tampered entry");

    /* scenario: UI frame verification */
    LilaUiFrameStore fs;
    lila_ui_frame_store_init(&fs);
    LilaUiFrame f1, f2, f3;
    memset(&f1, 0, sizeof(f1));
    memset(&f2, 0, sizeof(f2));
    memset(&f3, 0, sizeof(f3));
    rt_sha256("scene-1", 7, f1.sha256); rt_sha256("scene-2", 7, f2.sha256); rt_sha256("scene-2", 7, f3.sha256);
    f1.dhash64 = 0x1111; f2.dhash64 = 0x2222; f3.dhash64 = 0x2222;
    snprintf(f1.device_id, sizeof(f1.device_id), "local");
    snprintf(f2.device_id, sizeof(f2.device_id), "local");
    snprintf(f3.device_id, sizeof(f3.device_id), "local");
    uint64_t seq1 = lila_ui_frame_publish(&fs, &f1, 1000);
    char uev[256];
    LilaUiFrame published;
    memset(&published, 0, sizeof(published));
    check(lila_ui_frame_latest_copy(&fs, "local", &published) == 1 && published.seq == seq1 &&
          lila_ui_verify_observation(&published, uev, sizeof(uev)) == 1,
          "ui_frame", "observation with seq and digest verifies");
    uint64_t seq2 = lila_ui_frame_publish(&fs, &f2, 1100);
    LilaUiFrame after;
    int fresh = lila_ui_frame_fresh_after(&fs, "local", seq1, &after);
    check(fresh && lila_ui_verify_mutation(&f1, &after, uev, sizeof(uev)) == 1, "ui_frame", "changed fresh frame verifies mutation");
    uint64_t seq3 = lila_ui_frame_publish(&fs, &f3, 1200);
    fresh = lila_ui_frame_fresh_after(&fs, "local", seq2, &after);
    check(fresh && lila_ui_verify_mutation(&f2, &after, uev, sizeof(uev)) == -1 && strstr(uev, "screen_unchanged"),
          "ui_frame", "fresh identical frame contradicts mutation");
    check(lila_ui_verify_mutation(&f2, &f2, uev, sizeof(uev)) == 0, "ui_frame", "stale frame is unverified, never verified");
    {
        LilaUiFrame fg_ok = after;
        fg_ok.seq = after.seq + 10;
        snprintf(fg_ok.fg_window, sizeof(fg_ok.fg_window), "Gmail - Brave Browser");
        fg_ok.dpi = 144;
        check(lila_ui_verify_outcome(&f2, &fg_ok, "brave", uev, sizeof(uev)) == 1 && strstr(uev, "outcome_fg_verified"),
              "ui_frame", "expected foreground window verifies outcome");
        check(lila_ui_verify_outcome(&f2, &fg_ok, "calculator", uev, sizeof(uev)) == -1 && strstr(uev, "fg_window_mismatch"),
              "ui_frame", "mismatched foreground window contradicts outcome");
    }
    (void)seq3;

    /* Native bound handlers (Tool ABI 5/5) */
    {
        LilaToolRegistry nr;
        lila_registry_init(&nr);
        check(lila_catalog_register(&nr) > 0 && lila_tool_handlers_attach(&nr) >= 3,
              "tool_abi_native", "attach binds file_read, file_list, result_read");
        const char *tmpf = "/tmp/lila_tool_abi_native_test.txt";
        FILE *tf = fopen(tmpf, "wb");
        if (tf) { fwrite("0123456789ABCDEF", 1, 16, tf); fclose(tf); }
        char nout[2048] = {0}, nargs[512] = {0};
        LilaDispatchResult ndr;
        snprintf(nargs, sizeof(nargs), "{\"target\":\"%s\",\"offset\":4,\"length\":6}", tmpf);
        check(lila_registry_dispatch_with(&nr, "file_read", nargs, 1, NULL, NULL, nout, sizeof(nout), &ndr) == 0 &&
              strstr(nout, "456789") != NULL,
              "tool_abi_native", "file_read slices exact offset/length via native handler");
        snprintf(nargs, sizeof(nargs), "{\"target\":\"/tmp\",\"limit\":3}");
        check(lila_registry_dispatch_with(&nr, "file_list", nargs, 1, NULL, NULL, nout, sizeof(nout), &ndr) == 0 &&
              ndr.rc == 0 && nout[0] != '\0',
              "tool_abi_native", "file_list executes via native handler with limit");
        snprintf(nargs, sizeof(nargs), "{\"target\":\"%s\",\"offset\":\"bad\"}", tmpf);
        check(lila_registry_dispatch_with(&nr, "file_read", nargs, 1, NULL, NULL, nout, sizeof(nout), &ndr) < 0,
              "tool_abi_native", "file_read rejects non-integer offset at schema gate");
        remove(tmpf);
    }

    printf("\nHARNESS EVAL: %d passed, %d failed, score %.1f%%\n",
           g_pass, g_fail, (g_pass + g_fail) ? (100.0 * g_pass / (g_pass + g_fail)) : 0.0);
    if (json_only) {
        printf("{\"passed\":%d,\"failed\":%d,\"score_pct\":%.1f}\n",
               g_pass, g_fail, (g_pass + g_fail) ? (100.0 * g_pass / (g_pass + g_fail)) : 0.0);
    }
    return g_fail == 0 ? 0 : 1;
}
