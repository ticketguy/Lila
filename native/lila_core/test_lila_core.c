/*
 * test_lila_core.c — Unit, Security & Protocol Tests for Pure C11 Lila Core
 * (Harness Policy + RFC 6234 PBKDF2-SHA256 OIA + Lockout + HTTP Daemon)
 */

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "lila_daemon.h"
#include "lila_oia.h"
#include "lila_policy.h"

static void test_sha256_rfc6234_vector(void) {
    /* Standard NIST/RFC 6234 test vector: SHA-256("abc") */
    static const uint8_t expected[32] = {
        0xba,0x78,0x16,0xbf, 0x8f,0x01,0xcf,0xea, 0x41,0x41,0x40,0xde, 0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3, 0x96,0x17,0x7a,0x9c, 0xb4,0x10,0xff,0x61, 0xf2,0x00,0x15,0xad
    };
    uint8_t digest[32];
    lila_sha256((const uint8_t *)"abc", 3, digest);
    assert(memcmp(digest, expected, 32) == 0);
    printf("[PASS] test_sha256_rfc6234_vector (exact NIST match)\n");
}

static void test_harness_policy_and_redaction(void) {
    LilaPolicyDecision d1 = lila_policy_for("file_read");
    assert(d1.known_tool == 1 && d1.risk == LILA_RISK_LOW && d1.mode == LILA_POLICY_AUTO);

    LilaPolicyDecision d2 = lila_policy_for("file_write");
    assert(d2.known_tool == 1 && d2.risk == LILA_RISK_MODERATE && d2.mode == LILA_POLICY_APPROVAL);

    LilaPolicyDecision d3 = lila_policy_for("bash");
    assert(d3.known_tool == 1 && d3.risk == LILA_RISK_HIGH && d3.mode == LILA_POLICY_APPROVAL);

    LilaPolicyDecision d4 = lila_policy_for("screen_capture");
    assert(d4.known_tool == 1 && d4.mode == LILA_POLICY_DISABLED);

    /* Fail-closed unknown tool */
    LilaPolicyDecision d5 = lila_policy_for("unknown_evil_tool");
    assert(d5.known_tool == 0 && d5.risk == LILA_RISK_HIGH && d5.mode == LILA_POLICY_APPROVAL);

    char out[64];
    lila_policy_redact_arg("api_token", "sk-secret-123", out, sizeof(out));
    assert(strcmp(out, "[REDACTED]") == 0);
    lila_policy_redact_arg("path", "/tmp/demo.txt", out, sizeof(out));
    assert(strcmp(out, "/tmp/demo.txt") == 0);
    printf("[PASS] test_harness_policy_and_redaction (fail-closed + sensitive redaction)\n");
}

static void test_oia_enroll_verify_and_lockout(void) {
    LilaOiaState st;
    lila_oia_init(&st);
    const uint8_t salt[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};

    /* Reserved word rejected */
    assert(lila_oia_enroll(&st, "approve", "approve", salt, 1000) == LILA_OIA_ERR_RESERVED);
    /* Too short rejected */
    assert(lila_oia_enroll(&st, "abc", "abc", salt, 1000) == LILA_OIA_ERR_TOO_SHORT);
    /* Mismatch rejected */
    assert(lila_oia_enroll(&st, "my-secret-phrase", "different", salt, 1000) == LILA_OIA_ERR_MISMATCH);
    /* Valid enroll succeeds */
    assert(lila_oia_enroll(&st, "my-secret-phrase", "my-secret-phrase", salt, 1000) == LILA_OIA_OK);
    /* Double enroll rejected */
    assert(lila_oia_enroll(&st, "another-phrase", "another-phrase", salt, 1000) == LILA_OIA_ERR_ALREADY_SET);

    /* Correct verify */
    assert(lila_oia_verify(&st, "my-secret-phrase", 1000) == LILA_OIA_OK);
    /* 5 failures trigger lockout */
    for (int i = 0; i < 5; ++i) {
        assert(lila_oia_verify(&st, "wrong-phrase", 2000 + (uint64_t)i * 100) == LILA_OIA_ERR_WRONG_PHRASE);
    }
    assert(lila_oia_verify(&st, "my-secret-phrase", 2600) == LILA_OIA_ERR_LOCKED_OUT);
    /* Succeeds after lockout expires */
    assert(lila_oia_verify(&st, "my-secret-phrase", 30000) == LILA_OIA_OK);
    printf("[PASS] test_oia_enroll_verify_and_lockout (profile=%zu bytes, constant-time PBKDF2-SHA256)\n",
           sizeof(LilaOiaProfile));
}

static void test_daemon_http_routes(void) {
    const char *tok = "0123456789abcdef0123456789abcdef";
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.api_token = tok;
    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);

    char resp[4096];
    /* Unauthorized rejected */
    const char *req_unauth = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    assert(lila_daemon_handle_http(d, req_unauth, strlen(req_unauth), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "401 Unauthorized") != NULL);

    /* Authorized /health */
    char req[1024];
    snprintf(req, sizeof(req), "GET /health HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "200 OK") != NULL && strstr(resp, "\"runtime\":\"lila-c11\"") != NULL);

    /* Enroll owner via POST /owner/enroll */
    const char *ebody = "{\"phrase\":\"lila-owner-2026\",\"confirmation\":\"lila-owner-2026\"}";
    snprintf(req, sizeof(req),
             "POST /owner/enroll HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(ebody), ebody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "200 OK") != NULL && strstr(resp, "\"enrolled\":true") != NULL);

    /* Verify owner via POST /owner/verify */
    const char *vbody = "{\"phrase\":\"lila-owner-2026\"}";
    snprintf(req, sizeof(req),
             "POST /owner/verify HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(vbody), vbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "200 OK") != NULL && strstr(resp, "\"verified\":true") != NULL);

    /* Check policy via POST /policy/check */
    const char *pbody = "{\"tool\":\"bash\"}";
    snprintf(req, sizeof(req),
             "POST /policy/check HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(pbody), pbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "200 OK") != NULL && strstr(resp, "\"risk\":\"high\"") != NULL);

    lila_daemon_destroy(d);
    printf("[PASS] test_daemon_http_routes (auth + /health + /owner/enroll + /owner/verify + /policy/check)\n");
}

int main(void) {
    test_sha256_rfc6234_vector();
    test_harness_policy_and_redaction();
    test_oia_enroll_verify_and_lockout();
    test_daemon_http_routes();
    printf("ALL PURE C11 LILA_CORE TESTS PASSED!\n");
    return 0;
}
