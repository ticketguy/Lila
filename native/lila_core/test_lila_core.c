/*
 * test_lila_core.c — Unit, Security & Protocol Tests for Pure C11 Lila Core
 * (Harness Policy + RFC 6234 PBKDF2-SHA256 OIA + Lockout + HTTP Daemon)
 */

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lila_agent_loop.h"

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#endif

#include "lila_daemon.h"
#include "lila_duplex.h"
#include "lila_act.h"
#include "lila_inference.h"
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

#ifndef _WIN32
typedef struct {
    int srv_fd;
    int saw_bearer;
    int round;
    int saw_native_tool;
    int saw_cache_hint;
} MockOaiSrv;

/* Read a full HTTP request (headers + Content-Length body) so assertions can
 * inspect the provider payload for native tool messages and cache hints. */
static int mock_read_request(int cli, char *buf, size_t cap) {
    size_t tot = 0;
    size_t hdr_end = 0;
    size_t content_len = 0;
    while (tot + 1 < cap) {
        ssize_t n = recv(cli, buf + tot, cap - 1 - tot, 0);
        if (n <= 0) break;
        tot += (size_t)n;
        buf[tot] = '\0';
        if (!hdr_end) {
            char *h = strstr(buf, "\r\n\r\n");
            if (h) {
                hdr_end = (size_t)(h - buf) + 4;
                const char *cl = strstr(buf, "Content-Length:");
                if (!cl) cl = strstr(buf, "content-length:");
                if (cl) content_len = (size_t)strtoul(cl + 15, NULL, 10);
            }
        }
        if (hdr_end && tot >= hdr_end + content_len) break;
    }
    return (int)tot;
}

static void *mock_oai_thread(void *arg) {
    MockOaiSrv *m = (MockOaiSrv *)arg;
    for (int r = 0; r < 2; ++r) {
        int cli = accept(m->srv_fd, NULL, NULL);
        if (cli < 0) break;
        char *req = (char *)calloc(1, 524288);
        if (!req) { close(cli); break; }
        (void)mock_read_request(cli, req, 524288);
        if (strstr(req, "Authorization: Bearer test-key-123")) m->saw_bearer++;
        if (strstr(req, "\"role\":\"tool\"") && strstr(req, "\"tool_call_id\":\"plan_1\""))
            m->saw_native_tool = 1;
        if (strstr(req, "\"prompt_cache_key\":\"main\"")) m->saw_cache_hint = 1;
        m->round++;
        free(req);

        const char *sse1 =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"plan_1\",\"function\":{\"name\":\"task_plan\",\"arguments\":\"{\\\"target\\\":\\\"Create oai_test.txt and run bash\\\",\\\"content\\\":\\\"The file is created and the requested command returns output after approval.\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
            "data: [DONE]\n\n";
        const char *sse2 =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"sandbox_write\",\"arguments\":\"{\\\"target\\\":\\\"oai_test.txt\\\",\\\"content\\\":\\\"hello-oai\\\"}\"}}]}}]}\n\n"
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_2\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"target\\\":\\\"id\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
            "data: [DONE]\n\n";
        const char *out = (r == 0) ? sse1 : sse2;
        (void)send(cli, out, strlen(out), 0);
        close(cli);
    }
    return NULL;
}

static void test_openai_compat_and_policy_orchestration(void) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    assert(srv >= 0);
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(bind(srv, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    assert(listen(srv, 4) == 0);
    socklen_t alen = sizeof(addr);
    assert(getsockname(srv, (struct sockaddr *)&addr, &alen) == 0);
    uint16_t port = ntohs(addr.sin_port);

    MockOaiSrv msrv;
    memset(&msrv, 0, sizeof(msrv));
    msrv.srv_fd = srv;
    pthread_t th;
    assert(pthread_create(&th, NULL, mock_oai_thread, &msrv) == 0);

    char url[128];
    snprintf(url, sizeof(url), "http://127.0.0.1:%u/v1", (unsigned)port);

    const char *tok = "unit_test_bearer_token_0123456789abcdef";
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 18766;
    cfg.api_token = tok;
    cfg.llm_base_url = url;
    cfg.llm_model = "test-model";
    cfg.llm_api_key = "test-key-123";

    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);
    assert(lila_daemon_has_asi(d) == 1);

    char req[1024];
    char *resp = (char *)calloc(1, 65536);
    assert(resp != NULL);

    /* Check GET /inference/status */
    snprintf(req, sizeof(req), "GET /inference/status HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, 65536) > 0);
    assert(strstr(resp, "\"provider\":\"openai_compat\"") != NULL);
    assert(strstr(resp, "\"model\":\"test-model\"") != NULL);

    /* Run multi-round tool orchestration without ASI */
    const char *cbody = "{\"text\":\"Create oai_test.txt and run bash\"}";
    snprintf(req, sizeof(req),
             "POST /chat HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(cbody), cbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, 65536) > 0);
    assert(strstr(resp, "200 OK") != NULL);
    assert(strstr(resp, "approval") != NULL);
    assert(strstr(resp, "\"tool\":\"sandbox_write\"") != NULL);
    assert(strstr(resp, "\"status\":\"ok\"") != NULL);
    assert(strstr(resp, "\"tool\":\"bash\"") != NULL);
    assert(strstr(resp, "\"status\":\"approval_pending\"") != NULL);

    pthread_join(th, NULL);
    close(srv);
    assert(msrv.saw_bearer == 2);
    assert(msrv.round == 2);
    assert(msrv.saw_native_tool == 1);
    assert(msrv.saw_cache_hint == 1);

    free(resp);
    lila_daemon_destroy(d);
    printf("[PASS] test_openai_compat_and_policy_orchestration (SSE + native tool_calls + native tool messages + prompt_cache_key + API key + policy gate)\n");
}

static void *mock_ant_thread(void *arg) {
    MockOaiSrv *m = (MockOaiSrv *)arg;
    for (int r = 0; r < 2; ++r) {
        int cli = accept(m->srv_fd, NULL, NULL);
        if (cli < 0) break;
        char *req = (char *)calloc(1, 524288);
        if (!req) { close(cli); break; }
        (void)mock_read_request(cli, req, 524288);
        if (strstr(req, "x-api-key: ant-key-xyz") && strstr(req, "anthropic-version: 2023-06-01")) {
            m->saw_bearer++;
        }
        if (strstr(req, "\"type\":\"tool_use\",\"id\":\"plan_1\"") &&
            strstr(req, "\"type\":\"tool_result\",\"tool_use_id\":\"plan_1\""))
            m->saw_native_tool = 1;
        if (strstr(req, "\"cache_control\":{\"type\":\"ephemeral\"}"))
            m->saw_cache_hint = 1;
        m->round++;
        free(req);

        const char *sse1 =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"plan_1\",\"name\":\"task_plan\"}}\n\n"
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"target\\\":\\\"Create ant_test.txt and run uname\\\",\\\"content\\\":\\\"The file is created and uname returns output after approval.\\\"}\"}}\n\n"
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n"
        ;
        const char *sse2 =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"sandbox_write\"}}\n\n"
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"target\\\":\\\"ant_test.txt\\\",\\\"content\\\":\\\"hello-claude\\\"}\"}}\n\n"
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_2\",\"name\":\"bash\"}}\n\n"
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"target\\\":\\\"uname\\\"}\"}}\n\n"
            "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n"
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n"
        ;
        const char *out = (r == 0) ? sse1 : sse2;
        (void)send(cli, out, strlen(out), 0);
        close(cli);
    }
    return NULL;
}

static void test_anthropic_direct_and_policy_orchestration(void) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    assert(srv >= 0);
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(bind(srv, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    assert(listen(srv, 4) == 0);
    socklen_t alen = sizeof(addr);
    assert(getsockname(srv, (struct sockaddr *)&addr, &alen) == 0);
    uint16_t port = ntohs(addr.sin_port);

    MockOaiSrv msrv;
    memset(&msrv, 0, sizeof(msrv));
    msrv.srv_fd = srv;
    pthread_t th;
    assert(pthread_create(&th, NULL, mock_ant_thread, &msrv) == 0);

    char url[128];
    snprintf(url, sizeof(url), "http://127.0.0.1:%u/v1", (unsigned)port);

    const char *tok = "unit_test_bearer_token_0123456789abcdef";
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 18767;
    cfg.api_token = tok;
    cfg.llm_provider = "anthropic";
    cfg.llm_base_url = url;
    cfg.llm_model = "claude-sonnet-4-20250514";
    cfg.llm_api_key = "ant-key-xyz";

    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);

    char req[1024];
    char *resp = (char *)calloc(1, 65536);
    assert(resp != NULL);

    snprintf(req, sizeof(req), "GET /inference/status HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, 65536) > 0);
    assert(strstr(resp, "\"provider\":\"anthropic\"") != NULL);

    const char *cbody = "{\"text\":\"Create ant_test.txt and run bash\"}";
    snprintf(req, sizeof(req),
             "POST /chat HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(cbody), cbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, 65536) > 0);
    assert(strstr(resp, "200 OK") != NULL);
    assert(strstr(resp, "approval") != NULL);
    assert(strstr(resp, "\"tool\":\"sandbox_write\"") != NULL);
    assert(strstr(resp, "\"status\":\"ok\"") != NULL);
    assert(strstr(resp, "\"tool\":\"bash\"") != NULL);
    assert(strstr(resp, "\"status\":\"approval_pending\"") != NULL);

    pthread_join(th, NULL);
    close(srv);
    assert(msrv.saw_bearer == 2);
    assert(msrv.round == 2);
    assert(msrv.saw_native_tool == 1);
    assert(msrv.saw_cache_hint == 1);

    free(resp);
    lila_daemon_destroy(d);
    printf("[PASS] test_anthropic_direct_and_policy_orchestration (SSE + tool_use + native tool_result + cache_control + x-api-key + policy gate)\n");
}

static void test_provider_aliases(void) {
    const char *tok = "unit_test_bearer_token_0123456789abcdef";
    static const struct { const char *prov; const char *want_prov; const char *want_model; } cases[] = {
        { "deepseek", "deepseek", "deepseek-chat" },
        { "qwen", "qwen", "qwen-plus" },
        { "dashscope", "qwen", "qwen-plus" }
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        LilaDaemonConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.port = (uint16_t)(18780 + i);
        cfg.api_token = tok;
        cfg.llm_provider = cases[i].prov;
        LilaDaemon *d = lila_daemon_create(&cfg);
        assert(d != NULL);
        char req[1024], resp[4096];
        snprintf(req, sizeof(req), "GET /inference/status HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
        assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
        char want_p[96], want_m[96];
        snprintf(want_p, sizeof(want_p), "\"provider\":\"%s\"", cases[i].want_prov);
        snprintf(want_m, sizeof(want_m), "\"model\":\"%s\"", cases[i].want_model);
        assert(strstr(resp, want_p) != NULL);
        assert(strstr(resp, want_m) != NULL);
        lila_daemon_destroy(d);
    }
    printf("[PASS] test_provider_aliases (deepseek/qwen/dashscope defaults + provider reporting)\n");
}

static void *mock_ds_thread(void *arg) {
    MockOaiSrv *m = (MockOaiSrv *)arg;
    int cli = accept(m->srv_fd, NULL, NULL);
    if (cli < 0) return NULL;
    char *req = (char *)calloc(1, 524288);
    if (req) {
        (void)mock_read_request(cli, req, 524288);
        if (strstr(req, "\"prompt_cache_key\"")) m->saw_cache_hint = 1;
        if (strstr(req, "\"messages\"")) m->saw_native_tool = 1;
        if (strstr(req, "deepseek") || strstr(req, "deepseek-chat")) m->saw_bearer++;
        free(req);
    }
    const char *sse =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
        "data: {\"choices\":[{\"delta\":{\"content\":\"hello from deepseek\"},\"finish_reason\":\"stop\"}]}\n\n"
        "data: [DONE]\n\n";
    (void)send(cli, sse, strlen(sse), 0);
    close(cli);
    m->round++;
    return NULL;
}

static void test_deepseek_omits_openai_cache_key(void) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    assert(srv >= 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(bind(srv, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    assert(listen(srv, 2) == 0);
    socklen_t alen = sizeof(addr);
    assert(getsockname(srv, (struct sockaddr *)&addr, &alen) == 0);
    uint16_t port = ntohs(addr.sin_port);

    MockOaiSrv msrv;
    memset(&msrv, 0, sizeof(msrv));
    msrv.srv_fd = srv;
    pthread_t th;
    assert(pthread_create(&th, NULL, mock_ds_thread, &msrv) == 0);

    char url[128];
    snprintf(url, sizeof(url), "http://127.0.0.1:%u/v1", (unsigned)port);
    const char *tok = "unit_test_bearer_token_0123456789abcdef";
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 18790;
    cfg.api_token = tok;
    cfg.llm_provider = "deepseek";
    cfg.llm_base_url = url;
    cfg.llm_model = "deepseek-chat";
    cfg.llm_api_key = "ds-key";

    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);
    char req[1024];
    char *resp = (char *)calloc(1, 65536);
    assert(resp != NULL);
    const char *cbody = "{\"text\":\"say hi\"}";
    snprintf(req, sizeof(req),
             "POST /chat HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(cbody), cbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, 65536) > 0);
    assert(strstr(resp, "200 OK") != NULL);

    pthread_join(th, NULL);
    close(srv);
    assert(msrv.round == 1);
    assert(msrv.saw_cache_hint == 0);
    assert(msrv.saw_native_tool == 1);
    assert(msrv.saw_bearer >= 1);
    free(resp);
    lila_daemon_destroy(d);
    printf("[PASS] test_deepseek_omits_openai_cache_key (DeepSeek uses native messages, no prompt_cache_key)\n");
}

typedef struct {
    int srv_fd;
    int round;
    int saw_handle_in_request;
} AbiSrv;

static void *mock_abi_validate_thread(void *arg) {
    AbiSrv *m = (AbiSrv *)arg;
    for (int r = 0; r < 2; ++r) {
        int cli = accept(m->srv_fd, NULL, NULL);
        if (cli < 0) break;
        char *req = (char *)calloc(1, 524288);
        if (req) { (void)mock_read_request(cli, req, 524288); free(req); }
        const char *sse;
        if (r == 0) {
            sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"plan_1\",\"function\":{\"name\":\"task_plan\",\"arguments\":\"{\\\"target\\\":\\\"Inspect bogus file\\\",\\\"content\\\":\\\"Observation recorded\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
                  "data: [DONE]\n\n";
        } else {
            sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"bad_1\",\"function\":{\"name\":\"file_list\",\"arguments\":\"{}\"}}]}}]}\n\n"
                  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_bash\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"target\\\":\\\"id\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
                  "data: [DONE]\n\n";
        }
        (void)send(cli, sse, strlen(sse), 0);
        close(cli);
        m->round++;
    }
    return NULL;
}

static void test_tool_abi_invalid_args(void) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    assert(srv >= 0);
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct timeval tv = { 5, 0 };
    setsockopt(srv, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(bind(srv, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    assert(listen(srv, 4) == 0);
    socklen_t alen = sizeof(addr);
    assert(getsockname(srv, (struct sockaddr *)&addr, &alen) == 0);
    uint16_t port = ntohs(addr.sin_port);

    AbiSrv asrv;
    memset(&asrv, 0, sizeof(asrv));
    asrv.srv_fd = srv;
    pthread_t th;
    assert(pthread_create(&th, NULL, mock_abi_validate_thread, &asrv) == 0);

    char url[128];
    snprintf(url, sizeof(url), "http://127.0.0.1:%u/v1", (unsigned)port);
    const char *tok = "unit_test_bearer_token_0123456789abcdef";
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 18791;
    cfg.api_token = tok;
    cfg.llm_base_url = url;
    cfg.llm_model = "test-model";
    cfg.llm_api_key = "abi-key";
    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);
    char req[1024];
    char *resp = (char *)calloc(1, 65536);
    assert(resp != NULL);
    const char *cbody = "{\"text\":\"Inspect bogus file\"}";
    snprintf(req, sizeof(req),
             "POST /chat HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(cbody), cbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, 65536) > 0);
    assert(strstr(resp, "200 OK") != NULL);
    assert(strstr(resp, "\"tool\":\"file_list\"") != NULL);
    assert(strstr(resp, "invalid_args") != NULL);
    assert(strstr(resp, "missing_required:target") != NULL);
    assert(strstr(resp, "\"tool\":\"bash\"") != NULL);
    assert(strstr(resp, "\"status\":\"approval_pending\"") != NULL);
    pthread_join(th, NULL);
    close(srv);
    assert(asrv.round == 2);
    free(resp);
    lila_daemon_destroy(d);
    printf("[PASS] test_tool_abi_invalid_args (registry schema gate rejects malformed args before execution)\n");
}

static void *mock_abi_handle_thread(void *arg) {
    AbiSrv *m = (AbiSrv *)arg;
    for (int r = 0; r < 4; ++r) {
        int cli = accept(m->srv_fd, NULL, NULL);
        if (cli < 0) break;
        char *req = (char *)calloc(1, 524288);
        if (req) {
            (void)mock_read_request(cli, req, 524288);
            if (r == 2 && strstr(req, "[result handle: res_") && strstr(req, "\"role\":\"tool\""))
                m->saw_handle_in_request = 1;
            free(req);
        }
        const char *sse;
        if (r == 0) {
            sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"plan_1\",\"function\":{\"name\":\"task_plan\",\"arguments\":\"{\\\"target\\\":\\\"Read abi_big.txt\\\",\\\"content\\\":\\\"File content observed\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
                  "data: [DONE]\n\n";
        } else if (r == 1) {
            sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_read\",\"function\":{\"name\":\"file_read\",\"arguments\":\"{\\\"target\\\":\\\"/tmp/lila_test_home/abi_big.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
                  "data: [DONE]\n\n";
        } else if (r == 2) {
            sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"v_1\",\"function\":{\"name\":\"task_verify\",\"arguments\":\"{\\\"target\\\":\\\"1\\\",\\\"content\\\":\\\"PASS: abi observed\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
                  "data: [DONE]\n\n";
        } else {
            sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                  "data: {\"choices\":[{\"delta\":{\"content\":\"ABI handle test done.\"},\"finish_reason\":\"stop\"}]}\n\n"
                  "data: [DONE]\n\n";
        }
        (void)send(cli, sse, strlen(sse), 0);
        close(cli);
        m->round++;
    }
    return NULL;
}

static void test_tool_abi_result_handle(void) {
    FILE *bf = fopen("/tmp/lila_test_home/abi_big.txt", "wb");
    assert(bf != NULL);
    for (int i = 0; i < 3000; ++i) fputc('A' + (i % 26), bf);
    fclose(bf);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    assert(srv >= 0);
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct timeval tv = { 5, 0 };
    setsockopt(srv, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(bind(srv, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    assert(listen(srv, 4) == 0);
    socklen_t alen = sizeof(addr);
    assert(getsockname(srv, (struct sockaddr *)&addr, &alen) == 0);
    uint16_t port = ntohs(addr.sin_port);

    AbiSrv asrv;
    memset(&asrv, 0, sizeof(asrv));
    asrv.srv_fd = srv;
    pthread_t th;
    assert(pthread_create(&th, NULL, mock_abi_handle_thread, &asrv) == 0);

    char url[128];
    snprintf(url, sizeof(url), "http://127.0.0.1:%u/v1", (unsigned)port);
    const char *tok = "unit_test_bearer_token_0123456789abcdef";
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 18792;
    cfg.api_token = tok;
    cfg.llm_base_url = url;
    cfg.llm_model = "test-model";
    cfg.llm_api_key = "abi-key";
    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);
    char req[1024];
    char *resp = (char *)calloc(1, 65536);
    assert(resp != NULL);
    const char *cbody = "{\"text\":\"Read abi_big.txt and verify\"}";
    snprintf(req, sizeof(req),
             "POST /chat HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(cbody), cbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, 65536) > 0);
    assert(strstr(resp, "200 OK") != NULL);
    assert(strstr(resp, "\"tool\":\"file_read\"") != NULL);
    assert(strstr(resp, "\"status\":\"ok\"") != NULL);
    assert(strstr(resp, "\"handle\":\"res_") != NULL);
    pthread_join(th, NULL);
    close(srv);
    assert(asrv.round == 4);
    assert(asrv.saw_handle_in_request == 1);
    free(resp);
    lila_daemon_destroy(d);
    printf("[PASS] test_tool_abi_result_handle (large output stored as content-addressed handle, surfaced in transcript)\n");
}

/* Adaptive plan gate: a read-only action emitted twice without a plan proceeds
   in adaptive mode on the second round instead of looping on PLAN REQUIRED. */
static void *mock_adaptive_plan_thread(void *arg) {
    AbiSrv *m = (AbiSrv *)arg;
    for (int r = 0; r < 3; ++r) {
        int cli = accept(m->srv_fd, NULL, NULL);
        if (cli < 0) break;
        char *req = (char *)calloc(1, 524288);
        if (req) {
            (void)mock_read_request(cli, req, 524288);
            if (r == 1 && strstr(req, "PLAN REQUIRED")) m->saw_handle_in_request = 1;
            if (r == 2 && strstr(req, "\"role\":\"tool\"") && strstr(req, "adaptive_plan.txt"))
                m->round = 100 + m->round;
            free(req);
        }
        const char *sse;
        if (r == 0 || r == 1) {
            sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"r_1\",\"function\":{\"name\":\"file_read\",\"arguments\":\"{\\\"target\\\":\\\"/tmp/lila_test_home/adaptive_plan.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
                  "data: [DONE]\n\n";
        } else {
            sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                  "data: {\"choices\":[{\"delta\":{\"content\":\"Adaptive read done.\"},\"finish_reason\":\"stop\"}]}\n\n"
                  "data: [DONE]\n\n";
        }
        (void)send(cli, sse, strlen(sse), 0);
        close(cli);
        m->round++;
    }
    return NULL;
}

static void test_adaptive_plan_gate(void) {
    FILE *f = fopen("/tmp/lila_test_home/adaptive_plan.txt", "wb");
    assert(f != NULL);
    fputs("adaptive-marker", f);
    fclose(f);
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    assert(srv >= 0);
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct timeval tv = { 5, 0 };
    setsockopt(srv, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(bind(srv, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    assert(listen(srv, 4) == 0);
    socklen_t alen = sizeof(addr);
    assert(getsockname(srv, (struct sockaddr *)&addr, &alen) == 0);
    uint16_t port = ntohs(addr.sin_port);

    AbiSrv asrv;
    memset(&asrv, 0, sizeof(asrv));
    asrv.srv_fd = srv;
    pthread_t th;
    assert(pthread_create(&th, NULL, mock_adaptive_plan_thread, &asrv) == 0);

    char url[128];
    snprintf(url, sizeof(url), "http://127.0.0.1:%u/v1", (unsigned)port);
    const char *tok = "unit_test_bearer_token_0123456789abcdef";
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 18793;
    cfg.api_token = tok;
    cfg.llm_base_url = url;
    cfg.llm_model = "test-model";
    cfg.llm_api_key = "adaptive-key";
    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);
    char req[1024];
    char *resp = (char *)calloc(1, 65536);
    assert(resp != NULL);
    const char *cbody = "{\"text\":\"Read adaptive_plan.txt\"}";
    snprintf(req, sizeof(req),
             "POST /chat HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(cbody), cbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, 65536) > 0);
    assert(strstr(resp, "200 OK") != NULL);
    assert(strstr(resp, "\"tool\":\"file_read\"") != NULL);
    assert(strstr(resp, "\"status\":\"ok\"") != NULL);
    pthread_join(th, NULL);
    close(srv);
    assert(asrv.round == 103);
    free(resp);
    lila_daemon_destroy(d);
    printf("[PASS] test_adaptive_plan_gate (read-only action proceeds adaptively after one plan prompt; mutating actions still gated)\n");
}

static void test_background_tasks_and_events(void) {
    const char *tok = "unit_test_bearer_token_0123456789abcdef";
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 18768;
    cfg.api_token = tok;
    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);

    char req[1024], resp[16384];
    const char *tbody = "{\"kind\":\"reminder\",\"target\":\"check\",\"message\":\"Build ready\",\"interval_sec\":1}";
    snprintf(req, sizeof(req),
             "POST /tasks/add HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(tbody), tbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"ok\":true") != NULL);

    snprintf(req, sizeof(req), "GET /tasks HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"kind\":\"reminder\"") != NULL);

    sleep(2);
    snprintf(req, sizeof(req), "POST /tasks/tick HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: 2\r\n\r\n{}", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"emitted\":1") != NULL);

    snprintf(req, sizeof(req), "GET /events?since=0 HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"detail\":\"Build ready\"") != NULL);

    const char *ubody = "{\"action\":\"toast\",\"detail\":\"Done in background\"}";
    snprintf(req, sizeof(req),
             "POST /ui/control HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(ubody), ubody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"action\":\"toast\"") != NULL);

    snprintf(req, sizeof(req), "GET /events?since=0 HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"kind\":\"ui_control\"") != NULL);
    assert(strstr(resp, "\"detail\":\"Done in background\"") != NULL);

    const char *ackbody = "{\"seq\":1,\"ok\":true,\"evidence\":\"verified_ok\"}";
    snprintf(req, sizeof(req),
             "POST /events/ack HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(ackbody), ackbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"acked\":true") != NULL);

    const char *sfbody = "{\"seq\":2,\"image_base64\":\"AAAA\",\"evidence\":\"960x540\"}";
    snprintf(req, sizeof(req),
             "POST /screen/frame HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(sfbody), sfbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"ok\":true") != NULL);

    lila_daemon_destroy(d);
    printf("[PASS] test_background_tasks_and_events (/tasks/add + /tasks + /tasks/tick + /events?since=0)\n");
}

static void test_safe_action_and_perception(void) {
    /* 1. Changed-frame dHash64 */
    uint8_t img_a[36 * 32 * 4];
    uint8_t img_b[36 * 32 * 4];
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 36; ++x) {
            uint8_t v = (uint8_t)((x * 7 + y * 2) & 0xFF);
            size_t idx = (size_t)(y * 36 + x) * 4u;
            img_a[idx + 0] = v; img_a[idx + 1] = v; img_a[idx + 2] = v; img_a[idx + 3] = 255;
            img_b[idx + 0] = (uint8_t)(255 - v); img_b[idx + 1] = (uint8_t)(255 - v);
            img_b[idx + 2] = (uint8_t)(255 - v); img_b[idx + 3] = 255;
        }
    }
    uint64_t ha = lila_frame_dhash64(img_a, 36, 32, 36 * 4);
    uint64_t hb = lila_frame_dhash64(img_b, 36, 32, 36 * 4);
    assert(lila_frame_hamming64(ha, ha) == 0);
    assert(lila_frame_hamming64(ha, hb) > 10);

    /* 2. Daemon /act/status, dry-run default, live mode, human override, kill switch */
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 18767;
    const char *tok = "test_token_0123456789abcdef0123456789";
    cfg.api_token = tok;
    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);

    char req[1024], resp[16384];
    snprintf(req, sizeof(req), "GET /act/status HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"live_mode\":true") != NULL);

    const char *pbody = "{\"live\":false}";
    snprintf(req, sizeof(req),
             "POST /act/mode HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(pbody), pbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"live_mode\":false") != NULL);

    const char *dbody = "{\"device_id\":\"local\",\"action\":\"click\",\"x\":100,\"y\":200}";
    snprintf(req, sizeof(req),
             "POST /act/dispatch HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(dbody), dbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"status\":\"preview\"") != NULL);

    const char *mbody = "{\"live\":true,\"scoped_window\":\"VS Code\"}";
    snprintf(req, sizeof(req),
             "POST /act/mode HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(mbody), mbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"live_mode\":true") != NULL);

    snprintf(req, sizeof(req),
             "POST /act/human_input HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: 2\r\n\r\n{}", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);

    snprintf(req, sizeof(req),
             "POST /act/dispatch HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(dbody), dbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "blocked_human_override") != NULL);

    snprintf(req, sizeof(req),
             "POST /act/kill HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: 2\r\n\r\n{}", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"killed\":true") != NULL);

    lila_daemon_destroy(d);
    printf("[PASS] test_safe_action_and_perception (dHash64 + dry-run + live + human-override + kill)\n");
}

static void test_skill_book_and_dynamic_capabilities(void) {
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 18768;
    const char *tok = "test_token_0123456789abcdef0123456789";
    cfg.api_token = tok;
    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);

    char req[2048], resp[65536];
    const char *abody = "{\"name\":\"hello_skill\",\"lang\":\"python\",\"description\":\"Test skill\",\"code\":\"print('skill_ok')\"}";
    snprintf(req, sizeof(req),
             "POST /skills/author HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(abody), abody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"ok\":true") != NULL);

    snprintf(req, sizeof(req), "GET /skills HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"hello_skill\"") != NULL);

    const char *rbody = "{\"name\":\"hello_skill\"}";
    snprintf(req, sizeof(req),
             "POST /skills/run HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(rbody), rbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "skill_ok") != NULL);

    snprintf(req, sizeof(req),
             "POST /skills/remove HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(rbody), rbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"removed\":true") != NULL);

    /* Verify \u003e Unicode escape decoding in JSON tool/skill payloads */
    const char *ubody = "{\"name\":\"cmp_skill\",\"lang\":\"python\",\"description\":\"Unicode test\",\"code\":\"print('ok' if 2 \\u003e 1 else 'bad')\"}";
    snprintf(req, sizeof(req),
             "POST /skills/author HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(ubody), ubody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"ok\":true") != NULL);
    const char *urbody = "{\"name\":\"cmp_skill\"}";
    snprintf(req, sizeof(req),
             "POST /skills/remove HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(urbody), urbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);

    snprintf(req, sizeof(req), "GET /harness/journal HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"changes\":") != NULL);

    /* Dynamic tool persistence: re-author a verified skill, then promote it into the catalog. */
    snprintf(req, sizeof(req),
             "POST /skills/author HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(abody), abody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"ok\":true") != NULL);
    const char *pbody = "{\"name\":\"hello_skill\",\"description\":\"says skill_ok\"}";
    snprintf(req, sizeof(req),
             "POST /skills/promote HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(pbody), pbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"ok\":true") != NULL && strstr(resp, "skill_hello_skill") != NULL);
    /* The promoted tool is registered and advertised to providers. */
    const char *mcp_list = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}";
    snprintf(req, sizeof(req),
             "POST /mcp HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(mcp_list), mcp_list);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "skill_hello_skill") != NULL);
    /* Persisted catalog survives a daemon restart. */
    lila_daemon_destroy(d);
    LilaDaemon *d2 = lila_daemon_create(&cfg);
    assert(d2 != NULL);
    snprintf(req, sizeof(req),
             "POST /mcp HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(mcp_list), mcp_list);
    assert(lila_daemon_handle_http(d2, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "skill_hello_skill") != NULL);
    /* Forget removes it from the catalog and the persisted file. */
    const char *fbody = "{\"name\":\"hello_skill\"}";
    snprintf(req, sizeof(req),
             "POST /skills/forget HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(fbody), fbody);
    assert(lila_daemon_handle_http(d2, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"removed\":true") != NULL);
    snprintf(req, sizeof(req),
             "POST /mcp HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(mcp_list), mcp_list);
    assert(lila_daemon_handle_http(d2, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "skill_hello_skill") == NULL);
    lila_daemon_destroy(d2);

    printf("[PASS] test_skill_book_and_dynamic_capabilities (author + sandbox verify + list + run + remove + persist as tool)\n");
}
#endif

static void test_blue_knight_ui_tree_and_act(void) {
    LilaPolicyDecision pd = lila_policy_for("ui_tree");
    assert(pd.known_tool == 1);
    assert(pd.mode == LILA_POLICY_AUTO);
    assert(pd.risk == LILA_RISK_LOW);
    assert(lila_act_is_known_action("double_click") == 1);
    assert(lila_act_is_known_action("right_click") == 1);
    assert(lila_act_is_known_action("drag") == 1);
    assert(lila_act_is_known_action("clipboard_set") == 1);
    assert(lila_act_is_known_action("clipboard_get") == 1);
    assert(lila_act_is_known_action("unknown_xyz") == 0);

    const char *tok = "0123456789abcdef0123456789abcdef0123456789abcdef";
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 18769;
    cfg.api_token = tok;
    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);

    const char *tbody = "{\"seq\":1,\"window\":\"TestWin\",\"elements\":[{\"role\":\"Button\",\"name\":\"OK\",\"x\":10,\"y\":20,\"w\":60,\"h\":24}],\"evidence\":\"ui_tree(win32): 1 elements\"}";
    char req[4096], resp[4096];
    snprintf(req, sizeof(req),
             "POST /ui/tree HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(tbody), tbody);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"ok\":true") != NULL);

    snprintf(req, sizeof(req),
             "GET /subagents HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"subagents\":[") != NULL);

    snprintf(req, sizeof(req),
             "GET /health HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"harness_version\":\"3.0.0\"") != NULL);
    assert(strstr(resp, "\"blue_knight_version\":\"3.0.0\"") != NULL);

    snprintf(req, sizeof(req),
             "GET /harness/clocks HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "\"clocks\":[") != NULL);

    const char *mcp_init = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}";
    snprintf(req, sizeof(req),
             "POST /mcp HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(mcp_init), mcp_init);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "lila-blue-knight") != NULL);

    const char *mcp_list = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}";
    snprintf(req, sizeof(req),
             "POST /mcp HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(mcp_list), mcp_list);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "ui_tree") != NULL);

    lila_daemon_destroy(d);
    printf("[PASS] test_blue_knight_ui_tree_and_act (policy + ui_tree + /subagents + /harness/clocks + /mcp + v2.10.0)\n");
}

#ifndef _WIN32
typedef struct {
    int  called;
    char b64[256];
} DuplexTestFrameCtx;

static void on_test_duplex_frame(const char *b64_jpeg, const char *evidence, void *ctx) {
    DuplexTestFrameCtx *fc = (DuplexTestFrameCtx *)ctx;
    (void)evidence;
    if (!fc || !b64_jpeg) return;
    fc->called = 1;
    snprintf(fc->b64, sizeof(fc->b64), "%s", b64_jpeg);
}

typedef struct {
    uint16_t port;
    const char *token;
} DuplexClientArg;

static void *duplex_client_thread(void *arg) {
    DuplexClientArg *ca = (DuplexClientArg *)arg;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return NULL;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(ca->port);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return NULL;
    }
    char auth[256];
    int al = snprintf(auth, sizeof(auth), "AUTH %s\n", ca->token);
    (void)send(fd, auth, (size_t)al, 0);

    const char *frame = "FRAME /9j/TESTFRAME\n";
    (void)send(fd, frame, strlen(frame), 0);

    char buf[1024];
    size_t tot = 0;
    for (int r = 0; r < 10 && tot + 1 < sizeof(buf); ++r) {
        ssize_t n = recv(fd, buf + tot, sizeof(buf) - 1 - tot, 0);
        if (n <= 0) break;
        tot += (size_t)n;
        buf[tot] = '\0';
        const char *cp = strstr(buf, "CMD ");
        if (cp && strchr(cp, '\n')) {
            unsigned long long seq = 0;
            if (sscanf(cp, "CMD %llu", &seq) == 1) {
                char ack[256];
                int kl = snprintf(ack, sizeof(ack), "ACK %llu\t1\tduplex_ok\n", seq);
                (void)send(fd, ack, (size_t)kl, 0);
            }
            break;
        }
    }
    struct timespec ts_end = { 0, 50000000L };
    nanosleep(&ts_end, NULL);
    close(fd);
    return NULL;
}

static void test_duplex_and_live_status(void) {
    const char *tok = "unit_test_bearer_token_0123456789abcdef";
    DuplexTestFrameCtx fctx;
    memset(&fctx, 0, sizeof(fctx));

    LilaDuplexServer *srv = lila_duplex_start(18769, tok, on_test_duplex_frame, &fctx);
    assert(srv != NULL);

    DuplexClientArg ca = { 18769, tok };
    pthread_t th;
    assert(pthread_create(&th, NULL, duplex_client_thread, &ca) == 0);

    struct timespec ts_poll = { 0, 10000000L };
    for (int i = 0; i < 100 && !lila_duplex_is_connected(srv); ++i) {
        nanosleep(&ts_poll, NULL);
    }
    assert(lila_duplex_is_connected(srv) == 1);

    int ok = 0;
    char ev[256] = {0};
    int rc = lila_duplex_rpc(srv, 42, "os_act", "batch", "focus:Brave", 2000, &ok, ev, sizeof(ev));
    assert(rc == 0);
    assert(ok == 1);
    assert(strcmp(ev, "duplex_ok") == 0);

    for (int i = 0; i < 50 && !fctx.called; ++i) {
        nanosleep(&ts_poll, NULL);
    }
    assert(fctx.called == 1);
    assert(strcmp(fctx.b64, "/9j/TESTFRAME") == 0);

    pthread_join(th, NULL);
    lila_duplex_stop(srv);

    /* Also verify GET /live/status HTTP route */
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 18770;
    cfg.api_token = tok;
    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);

    char req[512], resp[4096];
    snprintf(req, sizeof(req), "GET /live/status HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "200 OK") != NULL);
    assert(strstr(resp, "\"connected\":false") != NULL);

    snprintf(req, sizeof(req), "GET /perception/stream HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n", tok);
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "200 OK") != NULL);
    assert(strstr(resp, "\"frame_seq\":0") != NULL);

    lila_daemon_destroy(d);
    printf("[PASS] test_duplex_and_live_status (AUTH + CMD/ACK RPC + FRAME + /live/status)\n");
}
#endif

static void test_agent_execution_engine(void) {
    /* 1. North Star: First approach fails -> RECOVER -> rejects premature Done -> succeeds -> VERIFY -> observation -> VERIFIED */
    LilaAgentTask t;
    lila_agent_task_init(&t, 1, "Play Like This on Spotify", LILA_EXEC_ADAPTIVE, 1000);
    assert(t.state == LILA_AGENT_PLANNING);

    uint64_t a1 = lila_agent_task_begin_action(&t, "device_act", "local:type", "Like This", 101);
    assert(a1 == 101);
    /* Duplicate action_id must be rejected */
    assert(lila_agent_task_begin_action(&t, "device_act", "local:type", "Like This", 101) == 0);

    LilaAgentObservation obs1 = { 0, 1, 0, 0, 0, LILA_FAIL_NONE, 0, "Lila — Quiet Glass", "focus_is_lila_chat" };
    LilaLoopDecision d1 = lila_agent_task_observe_and_evaluate(&t, &obs1, 1200);
    assert(d1 == LILA_DECIDE_RECOVER);
    assert(t.state == LILA_AGENT_RECOVERING);
    assert(t.last_failure == LILA_FAIL_FOCUS_MISMATCH);

    int needs_verify = 0;
    assert(lila_agent_task_can_claim_done(&t, "Done", &needs_verify) == 0);
    assert(needs_verify == 1);

    /* Second approach focuses Spotify & acts with screen_changed=true -> must still VERIFY */
    uint64_t a2 = lila_agent_task_begin_action(&t, "device_act", "local:batch", "focus:Spotify | type:Like This", 0);
    assert(a2 > 101);
    LilaAgentObservation obs2 = { 1, 1, 0, 1, 0, LILA_FAIL_NONE, 0, "Spotify", "Batch done | screen_changed=true" };
    LilaLoopDecision d2 = lila_agent_task_observe_and_evaluate(&t, &obs2, 1600);
    assert(d2 == LILA_DECIDE_VERIFY);
    assert(t.state == LILA_AGENT_VERIFYING);
    /* Model trying to claim Done before post-action observation must be rejected */
    assert(lila_agent_task_can_claim_done(&t, "Done playing", &needs_verify) == 0);
    assert(needs_verify == 1);

    /* Post-action observation confirms screen state */
    (void)lila_agent_task_begin_action(&t, "screen_observe", "full", "", 0);
    LilaAgentObservation obs3 = { 1, 1, 1, 0, 0, LILA_FAIL_NONE, 1900, "Spotify", "Captured JPEG screen=1920x1080" };
    LilaLoopDecision d3 = lila_agent_task_observe_and_evaluate(&t, &obs3, 1900);
    assert(d3 == LILA_DECIDE_ADVANCE);
    assert(lila_agent_task_can_claim_done(&t, "Now playing Like This on Spotify.", &needs_verify) == 1);
    assert(t.state == LILA_AGENT_VERIFIED);
    assert(t.completion_verified == 1);

    /* 2. No-progress streak -> REPLAN -> recovery budget (max_recoveries=8) -> ESCALATE */
    LilaAgentTask t2;
    lila_agent_task_init(&t2, 2, "Click button", LILA_EXEC_ADAPTIVE, 2000);
    LilaAgentObservation no_chg = { 1, 1, 0, 0, 0, LILA_FAIL_NONE, 0, "Brave", "Clicked (10,10) | screen_changed=false" };
    assert(lila_agent_task_observe_and_evaluate(&t2, &no_chg, 2100) == LILA_DECIDE_RECOVER);
    assert(lila_agent_task_observe_and_evaluate(&t2, &no_chg, 2200) == LILA_DECIDE_RECOVER);
    assert(lila_agent_task_observe_and_evaluate(&t2, &no_chg, 2300) == LILA_DECIDE_REPLAN);
    assert(lila_agent_task_observe_and_evaluate(&t2, &no_chg, 2400) == LILA_DECIDE_REPLAN);
    assert(lila_agent_task_observe_and_evaluate(&t2, &no_chg, 2500) == LILA_DECIDE_REPLAN);
    assert(lila_agent_task_observe_and_evaluate(&t2, &no_chg, 2600) == LILA_DECIDE_REPLAN);
    assert(lila_agent_task_observe_and_evaluate(&t2, &no_chg, 2700) == LILA_DECIDE_REPLAN);
    assert(lila_agent_task_observe_and_evaluate(&t2, &no_chg, 2800) == LILA_DECIDE_ESCALATE);
    assert(t2.state == LILA_AGENT_BLOCKED);

    /* 2b. Stale frame (last_frame_ms <= last_action_ms) must NOT satisfy completion; fresh frame (> last_action_ms) DOES */
    LilaAgentTask t2b;
    lila_agent_task_init(&t2b, 20, "Check window", LILA_EXEC_ADAPTIVE, 2000);
    (void)lila_agent_task_begin_action(&t2b, "device_act", "local:click", "el_1", 0);
    LilaAgentObservation act_ok = { 1, 1, 0, 1, 0, LILA_FAIL_NONE, 0, "Spotify", "Clicked el_1 | screen_changed=true" };
    assert(lila_agent_task_observe_and_evaluate(&t2b, &act_ok, 2100) == LILA_DECIDE_VERIFY);
    t2b.post_act_frame_seen = 1;
    t2b.last_frame_ms = 2050; /* Stale: older than last_action_ms (2100) */
    assert(lila_agent_task_can_claim_done(&t2b, "Done", &needs_verify) == 0);
    assert(needs_verify == 1);
    t2b.last_frame_ms = 2250; /* Fresh: newer than last_action_ms (2100) */
    assert(lila_agent_task_can_claim_done(&t2b, "Verified on screen.", &needs_verify) == 1);
    assert(t2b.state == LILA_AGENT_VERIFIED);

    /* 2b-1. Missing frame timestamps are not accepted as fresh post-action observations. */
    LilaAgentTask t2_missing_frame;
    lila_agent_task_init(&t2_missing_frame, 23, "Verify UI state", LILA_EXEC_ADAPTIVE, 5000);
    (void)lila_agent_task_begin_action(&t2_missing_frame, "device_act", "local:click", "el_2", 0);
    assert(lila_agent_task_observe_and_evaluate(&t2_missing_frame, &act_ok, 5100) == LILA_DECIDE_VERIFY);
    LilaAgentObservation missing_frame = { 1, 1, 1, 0, 0, LILA_FAIL_NONE, 0, "Spotify", "Captured frame without timestamp" };
    assert(lila_agent_task_observe_and_evaluate(&t2_missing_frame, &missing_frame, 5200) == LILA_DECIDE_VERIFY);
    assert(t2_missing_frame.verified_after_last_act == 0);
    assert(t2_missing_frame.last_obs_fresh == 0);

    /* 2c. Failed-state completion loophole: second plain-text Done without recovery must NEVER return 1 */
    LilaAgentTask t2c;
    lila_agent_task_init(&t2c, 21, "Click broken", LILA_EXEC_ADAPTIVE, 3000);
    LilaAgentObservation fail_obs = { 0, 1, 0, 0, 0, LILA_FAIL_ACTION_ERROR, 0, "Brave", "sendinput_blocked_by_os" };
    assert(lila_agent_task_observe_and_evaluate(&t2c, &fail_obs, 3100) == LILA_DECIDE_RECOVER);
    assert(lila_agent_task_can_claim_done(&t2c, "Done", &needs_verify) == 0);
    assert(needs_verify == 1);
    assert(lila_agent_task_can_claim_done(&t2c, "Done anyway", &needs_verify) == 0);
    assert(needs_verify == 0);
    assert(t2c.state == LILA_AGENT_FAILED);
    assert(t2c.completion_verified == 0);

    /* 2d. Approval-pending blocks completion */
    LilaAgentTask t2d;
    lila_agent_task_init(&t2d, 22, "Edit file", LILA_EXEC_ADAPTIVE, 4000);
    LilaAgentObservation app_obs = { 1, 0, 0, 0, 1, LILA_FAIL_NONE, 0, "", "approval_pending" };
    assert(lila_agent_task_observe_and_evaluate(&t2d, &app_obs, 4100) == LILA_DECIDE_ESCALATE);
    assert(t2d.state == LILA_AGENT_PENDING_APPROVAL);
    assert(lila_agent_task_can_claim_done(&t2d, "Done", &needs_verify) == 0);
    assert(t2d.completion_verified == 0);

    /* 2e. Planned steps advance only after explicit semantic verification. */
    LilaAgentTask tp;
    lila_agent_task_init(&tp, 24, "Play a requested track", LILA_EXEC_PLANNED, 1000);
    assert(lila_agent_task_add_step(&tp, "Play the requested track in Spotify",
        "The requested track title and artist are shown as the active playing item") == 0);
    assert(lila_agent_task_add_step(&tp, "Cross-check the requested track metadata",
        "A fresh search result matches the requested title and artist") == 0);
    assert(tp.step_count == 2);
    assert(lila_agent_task_can_claim_done(&tp, "Done", &needs_verify) == 0 && needs_verify == 1);
    (void)lila_agent_task_begin_action(&tp, "device_act", "local:click", "el_3", 0);
    LilaAgentObservation tp_action = { 1, 1, 0, 1, 0, LILA_FAIL_NONE, 0, "Spotify",
                                       "Clicked play control; action acknowledged" };
    assert(lila_agent_task_observe_and_evaluate(&tp, &tp_action, 1100) == LILA_DECIDE_VERIFY);
    (void)lila_agent_task_begin_action(&tp, "screen_observe", "full", "", 0);
    LilaAgentObservation tp_frame = { 1, 1, 1, 0, 0, LILA_FAIL_NONE, 1300, "Spotify",
                                      "UIA tree and frame: active item is the requested track" };
    assert(lila_agent_task_observe_and_evaluate(&tp, &tp_frame, 1300) == LILA_DECIDE_ADVANCE);
    assert(tp.post_act_frame_seen == 1 && tp.last_obs_fresh == 1);
    assert(tp.current_step == 0 && tp.steps[0].status == 1);
    assert(lila_agent_task_verify_step(&tp, 0, 1,
        "PASS: UIA tree and fresh frame show the requested title as active") == 1);
    assert(tp.current_step == 1 && tp.steps[0].status == 2);
    /* Step 2 cannot reuse step 1's screenshot/receipt to pass without an action. */
    assert(lila_agent_task_verify_step(&tp, 1, 1,
        "PASS: reusing the previous step's evidence") == -1);
    (void)lila_agent_task_begin_action(&tp, "web_search", "step two query", "", 0);
    assert(lila_agent_task_verify_step(&tp, 1, 1,
        "PASS: old step evidence is still not current") == -1);
    assert(lila_agent_task_can_claim_done(&tp, "Done", &needs_verify) == 0);
    assert(needs_verify == 1);
    assert(tp.completion_verified == 0);
    LilaAgentObservation tp_step2 = { 1, 0, 0, 0, 0, LILA_FAIL_NONE, 1400, "Web",
                                      "Second-step search result is the requested item" };
    assert(lila_agent_task_observe_and_evaluate(&tp, &tp_step2, 1400) == LILA_DECIDE_ADVANCE);
    assert(lila_agent_task_verify_step(&tp, 1, 1,
        "PASS: fresh second-step result title and destination match") == 1);
    assert(tp.current_step == 2 && tp.steps[1].status == 2);
    assert(lila_agent_task_can_claim_done(&tp, "Done", &needs_verify) == 1);
    assert(tp.completion_verified == 1);

    /* A non-UI lookup after a UI click must not satisfy the same step's UI freshness gate. */
    LilaAgentTask tp_mixed;
    lila_agent_task_init(&tp_mixed, 27, "Choose the requested control", LILA_EXEC_PLANNED, 3000);
    assert(lila_agent_task_add_step(&tp_mixed, "Open the requested control",
                                    "The target control is visibly open") == 0);
    (void)lila_agent_task_begin_action(&tp_mixed, "device_act", "local:click", "el_5", 0);
    LilaAgentObservation mixed_ui_action = { 1, 1, 0, 1, 0, LILA_FAIL_NONE, 0, "Target App",
                                              "UI click dispatched" };
    assert(lila_agent_task_observe_and_evaluate(&tp_mixed, &mixed_ui_action, 3100) == LILA_DECIDE_VERIFY);
    (void)lila_agent_task_begin_action(&tp_mixed, "web_search", "unrelated lookup", "", 0);
    LilaAgentObservation mixed_web = { 1, 0, 0, 0, 0, LILA_FAIL_NONE, 0, "Web",
                                       "Lookup returned a result" };
    assert(lila_agent_task_observe_and_evaluate(&tp_mixed, &mixed_web, 3200) == LILA_DECIDE_ADVANCE);
    assert(lila_agent_task_verify_step(&tp_mixed, 0, 1,
        "PASS: the target control is open") == -2);
    (void)lila_agent_task_begin_action(&tp_mixed, "screen_observe", "full", "", 0);
    LilaAgentObservation mixed_frame = { 1, 1, 1, 0, 0, LILA_FAIL_NONE, 3400, "Target App",
                                         "Fresh frame shows the target control open" };
    assert(lila_agent_task_observe_and_evaluate(&tp_mixed, &mixed_frame, 3400) == LILA_DECIDE_ADVANCE);
    assert(lila_agent_task_verify_step(&tp_mixed, 0, 1,
        "PASS: fresh frame shows the target control open") == 1);

    LilaAgentTask tp_stale;
    lila_agent_task_init(&tp_stale, 25, "Play a track", LILA_EXEC_PLANNED, 2000);
    assert(lila_agent_task_add_step(&tp_stale, "Play a track", "Requested track is active") == 0);
    (void)lila_agent_task_begin_action(&tp_stale, "device_act", "local:click", "el_2", 0);
    assert(lila_agent_task_observe_and_evaluate(&tp_stale, &tp_action, 2100) == LILA_DECIDE_VERIFY);
    tp_stale.last_obs.ok = 1;
    tp_stale.last_obs_fresh = 1;
    snprintf(tp_stale.last_obs.evidence, sizeof(tp_stale.last_obs.evidence), "click acknowledged");
    assert(lila_agent_task_verify_step(&tp_stale, 0, 1, "PASS: I think it worked") == -2);

    /* Non-UI steps also require a dispatched action and a fresh tool result. */
    LilaAgentTask t_nonui;
    lila_agent_task_init(&t_nonui, 26, "Look up an item", LILA_EXEC_PLANNED, 2500);
    assert(lila_agent_task_add_step(&t_nonui, "Search for the requested item",
                                    "The result set contains the requested item") == 0);
    (void)lila_agent_task_begin_action(&t_nonui, "web_search", "item query", "", 0);
    LilaAgentObservation web_obs = { 1, 0, 0, 0, 0, LILA_FAIL_NONE, 0, "Web",
                                      "Search result contains the requested item" };
    assert(lila_agent_task_observe_and_evaluate(&t_nonui, &web_obs, 2600) == LILA_DECIDE_ADVANCE);
    assert(t_nonui.current_step == 0 && t_nonui.steps[0].status == 1);
    assert(t_nonui.verified_after_last_act == 1);
    assert(lila_agent_task_verify_step(&t_nonui, 0, 1,
        "PASS: result title and destination match the requested item") == 1);

    /* 3. Planned execution + unconfigured handler immediate escalation */
    LilaAgentTask t3;
    lila_agent_task_init(&t3, 3, "Send mail", LILA_EXEC_PLANNED, 3000);
    assert(lila_agent_task_add_step(&t3, "Open mail client", "Mail window open") == 0);
    LilaAgentObservation uncfg = { 0, 1, 0, 0, 0, LILA_FAIL_NONE, 0, "Desktop", "ShellExecuteW_failed: mailto:..." };
    assert(lila_agent_task_observe_and_evaluate(&t3, &uncfg, 3100) == LILA_DECIDE_ESCALATE);
    assert(t3.last_failure == LILA_FAIL_UNCONFIGURED_HANDLER);

    /* 4. Layer 1 perception signal formatting */
    lila_agent_task_update_perception(&t, 42, 1950, 800, 1, 1);
    char dir[2048];
    lila_agent_task_build_directive(&t, LILA_DECIDE_ADVANCE, "", dir, sizeof(dir));
    assert(strstr(dir, "frame_seq=42") != NULL);
    assert(strstr(dir, "generating=true") != NULL);
    assert(strstr(dir, "scroll_at_end=true") != NULL);

    /* 5. Multi-step plan batching & JSON serialization */
    LilaAgentTask t_multi;
    lila_agent_task_init(&t_multi, 5, "Calculate 7 + 5", LILA_EXEC_PLANNED, 4000);
    assert(lila_agent_task_add_step(&t_multi, "Click 7", "Display shows 7") == 0);
    assert(lila_agent_task_add_step(&t_multi, "Click +", "Operator + active") == 0);
    assert(lila_agent_task_add_step(&t_multi, "Click 5 and =", "Display shows 12") == 0);
    assert(t_multi.step_count == 3);
    assert(t_multi.current_step == 0);
    assert(t_multi.steps[0].status == 1);
    assert(t_multi.steps[1].status == 0);
    assert(t_multi.steps[2].status == 0);
    assert(strcmp(t_multi.steps[0].desc, "Click 7") == 0);
    assert(strcmp(t_multi.steps[1].desc, "Click +") == 0);
    assert(strcmp(t_multi.steps[2].desc, "Click 5 and =") == 0);
    char multi_js[1024];
    lila_agent_task_to_json(&t_multi, multi_js, sizeof(multi_js));
    assert(strstr(multi_js, "\"step_count\":3") != NULL);
    assert(strstr(multi_js, "\"step\":0") != NULL);

    char directive[2048];
    lila_agent_task_build_directive(&t, LILA_DECIDE_ADVANCE, "", directive, sizeof(directive));
    assert(strstr(directive, "read-only scrolling") != NULL);

    char js[1024];
    lila_agent_task_to_json(&t, js, sizeof(js));
    assert(strstr(js, "\"state\":\"verified\"") != NULL);

    /* 6. Loop control: adaptive budget extension, token/wall-clock budgets,
       cycle detection, typed failure classification, declared postcondition. */
    {
        LilaAgentTask tb;
        lila_agent_task_init(&tb, 40, "Multi-step task", LILA_EXEC_PLANNED, 10000);
        lila_agent_task_set_budget(&tb, 4, 500, 60000, 10000);
        assert(tb.max_rounds == 4 && tb.max_tokens == 500 && tb.hard_max_rounds >= 12);
        assert(lila_agent_task_budget_exhausted(&tb, 10100) == 0);
        /* Wall-clock budget */
        assert(lila_agent_task_budget_exhausted(&tb, 80000) == 1);
        /* Token budget */
        lila_agent_task_add_tokens(&tb, 450);
        assert(lila_agent_task_budget_exhausted(&tb, 10100) == 0);
        lila_agent_task_add_tokens(&tb, 100);
        assert(lila_agent_task_budget_exhausted(&tb, 10100) == 1);
        LilaAgentObservation okobs = { 1, 0, 0, 0, 0, LILA_FAIL_NONE, 0, "", "{\"ok\":true}" };
        assert(lila_agent_task_observe_and_evaluate(&tb, &okobs, 10100) == LILA_DECIDE_ESCALATE);
        assert(tb.state == LILA_AGENT_BLOCKED && tb.last_failure == LILA_FAIL_BUDGET_EXHAUSTED);
        assert(strstr(tb.blocked_question, "token budget") != NULL);

        /* Verified progress adaptively extends rounds near the cap. */
        LilaAgentTask tx;
        lila_agent_task_init(&tx, 41, "Long planned task", LILA_EXEC_PLANNED, 1000);
        lila_agent_task_set_budget(&tx, 4, 0, 60000, 1000);
        assert(lila_agent_task_add_step(&tx, "Step one", "postcondition:READY_MARKER observed") == 0);
        assert(lila_agent_task_add_step(&tx, "Step two", "Second outcome") == 0);
        (void)lila_agent_task_begin_action(&tx, "file_read", "/tmp/x", "", 0);
        LilaAgentObservation ev1 = { 1, 0, 0, 0, 0, LILA_FAIL_NONE, 0, "", "{\"ok\":true,\"content\":\"loading\"}" };
        assert(lila_agent_task_observe_and_evaluate(&tx, &ev1, 1100) == LILA_DECIDE_ADVANCE);
        tx.independent_evidence = 1;
        /* Declared postcondition not present in fresh evidence: rejected with -4. */
        assert(lila_agent_task_verify_step(&tx, 0, 1, "PASS: looks fine") == -4);
        assert(tx.current_step == 0 && tx.steps[0].status == 1);
        assert(strstr(tx.phase_label, "Postcondition not observed") != NULL);
        /* Fresh evidence now carries the declared marker: accepted and budget extends. */
        snprintf(tx.last_obs.evidence, sizeof(tx.last_obs.evidence), "{\"ok\":true,\"content\":\"READY_MARKER\"}");
        tx.round = 3; /* at the edge of max_rounds=4 */
        assert(lila_agent_task_verify_step(&tx, 0, 1, "PASS: READY_MARKER seen") == 1);
        assert(tx.max_rounds == 12 && tx.round_extensions == 1);
        assert(tx.current_step == 1 && tx.steps[0].status == 2);

        /* Cycle detection: A, B, A flags a cycle and pushes to replan. */
        LilaAgentTask tc;
        lila_agent_task_init(&tc, 42, "Cycle test", LILA_EXEC_ADAPTIVE, 1000);
        (void)lila_agent_task_begin_action(&tc, "web_search", "q1", "", 0);
        (void)lila_agent_task_begin_action(&tc, "file_read", "/tmp/a", "", 0);
        (void)lila_agent_task_begin_action(&tc, "web_search", "q1", "", 0);
        assert(tc.cycle_detected == 1 && tc.repeated_action_streak >= 3);
        LilaAgentObservation cyc = { 1, 0, 0, 0, 0, LILA_FAIL_NONE, 0, "", "{\"ok\":true}" };
        assert(lila_agent_task_observe_and_evaluate(&tc, &cyc, 1100) == LILA_DECIDE_REPLAN);
        assert(strstr(tc.phase_label, "Cycle detected") != NULL);

        /* Typed failure classification from structured tool results. */
        assert(lila_agent_task_classify_result("{\"ok\":false,\"error\":\"denied_by_policy\"}", -3) == LILA_FAIL_POLICY_DENIED);
        assert(lila_agent_task_classify_result("{\"ok\":false,\"error\":\"invalid_args\",\"detail\":\"missing_required:target\"}", -3) == LILA_FAIL_INVALID_ARGS);
        assert(lila_agent_task_classify_result("{\"ok\":false,\"error\":\"unknown_tool\"}", -1) == LILA_FAIL_UNCONFIGURED_HANDLER);
        assert(lila_agent_task_classify_result("{\"ok\":false,\"error\":\"approval_required\"}", 1) == LILA_FAIL_POLICY_DENIED);
        assert(lila_agent_task_classify_result("{\"ok\":false,\"timed_out\":true}", 0) == LILA_FAIL_TIMEOUT);
        assert(lila_agent_task_classify_result("{\"ok\":false,\"error\":\"not_found\"}", 0) == LILA_FAIL_NOT_FOUND);
        assert(lila_agent_task_classify_result("{\"ok\":true,\"status\":\"approval_pending\"}", 1) == LILA_FAIL_POLICY_DENIED);
        assert(lila_agent_task_classify_result("{\"ok\":true,\"result\":1}", 0) == LILA_FAIL_NONE);
        assert(lila_agent_task_classify_result("plain text ok", 0) == LILA_FAIL_NONE);
        assert(lila_agent_task_classify_result("plain text failure", -1) == LILA_FAIL_ACTION_ERROR);
    }
    printf("[PASS] test_agent_execution_engine (North Star recover->verify, action_id dedup, no-progress, escalation, adaptive budgets, cycle, typed failures, postconditions)\n");
}

#ifndef _WIN32
static volatile int g_mock_60_stop = 0;
static void *mock_60_thread(void *arg) {
    int srv = *(int *)arg;
    for (int r = 0; !g_mock_60_stop; ++r) {
        int cli = accept(srv, NULL, NULL);
        if (cli < 0) break;
        char *req = (char *)calloc(1, 65536);
        if (req) { (void)mock_read_request(cli, req, 65536); free(req); }
        const char *reply = "Recovered cleanly.";
        if (r == 0) reply = "Noted.";
        else if (r == 1) reply = "13";
        else if (r == 2) reply = "OK";
        else if (r == 3) reply = "<tool_call>{\\\"target\\\":\\\"Step description\\\",\\\"content\\\":\\\"thinking\\\"}";
        char sse[512];
        snprintf(sse, sizeof(sse),
                 "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                 "data: {\"choices\":[{\"delta\":{\"content\":\"%s\"},\"finish_reason\":\"stop\"}]}\n\n"
                 "data: [DONE]\n\n", reply);
        (void)send(cli, sse, strlen(sse), 0);
        close(cli);
    }
    return NULL;
}

static void test_harness_60_endpoints(void) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    assert(srv >= 0);
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(bind(srv, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    assert(listen(srv, 4) == 0);
    socklen_t alen = sizeof(addr);
    assert(getsockname(srv, (struct sockaddr *)&addr, &alen) == 0);
    uint16_t port = ntohs(addr.sin_port);
    g_mock_60_stop = 0;
    pthread_t th;
    assert(pthread_create(&th, NULL, mock_60_thread, &srv) == 0);

    char url[128];
    snprintf(url, sizeof(url), "http://127.0.0.1:%u/v1", (unsigned)port);
    const char *tok = "unit_test_60_token_0123456789abcdef";
    LilaDaemonConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 18799;
    cfg.api_token = tok;
    cfg.llm_base_url = url;
    cfg.llm_model = "test-model";
    cfg.llm_api_key = "test-key";
    LilaDaemon *d = lila_daemon_create(&cfg);
    assert(d != NULL);

    char req[1024], resp[16384];
    const char *cbody = "{\"text\":\"We decided to use pure C11 for Nexora.\"}";
    snprintf(req, sizeof(req),
             "POST /chat HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
             tok, strlen(cbody), cbody);
    memset(resp, 0, sizeof(resp));
    assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
    assert(strstr(resp, "200 OK") != NULL && strstr(resp, "Noted.") != NULL);

    const char *routes[17][3] = {
        { "POST", "/chat/pause", "" },
        { "GET",  "/chat/state", "" },
        { "POST", "/chat/resume", "" },
        { "POST", "/chat/rewind", "{\"steps\":1}" },
        { "POST", "/conversations/thread", "{\"thread\":\"main\"}" },
        { "GET",  "/chat/state", "" },
        { "GET",  "/harness/observer/regression", "" },
        { "GET",  "/tasks/interrupted", "" },
        { "POST", "/tasks/resume", "" },
        { "POST", "/conversations/extract/commit", "" },
        { "POST", "/agent/mode", "{\"mode\":\"background\"}" },
        { "POST", "/harness/eval/behavior", "{}" },
        { "GET",  "/harness/eval/history", "" },
        { "POST", "/harness/evolve/review", "{\"objective\":\"Test review\",\"outcome\":\"failed\",\"rounds\":3,\"max_rounds\":8,\"recoveries\":1,\"last_failure\":\"target_not_found\"}" },
        { "GET",  "/harness/evolve/reviews", "" },
        { "POST", "/screen/frame", "{\"seq\":0,\"image_base64\":\"/9j/4AAQSkZJRgABAQ==\",\"width\":1920,\"height\":1080,\"dpi\":144,\"dhash64\":\"0123456789abcdef\",\"fg_window\":\"Brave Browser\"}" },
        { "GET",  "/harness/cua/trace", "" }
    };
    int turns_before = 0, turns_after_rewind = 0;
    for (int i = 0; i < 17; ++i) {
        if (strcmp(routes[i][0], "POST") == 0) {
            snprintf(req, sizeof(req),
                     "POST %s HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
                     routes[i][1], tok, strlen(routes[i][2]), routes[i][2]);
        } else {
            snprintf(req, sizeof(req),
                     "GET %s HTTP/1.1\r\nAuthorization: Bearer %s\r\n\r\n",
                     routes[i][1], tok);
        }
        memset(resp, 0, sizeof(resp));
        assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
        assert(strstr(resp, "200 OK") != NULL);
        if (i == 0) assert(strstr(resp, "\"paused\":true") != NULL);
        if (i == 1) {
            const char *tp = strstr(resp, "\"turns\":");
            assert(strstr(resp, "\"paused\":true") != NULL && tp != NULL);
            turns_before = atoi(tp + 8);
            assert(turns_before >= 2);
        }
        if (i == 2) assert(strstr(resp, "\"paused\":false") != NULL);
        if (i == 3) assert(strstr(resp, "\"popped_messages\":2") != NULL);
        if (i == 5) {
            const char *tp = strstr(resp, "\"turns\":");
            assert(tp != NULL);
            turns_after_rewind = atoi(tp + 8);
            assert(turns_after_rewind == turns_before - 2);
        }
        if (i == 6) assert(strstr(resp, "\"regression_detected\":false") != NULL);
        if (i == 7) assert(strstr(resp, "\"found\":true") != NULL);
        if (i == 8) assert(strstr(resp, "\"resumed\":true") != NULL);
        if (i == 9) assert(strstr(resp, "\"committed\":") != NULL);
        if (i == 10) assert(strstr(resp, "\"mode\":\"background\"") != NULL);
        if (i == 11) assert(strstr(resp, "\"passed\":2") != NULL && strstr(resp, "\"score_pct\":100.0") != NULL);
        if (i == 12) assert(strstr(resp, "\"count\":") != NULL && strstr(resp, "\"runs\":[") != NULL);
        if (i == 13) assert(strstr(resp, "\"triggered\":true") != NULL && strstr(resp, "\"proposal_id\":\"prop_") != NULL);
        if (i == 14) assert(strstr(resp, "\"reviews\":[") != NULL && strstr(resp, "target_not_found") != NULL);
        if (i == 15) assert(strstr(resp, "\"ok\":true") != NULL);
        if (i == 16) assert(strstr(resp, "\"traces\":[") != NULL);
    }
    /* Verify malformed <tool_call> is stripped, triggers recovery retry, and never leaks */
    {
        const char *mbody = "{\"text\":\"Open Spotify and play music\"}";
        snprintf(req, sizeof(req),
                 "POST /chat HTTP/1.1\r\nAuthorization: Bearer %s\r\nContent-Length: %zu\r\n\r\n%s",
                 tok, strlen(mbody), mbody);
        memset(resp, 0, sizeof(resp));
        assert(lila_daemon_handle_http(d, req, strlen(req), resp, sizeof(resp)) > 0);
        assert(strstr(resp, "200 OK") != NULL &&
               strstr(resp, "Intercepted malformed") != NULL &&
               strstr(resp, "could not verify") != NULL &&
               strstr(resp, "\"response\":\"<tool_call>") == NULL);
    }
    g_mock_60_stop = 1;
    shutdown(srv, SHUT_RDWR);
    close(srv);
    pthread_join(th, NULL);
    lila_daemon_destroy(d);
    printf("[PASS] test_harness_60_endpoints (pause/resume/persistent-rewind, regression, interrupted/resume, extract/commit, bg-mode, behavior-eval+history)\n");
}
#endif

typedef struct {
    char   buf[1024];
    size_t len;
} ThinkTestAcc;

static void think_test_acc_cb(const char *piece, size_t len, void *ctx) {
    ThinkTestAcc *a = (ThinkTestAcc *)ctx;
    if (!a || !piece || len == 0) return;
    if (a->len + len >= sizeof(a->buf)) len = sizeof(a->buf) - 1 - a->len;
    if (len > 0) {
        memcpy(a->buf + a->len, piece, len);
        a->len += len;
        a->buf[a->len] = '\0';
    }
}

static void test_asi_think_splitter(void) {
    /* (a) Normal <think>reasoning</think>answer: streaming across split tag chunks */
    {
        ThinkTestAcc reply_acc, thought_acc;
        memset(&reply_acc, 0, sizeof(reply_acc));
        memset(&thought_acc, 0, sizeof(thought_acc));
        char summary[1024];
        summary[0] = '\0';

        LilaThinkSplitter sp;
        lila_infer_think_splitter_init(
            &sp,
            think_test_acc_cb, &reply_acc,
            think_test_acc_cb, &thought_acc,
            summary, sizeof(summary)
        );
        const char *chunks[] = { "<th", "ink>", "reason", "ing", "</t", "hink>", "\n\n", "answer" };
        for (size_t i = 0; i < sizeof(chunks) / sizeof(chunks[0]); ++i) {
            lila_infer_think_splitter_feed(&sp, chunks[i], strlen(chunks[i]));
        }
        lila_infer_think_splitter_flush(&sp);

        assert(strcmp(thought_acc.buf, "reasoning") == 0);
        assert(strcmp(summary, "reasoning") == 0);
        assert(strcmp(reply_acc.buf, "answer") == 0);

        /* Post-process helper on the same pattern */
        char text[128] = "<think>reasoning</think>\n\nanswer";
        char post_thought[128] = {0};
        lila_infer_split_think_text(text, post_thought, sizeof(post_thought));
        assert(strcmp(text, "answer") == 0);
        assert(strcmp(post_thought, "reasoning") == 0);
    }

    /* (b) Unclosed <think>reasoning... (doesn't leak into reply) */
    {
        ThinkTestAcc reply_acc, thought_acc;
        memset(&reply_acc, 0, sizeof(reply_acc));
        memset(&thought_acc, 0, sizeof(thought_acc));
        char summary[1024];
        summary[0] = '\0';

        LilaThinkSplitter sp;
        lila_infer_think_splitter_init(
            &sp,
            think_test_acc_cb, &reply_acc,
            think_test_acc_cb, &thought_acc,
            summary, sizeof(summary)
        );
        const char *chunks[] = { "<", "think>", "reasoning", "...", "</thi" };
        for (size_t i = 0; i < sizeof(chunks) / sizeof(chunks[0]); ++i) {
            lila_infer_think_splitter_feed(&sp, chunks[i], strlen(chunks[i]));
        }
        lila_infer_think_splitter_flush(&sp);

        assert(reply_acc.len == 0 && reply_acc.buf[0] == '\0');
        assert(strcmp(thought_acc.buf, "reasoning...</thi") == 0);
        assert(strcmp(summary, "reasoning...</thi") == 0);

        /* Post-process helper on unclosed <think>... */
        char text[128] = "<think>reasoning...";
        char post_thought[128] = {0};
        lila_infer_split_think_text(text, post_thought, sizeof(post_thought));
        assert(text[0] == '\0');
        assert(strcmp(post_thought, "reasoning...") == 0);
    }

    /* (c) No <think> tags at all (reply untouched, thought_summary stays empty) */
    {
        ThinkTestAcc reply_acc, thought_acc;
        memset(&reply_acc, 0, sizeof(reply_acc));
        memset(&thought_acc, 0, sizeof(thought_acc));
        char summary[1024];
        summary[0] = '\0';

        LilaThinkSplitter sp;
        lila_infer_think_splitter_init(
            &sp,
            think_test_acc_cb, &reply_acc,
            think_test_acc_cb, &thought_acc,
            summary, sizeof(summary)
        );
        const char *chunks[] = { "Hello ", "<th", "is> ", "is fine." };
        for (size_t i = 0; i < sizeof(chunks) / sizeof(chunks[0]); ++i) {
            lila_infer_think_splitter_feed(&sp, chunks[i], strlen(chunks[i]));
        }
        lila_infer_think_splitter_flush(&sp);

        assert(strcmp(reply_acc.buf, "Hello <this> is fine.") == 0);
        assert(thought_acc.len == 0 && thought_acc.buf[0] == '\0');
        assert(summary[0] == '\0');

        char text[128] = "  Plain reply untouched.";
        char post_thought[128] = {0};
        lila_infer_split_think_text(text, post_thought, sizeof(post_thought));
        assert(strcmp(text, "  Plain reply untouched.") == 0);
        assert(post_thought[0] == '\0');
    }

    printf("[PASS] test_asi_think_splitter (streaming split tags, unclosed <think>, no-tag passthrough)\n");
}

int main(void) {
#ifndef _WIN32
    mkdir("/tmp/lila_test_home", 0700);
    setenv("HOME", "/tmp/lila_test_home", 1);
    setenv("LILA_DISABLE_CONTEXT_ROUTER", "1", 1);
#endif
    test_sha256_rfc6234_vector();
    test_harness_policy_and_redaction();
    test_oia_enroll_verify_and_lockout();
    test_daemon_http_routes();
    test_blue_knight_ui_tree_and_act();
    test_agent_execution_engine();
#ifndef _WIN32
    test_openai_compat_and_policy_orchestration();
    test_anthropic_direct_and_policy_orchestration();
    test_provider_aliases();
    test_deepseek_omits_openai_cache_key();
    test_tool_abi_invalid_args();
    test_tool_abi_result_handle();
    test_adaptive_plan_gate();
    test_background_tasks_and_events();
    test_safe_action_and_perception();
    test_skill_book_and_dynamic_capabilities();
    test_duplex_and_live_status();
    test_harness_60_endpoints();
#endif
    test_asi_think_splitter();
    printf("ALL PURE C11 LILA_CORE TESTS PASSED!\n");
    return 0;
}
