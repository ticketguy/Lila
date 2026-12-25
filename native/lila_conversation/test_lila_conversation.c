/*
 * test_lila_conversation.c — tests for persistent conversation events & context
 */
#include "lila_conversation/lila_conversation.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#else
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static int g_pass = 0, g_fail = 0;
#define CHECK(c, l) do { if (c) { g_pass++; printf("  PASS  %s\n", l); } else { g_fail++; printf("  FAIL  %s (%s:%d)\n", l, __FILE__, __LINE__); } } while (0)

static uint64_t now_ms(void) { return (uint64_t)time(NULL) * 1000ULL; }

static void rm_tree(const char *path) {
#ifndef _WIN32
    DIR *dp = opendir(path);
    if (!dp) { remove(path); return; }
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        char sub[600];
        snprintf(sub, sizeof(sub), "%s/%s", path, de->d_name);
        struct stat st;
        if (stat(sub, &st) == 0 && S_ISDIR(st.st_mode)) rm_tree(sub);
        else remove(sub);
    }
    closedir(dp);
    remove(path);
#else
    (void)path;
#endif
}

int main(void) {
    char root[200];
    snprintf(root, sizeof(root), "_lila_conv_test_%llu", (unsigned long long)now_ms());
    rm_tree(root);
    char err[64] = {0};
    LilaConvStore *s = lila_conv_open(root, err, sizeof(err));
    CHECK(s != NULL && lila_conv_count(s) == 0, "store opens empty");
    if (!s) return 1;

    char id[LILA_CONV_EVENT_ID_CAP];
    uint64_t t = now_ms();
    CHECK(lila_conv_append(s, "lila-dev", "sess-1", "user", "Let's continue the harness fixes for Lila.",
                           "Lila", "harness", "", "", "", t, id) == 0 && id[0], "append user event");
    CHECK(lila_conv_append(s, "lila-dev", "sess-1", "assistant", "We decided the registry dispatcher must be the single gate for every tool call.",
                           "Lila", "harness", "", "", "", t + 1, NULL) == 0, "append assistant decision event");
    CHECK(lila_conv_append(s, "lila-dev", "sess-1", "tool", "exit 0", "Lila", "harness", "sandbox_run", "pytest", "ok", t + 2, NULL) == 0,
          "append tool result event");
    CHECK(lila_conv_append(s, "lila-dev", "sess-1", "user", "I prefer plain English always, and never print secrets.",
                           "Lila", "style", "", "", "", t + 3, NULL) == 0, "append preference user event");
    CHECK(lila_conv_append(s, "asi-research", "sess-2", "user", "New inference optimization uses speculative KV cache reuse across layers.",
                           "Lila", "inference", "", "", "", t + 4, id) == 0 && id[0], "append other thread event");
    CHECK(lila_conv_append(s, "asi-research", "sess-2", "assistant", "We decided the ASI visualizer should consume Telemetry ABI and Control ABI separately.",
                           "Lila", "inference", "", "", "", t + 5, NULL) == 0, "append other thread decision");
    CHECK(lila_conv_append(s, "personal", "sess-3", "user", "What's the weather today?",
                           "", "", "", "", "", t + 6, NULL) == 0, "append unrelated personal event");
    CHECK(lila_conv_count(s) == 7, "seven events in memory");

    char buf[8192];
    int n = lila_conv_threads_json(s, buf, sizeof(buf));
    CHECK(n > 0 && strstr(buf, "\"thread_id\":\"lila-dev\"") && strstr(buf, "\"thread_id\":\"asi-research\"") &&
          strstr(buf, "\"thread_id\":\"personal\""), "threads listing shows all threads");

    n = lila_conv_events_json(s, "lila-dev", 20, buf, sizeof(buf));
    CHECK(n > 0 && strstr(buf, "Let's continue the harness fixes") && strstr(buf, "\"tool\":\"sandbox_run\"") &&
          !strstr(buf, "weather today"), "events JSON filters by thread");

    n = lila_conv_history_json(s, "lila-dev", 100, buf, sizeof(buf));
    CHECK(n > 0 && strstr(buf, "\"role\":\"user\"") && strstr(buf, "\"role\":\"assistant\"") &&
          strstr(buf, "Let's continue the harness fixes") && !strstr(buf, "sandbox_run"),
          "per-thread UI history returns only user/assistant turns");

    n = lila_conv_reconstruct_context(s, "lila-dev", "Could we use that inference optimization here?", 400, buf, sizeof(buf));
    CHECK(n > 0 && strstr(buf, "[CONVERSATION CONTEXT thread=lila-dev]") &&
          strstr(buf, "registry dispatcher") && strstr(buf, "\"") == NULL, "context includes recent thread events");
    CHECK(strstr(buf, "[RELATED FROM OTHER THREADS]") != NULL && strstr(buf, "asi-research") &&
          strstr(buf, "speculative KV cache reuse"), "cross-thread semantic recall retrieves relevant other thread");
    CHECK(strstr(buf, "weather today") == NULL, "unrelated thread stays out of context");

    n = lila_conv_search_json(s, "speculative KV cache optimization", "lila-dev", 5, buf, sizeof(buf));
    CHECK(n > 0 && strstr(buf, "\"thread_id\":\"asi-research\"") && strstr(buf, "speculative KV cache") &&
          !strstr(buf, "thread_id\":\"lila-dev\""), "cross-thread chat search finds other session and excludes active");
    n = lila_conv_search_json(s, "weather", NULL, 5, buf, sizeof(buf));
    CHECK(n > 0 && strstr(buf, "\"thread_id\":\"personal\""), "search without exclusion can read any session chat");

    n = lila_conv_extract_candidates(s, "lila-dev", 4, buf, sizeof(buf));
    CHECK(n > 0 && strstr(buf, "\"kind\":\"decision\"") && strstr(buf, "\"kind\":\"preference\"") &&
          strstr(buf, "\"source_event\":\"evt_"), "memory extraction candidates found with provenance");
    CHECK(strstr(buf, "metadata") == NULL && strstr(buf, "weather") == NULL, "no unrelated candidates");

    /* context chunk APIs */
    CHECK(lila_conv_append(s, "chunk-t", "sess", "user", "Check Spotify", "task", "ctx_0001", "", "", "active", 100, NULL) == 0, "append chunk 1 user");
    CHECK(lila_conv_upsert_chunk_summary(s, "chunk-t", "sess", "ctx_0001", "Spotify Playback", "task", "failed", "Play failed") == 0, "upsert chunk 1 summary");
    CHECK(lila_conv_append(s, "chunk-t", "sess", "user", "What is 9*9", "chat", "ctx_0002", "", "", "active", 101, NULL) == 0, "append chunk 2 user");
    CHECK(lila_conv_upsert_chunk_summary(s, "chunk-t", "sess", "ctx_0002", "Quick Math", "chat", "done", "9*9=81") == 0, "upsert chunk 2 summary");
    LilaConvChunk ck[8];
    int nck = lila_conv_list_chunks(s, "chunk-t", ck, 8);
    CHECK(nck == 2 && strcmp(ck[0].id, "ctx_0001") == 0 && strcmp(ck[0].kind, "task") == 0 &&
          strcmp(ck[1].id, "ctx_0002") == 0 && strcmp(ck[1].title, "Quick Math") == 0, "list chunks returns both tagged chunks");
    n = lila_conv_chunks_json(s, "chunk-t", buf, sizeof(buf));
    CHECK(n > 0 && strstr(buf, "Spotify Playback") && strstr(buf, "Quick Math"), "chunks json serializes");

    int before = lila_conv_count(s);
    lila_conv_close(s);
    s = lila_conv_open(root, err, sizeof(err));
    CHECK(s != NULL && lila_conv_count(s) == before, "events persist and reload after restart");
    n = lila_conv_events_json(s, "asi-research", 20, buf, sizeof(buf));
    CHECK(n > 0 && strstr(buf, "Telemetry ABI") && strstr(buf, "speculative KV cache"), "reloaded events keep metadata and content");
    lila_conv_close(s);

    /* raw log is append-only JSONL with one event per line */
    char logpath[300];
    snprintf(logpath, sizeof(logpath), "%s/events.jsonl", root);
    FILE *f = fopen(logpath, "rb");
    int lines = 0;
    if (f) { char line[8192]; while (fgets(line, sizeof(line), f)) lines++; fclose(f); }
    CHECK(lines == before, "raw events.jsonl retains every event line");

    rm_tree(root);
    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
