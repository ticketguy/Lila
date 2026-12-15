/*
 * lila_cli.c — Standalone Pure C11 Terminal CLI for Lila (replaces `lila.py`)
 *
 * Usage:
 *   ./lila-cli                       # Interactive terminal chat on ASI v2.6
 *   ./lila-cli -p "Hello Lila"       # One-shot prompt
 *   ./lila-cli --status              # Show C11 Hub, Sandbox, and Sentinel host status
 */

#include "lila_asi_bridge.h"
#include "lila_personality.h"
#include "../lila_hub/lila_hub.h"
#include "../lila_sandbox/lila_sandbox.h"
#include "../lila_system/lila_system.h"
#include "../lila_hal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

uint64_t lila_hal_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)(ts.tv_nsec / 1000000L);
}

int lila_hal_random_bytes(uint8_t *out, size_t len) {
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f) return -1;
    size_t got = fread(out, 1, len, f);
    fclose(f);
    return (got == len) ? 0 : -1;
}

static void on_tok(const char *piece, size_t len, void *ctx) {
    (void)ctx;
    fwrite(piece, 1, len, stdout);
    fflush(stdout);
}

int main(int argc, char **argv) {
    const char *prompt = NULL;
    int status_only = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--status") == 0) status_only = 1;
        else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("lila-cli (Pure C11)\n"
                   "  --status             Print C11 Hub, Sandbox & Sentinel status\n"
                   "  -p \"<text>\"          Run one-shot prompt on ASI v2.6\n"
                   "  (no args)            Interactive terminal chat\n");
            return 0;
        }
    }

    if (status_only) {
        LilaHostIsolation iso;
        lila_sandbox_assess_host(&iso);
        LilaSentinelSnapshot snap;
        lila_sentinel_collect("/", &snap);
        char sb[512], sn[512];
        lila_sandbox_status_json(&iso, sb, sizeof(sb));
        lila_sentinel_json(&snap, sn, sizeof(sn));
        printf("Sandbox : %s\nSentinel: %s\n", sb, sn);
        return 0;
    }

    const char *lib_path   = getenv("LILA_ASI_LIB");
    const char *model_path = getenv("LILA_ASI_PATH");
    if (!lib_path || !lib_path[0])
        lib_path = "/home/ticket/workspaces/lila/source/engine/asi/liblila_asi.so";
    if (!model_path || !model_path[0])
        model_path = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";

    LilaAsiBridgeConfig acfg = { lib_path, model_path, 2048u, 2u };
    char err[256] = {0};
    LilaAsiBridge *asi = lila_asi_bridge_open(&acfg, err, sizeof(err));
    if (!asi) {
        fprintf(stderr, "Failed to open ASI model: %s\n", err);
        return 1;
    }

    char reply[8192];
    LilaAsiGenStats st;
    if (prompt) {
        lila_asi_bridge_chat(asi, prompt, 256u, 0.55f, NULL, on_tok, NULL, reply, sizeof(reply), &st);
        printf("\n[%.1f tok/s | %u tokens]\n", st.tok_per_sec, st.gen_tokens);
        lila_asi_bridge_close(asi);
        return 0;
    }

    printf("Lila C11 CLI (%s) — type 'exit' to quit.\n", lila_asi_bridge_model_name(asi));
    char line[2048];
    for (;;) {
        printf("\nYou: ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        line[strcspn(line, "\r\n")] = '\0';
        if (!line[0]) continue;
        if (strcmp(line, "exit") == 0 || strcmp(line, "quit") == 0) break;
        printf("Lila: ");
        fflush(stdout);
        lila_asi_bridge_chat(asi, line, 256u, 0.55f, NULL, on_tok, NULL, reply, sizeof(reply), &st);
        printf("\n");
    }

    lila_asi_bridge_close(asi);
    return 0;
}
