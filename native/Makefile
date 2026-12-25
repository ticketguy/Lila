CC ?= gcc
ZIG ?= $(HOME)/.local/share/lila/toolchains/zig-linux-x86_64-0.13.0/zig
CFLAGS := -O3 -std=c11 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L
ASAN_FLAGS := -O1 -g -std=c11 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -fsanitize=address,undefined
LDFLAGS := -lpthread -ldl -lm

MOD_SRCS  := lila_hub/lila_hub.c lila_sandbox/lila_sandbox.c lila_system/lila_system.c lila_capabilities/lila_capabilities.c lila_harness/lila_harness.c lila_harness/lila_registry.c lila_harness/lila_catalog.c lila_harness/lila_handlers.c lila_harness/lila_ui_frame.c lila_harness/lila_tokens.c lila_harness/lila_ledger.c lila_sensa/lila_sensa.c lila_core/lila_personality.c lila_mcp_client/lila_mcp_client.c lila_conversation/lila_conversation.c lila_core/lila_transcript.c lila_core/lila_runtime_lock.c lila_runtime/rt_sha256.c lila_ember/lila_ember.c lila_release/lila_release.c lila_evolve/lila_evolve.c lila_replay/lila_replay.c
CORE_SRCS := lila_core/lila_policy.c lila_core/lila_oia.c lila_core/lila_asi_bridge.c lila_core/lila_inference.c lila_core/lila_tasks.c lila_core/lila_act.c lila_core/lila_skills.c lila_core/lila_tls.c lila_core/lila_mcp.c lila_core/lila_duplex.c lila_core/lila_live.c lila_core/lila_agent_loop.c lila_core/lila_daemon.c $(MOD_SRCS)
UI_SRCS   := lila_island/lila_ui_state.c
RUNTIME_SRCS := lila_runtime/rt_sha256.c
MEMORY_SRCS  := lila_memory/lila_memory.c lila_memory/lila_memory_md.c $(RUNTIME_SRCS)
HARNESS_CORE_SRCS := lila_core/lila_transcript.c lila_harness/lila_registry.c $(RUNTIME_SRCS)
UI_FRAME_SRCS := lila_harness/lila_ui_frame.c $(RUNTIME_SRCS)
EMBER_SRCS := lila_ember/lila_ember.c $(RUNTIME_SRCS)

.PHONY: all cli win32 relay test asan clean test-memory test-harness-core test-catalog test-ui-frame test-ember test-eval test-evolve test-replay test-new

all: lila-daemon-c11 lila-cli lila-relay

lila-relay: lila_relay/lila_relay.c
	$(CC) $(CFLAGS) lila_relay/lila_relay.c -o lila-relay -lpthread

lila-daemon-c11: $(CORE_SRCS) lila_hal.h
	$(CC) $(CFLAGS) -DLILA_DAEMON_MAIN $(CORE_SRCS) -o lila-daemon-c11 $(LDFLAGS)

lila-cli: lila_core/lila_cli.c lila_core/lila_mcp.c lila_core/lila_asi_bridge.c lila_core/lila_policy.c lila_core/lila_oia.c lila_core/lila_tls.c $(MOD_SRCS) lila_hal.h
	$(CC) $(CFLAGS) lila_core/lila_cli.c lila_core/lila_mcp.c lila_core/lila_asi_bridge.c lila_core/lila_policy.c lila_core/lila_oia.c lila_core/lila_tls.c $(MOD_SRCS) -o lila-cli $(LDFLAGS)

win32: lila_island.exe

lila_island.exe: lila_island/lila_island_win32.c lila_island/lila_island_render.c lila_island/lila_island_render.h lila_island/lila_gdip.h lila_island/lila_schannel.c lila_island/lila_schannel.h lila_island/lila_ui_state.c lila_island/lila_ui_state.h lila_island/lila_qr.c lila_island/lila_qr.h lila_island/lila_companion_srv.c lila_island/lila_companion_srv.h lila_companion_web.h lila_core/lila_oia.c lila_core/lila_oia.h lila_core/lila_act.h
	$(ZIG) cc -target x86_64-windows-gnu -O3 -std=c11 -Wall -Wextra -Werror -Wl,--subsystem,windows \
		lila_island/lila_island_win32.c lila_island/lila_island_render.c lila_island/lila_schannel.c lila_island/lila_ui_state.c lila_island/lila_qr.c lila_island/lila_companion_srv.c lila_core/lila_oia.c \
		-o lila_island.exe -lgdi32 -luser32 -lshell32 -lcomdlg32 -ladvapi32 -lcrypt32 -lsecur32 -lws2_32 -lwinmm -lole32 -loleaut32 -luuid -lm

test_lila_core: lila_core/test_lila_core.c $(CORE_SRCS)
	$(CC) $(CFLAGS) lila_core/test_lila_core.c $(CORE_SRCS) -o test_lila_core $(LDFLAGS)

test_lila_ui_state: lila_island/test_lila_ui_state.c lila_island/lila_qr.c $(UI_SRCS)
	$(CC) $(CFLAGS) lila_island/test_lila_ui_state.c lila_island/lila_qr.c $(UI_SRCS) -o test_lila_ui_state -lm

test_lila_memory: $(MEMORY_SRCS) lila_memory/test_lila_memory.c
	$(CC) $(CFLAGS) $(MEMORY_SRCS) lila_memory/test_lila_memory.c -o test_lila_memory -lm

test_lila_harness_core: $(HARNESS_CORE_SRCS) test_lila_harness_core.c
	$(CC) $(CFLAGS) $(HARNESS_CORE_SRCS) test_lila_harness_core.c -o test_lila_harness_core

test_lila_catalog: lila_harness/lila_catalog.c lila_harness/lila_registry.c $(RUNTIME_SRCS) test_lila_catalog.c
	$(CC) $(CFLAGS) lila_harness/lila_catalog.c lila_harness/lila_registry.c $(RUNTIME_SRCS) test_lila_catalog.c -o test_lila_catalog

test-catalog: test_lila_catalog
	./test_lila_catalog

test_lila_ui_frame: $(UI_FRAME_SRCS) test_lila_ui_frame.c
	$(CC) $(CFLAGS) $(UI_FRAME_SRCS) test_lila_ui_frame.c -o test_lila_ui_frame

test-ui-frame: test_lila_ui_frame
	./test_lila_ui_frame

test_lila_conversation: lila_conversation/lila_conversation.c lila_conversation/test_lila_conversation.c
	$(CC) $(CFLAGS) -I. lila_conversation/lila_conversation.c lila_conversation/test_lila_conversation.c -o test_lila_conversation

test_lila_mcp_client: lila_mcp_client/lila_mcp_client.c lila_core/lila_tls.c test_lila_mcp_client.c
	$(CC) $(CFLAGS) -I. lila_mcp_client/lila_mcp_client.c lila_core/lila_tls.c test_lila_mcp_client.c -o test_lila_mcp_client -lpthread -ldl

test_lila_ember: $(EMBER_SRCS) lila_ember/test_lila_ember.c
	$(CC) $(CFLAGS) $(EMBER_SRCS) lila_ember/test_lila_ember.c -o test_lila_ember -lm

test-ember: test_lila_ember
	./test_lila_ember
	./test_lila_mcp_client

EVOLVE_SRCS := lila_evolve/lila_evolve.c lila_release/lila_release.c lila_sandbox/lila_sandbox.c $(RUNTIME_SRCS)

test_lila_evolve: $(EVOLVE_SRCS) lila_evolve/test_lila_evolve.c
	$(CC) $(CFLAGS) -I. $(EVOLVE_SRCS) lila_evolve/test_lila_evolve.c -o test_lila_evolve -lm

test-evolve: test_lila_evolve
	./test_lila_evolve

REPLAY_SRCS := lila_replay/lila_replay.c lila_harness/lila_ledger.c $(RUNTIME_SRCS)

test_lila_replay: $(REPLAY_SRCS) lila_replay/test_lila_replay.c
	$(CC) $(CFLAGS) -I. $(REPLAY_SRCS) lila_replay/test_lila_replay.c -o test_lila_replay

test-replay: test_lila_replay
	./test_lila_replay

test-memory: test_lila_memory
	./test_lila_memory

test-harness-core: test_lila_harness_core
	./test_lila_harness_core

test-new: test_lila_memory test_lila_harness_core test_lila_catalog test_lila_ui_frame test_lila_ember test_lila_mcp_client test_lila_conversation test_harness_eval test_lila_evolve test_lila_replay
	./test_lila_memory
	./test_lila_harness_core
	./test_lila_catalog
	./test_lila_ui_frame
	./test_lila_ember
	./test_lila_mcp_client
	./test_lila_conversation
	./test_harness_eval
	./test_lila_evolve
	./test_lila_replay

EVAL_SRCS := lila_harness/lila_registry.c lila_harness/lila_catalog.c lila_harness/lila_handlers.c lila_sandbox/lila_sandbox.c lila_runtime/rt_hal_posix.c lila_harness/lila_tokens.c lila_harness/lila_ledger.c lila_harness/lila_ui_frame.c $(RUNTIME_SRCS)

test_harness_eval: $(EVAL_SRCS) evals/harness_eval.c
	$(CC) $(CFLAGS) -I. $(EVAL_SRCS) evals/harness_eval.c -o test_harness_eval

test-eval: test_harness_eval
	./test_harness_eval

test_lila_core_asan: lila_core/test_lila_core.c $(CORE_SRCS)
	$(CC) $(ASAN_FLAGS) lila_core/test_lila_core.c $(CORE_SRCS) -o test_lila_core_asan $(LDFLAGS)

test_lila_ui_state_asan: lila_island/test_lila_ui_state.c lila_island/lila_qr.c $(UI_SRCS)
	$(CC) $(ASAN_FLAGS) lila_island/test_lila_ui_state.c lila_island/lila_qr.c $(UI_SRCS) -o test_lila_ui_state_asan -lm

test: all test_lila_core test_lila_ui_state
	./test_lila_core
	./test_lila_ui_state

asan: test_lila_core_asan test_lila_ui_state_asan
	ASAN_OPTIONS=detect_leaks=1 ./test_lila_core_asan
	ASAN_OPTIONS=detect_leaks=1 ./test_lila_ui_state_asan

clean:
	rm -f lila-daemon-c11 lila-cli lila-relay test_lila_core test_lila_modules test_lila_ui_state test_lila_core_asan test_lila_modules_asan test_lila_ui_state_asan test_lila_memory test_lila_harness_core test_lila_catalog test_lila_ui_frame test_lila_ember test_lila_mcp_client test_lila_conversation test_harness_eval test_lila_evolve test_lila_replay
