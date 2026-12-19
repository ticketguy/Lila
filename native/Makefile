CC ?= gcc
ZIG ?= $(HOME)/.local/share/lila/toolchains/zig-linux-x86_64-0.13.0/zig
CFLAGS := -O3 -std=c11 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L
ASAN_FLAGS := -O1 -g -std=c11 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -fsanitize=address,undefined
LDFLAGS := -lpthread -ldl

MOD_SRCS  := lila_hub/lila_hub.c lila_sandbox/lila_sandbox.c lila_system/lila_system.c lila_capabilities/lila_capabilities.c lila_harness/lila_harness.c lila_sensa/lila_sensa.c lila_core/lila_personality.c lila_core/lila_runtime_lock.c
CORE_SRCS := lila_core/lila_policy.c lila_core/lila_oia.c lila_core/lila_asi_bridge.c lila_core/lila_inference.c lila_core/lila_tasks.c lila_core/lila_act.c lila_core/lila_skills.c lila_core/lila_tls.c lila_core/lila_mcp.c lila_core/lila_duplex.c lila_core/lila_live.c lila_core/lila_agent_loop.c lila_core/lila_daemon.c $(MOD_SRCS)
UI_SRCS   := lila_island/lila_ui_state.c

.PHONY: all cli win32 relay test asan clean

all: lila-daemon-c11 lila-cli lila-relay

lila-relay: lila_relay/lila_relay.c
	$(CC) $(CFLAGS) lila_relay/lila_relay.c -o lila-relay -lpthread

lila-daemon-c11: $(CORE_SRCS) lila_hal.h
	$(CC) $(CFLAGS) -DLILA_DAEMON_MAIN $(CORE_SRCS) -o lila-daemon-c11 $(LDFLAGS)

lila-cli: lila_core/lila_cli.c lila_core/lila_mcp.c lila_core/lila_asi_bridge.c lila_core/lila_policy.c lila_core/lila_oia.c $(MOD_SRCS) lila_hal.h
	$(CC) $(CFLAGS) lila_core/lila_cli.c lila_core/lila_mcp.c lila_core/lila_asi_bridge.c lila_core/lila_policy.c lila_core/lila_oia.c $(MOD_SRCS) -o lila-cli $(LDFLAGS)

win32: lila_island.exe

lila_island.exe: lila_island/lila_island_win32.c lila_island/lila_island_render.c lila_island/lila_island_render.h lila_island/lila_gdip.h lila_island/lila_schannel.c lila_island/lila_schannel.h lila_island/lila_ui_state.c lila_island/lila_ui_state.h lila_island/lila_qr.c lila_island/lila_qr.h lila_island/lila_companion_srv.c lila_island/lila_companion_srv.h lila_companion_web.h lila_core/lila_oia.c lila_core/lila_oia.h lila_core/lila_act.h
	$(ZIG) cc -target x86_64-windows-gnu -O3 -std=c11 -Wall -Wextra -Werror -Wl,--subsystem,windows \
		lila_island/lila_island_win32.c lila_island/lila_island_render.c lila_island/lila_schannel.c lila_island/lila_ui_state.c lila_island/lila_qr.c lila_island/lila_companion_srv.c lila_core/lila_oia.c \
		-o lila_island.exe -lgdi32 -luser32 -lshell32 -lcomdlg32 -ladvapi32 -lcrypt32 -lsecur32 -lws2_32 -lwinmm -lole32 -loleaut32 -luuid -lm

test_lila_core: lila_core/test_lila_core.c $(CORE_SRCS)
	$(CC) $(CFLAGS) lila_core/test_lila_core.c $(CORE_SRCS) -o test_lila_core $(LDFLAGS)

test_lila_modules: test_lila_modules.c lila_core/lila_policy.c lila_core/lila_oia.c $(MOD_SRCS)
	$(CC) $(CFLAGS) test_lila_modules.c lila_core/lila_policy.c lila_core/lila_oia.c $(MOD_SRCS) -o test_lila_modules $(LDFLAGS)

test_lila_ui_state: lila_island/test_lila_ui_state.c lila_island/lila_qr.c $(UI_SRCS)
	$(CC) $(CFLAGS) lila_island/test_lila_ui_state.c lila_island/lila_qr.c $(UI_SRCS) -o test_lila_ui_state -lm

test_lila_core_asan: lila_core/test_lila_core.c $(CORE_SRCS)
	$(CC) $(ASAN_FLAGS) lila_core/test_lila_core.c $(CORE_SRCS) -o test_lila_core_asan $(LDFLAGS)

test_lila_modules_asan: test_lila_modules.c lila_core/lila_policy.c lila_core/lila_oia.c $(MOD_SRCS)
	$(CC) $(ASAN_FLAGS) test_lila_modules.c lila_core/lila_policy.c lila_core/lila_oia.c $(MOD_SRCS) -o test_lila_modules_asan $(LDFLAGS)

test_lila_ui_state_asan: lila_island/test_lila_ui_state.c lila_island/lila_qr.c $(UI_SRCS)
	$(CC) $(ASAN_FLAGS) lila_island/test_lila_ui_state.c lila_island/lila_qr.c $(UI_SRCS) -o test_lila_ui_state_asan -lm

test: all test_lila_core test_lila_modules test_lila_ui_state
	./test_lila_core
	./test_lila_modules
	./test_lila_ui_state

asan: test_lila_core_asan test_lila_modules_asan test_lila_ui_state_asan
	ASAN_OPTIONS=detect_leaks=1 ./test_lila_core_asan
	ASAN_OPTIONS=detect_leaks=1 ./test_lila_modules_asan
	ASAN_OPTIONS=detect_leaks=1 ./test_lila_ui_state_asan

clean:
	rm -f lila-daemon-c11 lila-cli lila-relay test_lila_core test_lila_modules test_lila_ui_state test_lila_core_asan test_lila_modules_asan test_lila_ui_state_asan
