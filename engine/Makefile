# Lila Inference Engine — Build System
UNAME_M := $(shell uname -m)
UNAME_S := $(shell uname -s)
CC := gcc
CFLAGS := -O3 -march=native -Wall -Wextra -std=c11 -pthread -fopenmp
LDFLAGS := -lm -lpthread -fopenmp
ifeq ($(UNAME_S),Linux)
    LDFLAGS += -Wl,-z,noexecstack
endif

ifeq ($(UNAME_M),x86_64)
    ASM := nasm
    ASMFLAGS := -f elf64
    ARCH_DIR := x86_64
    CFLAGS += -mavx2 -mfma -mf16c
else ifneq ($(filter $(UNAME_M),aarch64 arm64),)
    ASM := as
    ASMFLAGS :=
    ARCH_DIR := arm64
endif

# Sources
KERN_SRC := $(wildcard kernels/$(ARCH_DIR)/*.S)
KERN_OBJ := $(KERN_SRC:.S=.o)
RT_SRC := runtime/model.c runtime/inference.c runtime/attention.c \
           runtime/transformer.c runtime/tokenizer.c runtime/detect.c \
           runtime/dispatch.c
RT_OBJ := $(RT_SRC:.c=.o)
CLI_SRC := interface/cli.c
CLI_OBJ := $(CLI_SRC:.c=.o)
ASI_SRC := asi/asi_runtime.c asi/asi_cli.c asi/lilavm.c asi/asi_ed25519.c asi/asi_v2.c asi/asi_arch.c asi/asi_dense.c asi/lila_lm_head_candidate.c asi/lila_asi.c asi/asi_grammar_sparse.c asi/e05_bridge.c asi/asi_state_centric.c asi/asi_kernels.c asi/asi_graph.c asi/asi_pairing.c asi/asi_vision.c asi/asi_tokenizer.c
ASI_OBJ := $(ASI_SRC:.c=.o)
ASI_V2_LIB_SRC := asi/asi_ed25519.c asi/asi_v2.c asi/asi_arch.c asi/asi_dense.c asi/lila_lm_head_candidate.c asi/lila_asi.c asi/asi_grammar_sparse.c asi/e05_bridge.c asi/asi_state_centric.c asi/asi_kernels.c asi/asi_graph.c asi/asi_pairing.c asi/asi_vision.c asi/asi_tokenizer.c
ASI_V2_LIB_OBJ := $(ASI_V2_LIB_SRC:.c=.o)

.PHONY: all clean test test-v2 lila-asi lila-asi-cli liblila-asi portable windows arm64 mcu bench-roofline claim-check native-bench bench-strict

# Wave 2B: zero-dependency C++17 streaming converter (GGUF / Safetensors / Raw manifest -> .asi v2)
CXX := g++
CXXFLAGS := -O3 -Wall -Wextra -std=c++17

asi-convert: tools/asi_convert.cpp asi/asi_v2.h asi/asi_graph_v2.h
	$(CXX) $(CXXFLAGS) -fopenmp -I asi/ tools/asi_convert.cpp -o $@
	@echo "\n✅ Built ./asi-convert (v2.7 Two-Path RAM-aware GGUF + Safetensors + Raw -> .asi v2, streaming <128 MiB RAM)"

lila-asi-quartz: tools/lila_asi_quartz.c asi/asi_graph_vm.o asi/asi_planner.o asi/asi_telemetry.o $(ASI_V2_LIB_OBJ)
	$(CC) $(CFLAGS) -D_GNU_SOURCE -I runtime/ -I asi/ tools/lila_asi_quartz.c asi/asi_graph_vm.o asi/asi_planner.o asi/asi_telemetry.o $(ASI_V2_LIB_OBJ) -o $@ $(LDFLAGS)
	@echo "\n✅ Built ./lila-asi-quartz (ASI v2.7 Quartz Adaptive Pinning + ASIG0002 VM + Wafer-Stream)"

BENCH_PYTHON ?= python3
NATIVE_BENCH_ARGS ?= --fetch

all: lila-engine lila-asi-cli liblila-asi

lila-engine: $(KERN_OBJ) $(RT_OBJ) $(CLI_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)
	@echo "\n✅ Built lila-engine for $(UNAME_M)"
	@echo "   Run: ./lila-engine model.lila"

lila-asi: $(KERN_OBJ) $(RT_OBJ) $(ASI_OBJ) asi/libasi_v2.so asi/liblila_asi.so
	$(CC) $(CFLAGS) -o $@ $(KERN_OBJ) $(RT_OBJ) $(ASI_OBJ) $(LDFLAGS)
	@echo "\n✅ Built lila-asi for $(UNAME_M)"

lila-asi-cli: asi/asi_v2_cli.c $(ASI_V2_LIB_OBJ)
	$(CC) $(CFLAGS) -D_GNU_SOURCE -I runtime/ -I asi/ asi/asi_v2_cli.c $(ASI_V2_LIB_OBJ) -o $@ $(LDFLAGS)
	@echo "\n✅ Built standalone C11 CLI: ./lila-asi-cli for $(UNAME_M)"

liblila-asi: asi/liblila_asi.so asi/liblila_asi_candidate.so asi/libasi_v2.so

asi/liblila_asi_candidate.so: $(ASI_V2_LIB_SRC) asi/asi_v2.h asi/asi_vision.h asi/asi_kernels.h asi/asi_graph.h asi/asi_pairing.h asi/asi_ed25519.h asi/asi_platform.h asi/asi_cpu.h asi/asi_arch.h asi/asi_dense.h asi/lila_lm_head_candidate.h asi/lila_asi.h asi/asi_tokenizer.h asi/asi_grammar_sparse.h asi/asi_state_centric.h asi/asi_sc_internal.h runtime/q4k.h
	$(CC) $(CFLAGS) -fPIC -shared -D_GNU_SOURCE -o $@ $(ASI_V2_LIB_SRC) -I runtime/ -I asi/ $(LDFLAGS)
	@echo "\n✅ Built asi/liblila_asi_candidate.so (integrated ASI v2.7: Quartz + Wafer-Stream + Q4_0x2 + Sieve + Dense + E05 + E06 + Vision V1-V8 + E07) for $(UNAME_M)"

asi/liblila_asi.so: asi/liblila_asi_candidate.so
	cp -f asi/liblila_asi_candidate.so asi/liblila_asi.so

asi/libasi_v2.so: asi/asi_v2.c asi/asi_ed25519.c asi/asi_v2.h asi/asi_ed25519.h asi/asi_platform.h
	$(CC) $(CFLAGS) -fPIC -shared -D_GNU_SOURCE -o $@ asi/asi_v2.c asi/asi_ed25519.c -I asi/

PORTABLE_BASE_FLAGS := -O3 -Wall -Wextra -std=c11 -pthread -fopenmp -D_GNU_SOURCE -I runtime/ -I asi/

portable: asi/liblila_asi_portable_scalar.so asi/liblila_asi_portable_avx2.so asi/libasi_v2.so lila-asi-cli-portable
	@echo "\n✅ Built Phase 6 portable Linux libraries + CLI (scalar & x86-64-v3)"

asi/liblila_asi_portable_scalar.so: $(ASI_V2_LIB_SRC) asi/*.h runtime/q4k.h
	$(CC) -O3 -march=x86-64 -Wall -Wextra -std=c11 -pthread -fopenmp -fPIC -shared -D_GNU_SOURCE -I runtime/ -I asi/ -o $@ $(ASI_V2_LIB_SRC) $(LDFLAGS)

asi/liblila_asi_portable_avx2.so: $(ASI_V2_LIB_SRC) asi/*.h runtime/q4k.h
	$(CC) -O3 -march=x86-64-v3 -Wall -Wextra -std=c11 -pthread -fopenmp -fPIC -shared -D_GNU_SOURCE -I runtime/ -I asi/ -o $@ $(ASI_V2_LIB_SRC) $(LDFLAGS)

lila-asi-cli-portable: asi/asi_v2_cli.c $(ASI_V2_LIB_SRC) asi/*.h runtime/q4k.h
	$(CC) -O3 -march=x86-64 -Wall -Wextra -std=c11 -pthread -fopenmp -D_GNU_SOURCE -I runtime/ -I asi/ asi/asi_v2_cli.c $(ASI_V2_LIB_SRC) -o $@ $(LDFLAGS)

windows:
	$(BENCH_PYTHON) build_windows.py

arm64 mcu:
	$(BENCH_PYTHON) build_arm64.py

asi/%.o: asi/%.c asi/*.h runtime/q4k.h
	$(CC) $(CFLAGS) -D_GNU_SOURCE -c -o $@ $< -I runtime/ -I asi/

kernels/$(ARCH_DIR)/%.o: kernels/$(ARCH_DIR)/%.S
ifeq ($(UNAME_M),x86_64)
	$(ASM) $(ASMFLAGS) -o $@ $<
else
	$(ASM) $(ASMFLAGS) -o $@ $<
endif

runtime/%.o: runtime/%.c
	$(CC) $(CFLAGS) -c -o $@ $< -I runtime/

interface/%.o: interface/%.c
	$(CC) $(CFLAGS) -c -o $@ $< -I runtime/

test: lila-engine
	./lila-engine --test

test-v2: $(ASI_V2_LIB_OBJ) tests/test_asi_v2.c
	python3 tests/test_asi_v2.py /tmp/test_v2.asi
	$(CC) $(CFLAGS) -D_GNU_SOURCE -I runtime/ -I asi/ tests/test_asi_v2.c $(ASI_V2_LIB_OBJ) -o /tmp/test_asi_v2 $(LDFLAGS)
	/tmp/test_asi_v2 /tmp/test_v2.asi

tests/bench_roofline: tests/bench_roofline.c $(ASI_V2_LIB_OBJ) asi/asi_v2.h asi/asi_arch.h asi/asi_dense.h asi/lila_lm_head_candidate.h asi/lila_asi.h asi/asi_pool.h runtime/q4k.h
	$(CC) $(CFLAGS) -D_GNU_SOURCE -I runtime/ -I asi/ tests/bench_roofline.c $(ASI_V2_LIB_OBJ) -o $@ $(LDFLAGS)

bench-roofline: tests/bench_roofline
	./tests/bench_roofline $(ARGS)

native-bench:
	$(BENCH_PYTHON) bench/build_native.py $(NATIVE_BENCH_ARGS)

bench-strict: native-bench
	$(BENCH_PYTHON) tests/bench_strict_bar.py $(ARGS)

claim-check:
	@if [ -x /home/ticket/workspaces/lila/environment/.venv/bin/python ]; then \
		/home/ticket/workspaces/lila/environment/.venv/bin/python tests/claim_check.py $(ARGS); \
	else \
		python3 tests/claim_check.py $(ARGS); \
	fi

clean:
	rm -f lila-engine lila-asi lila-asi-cli asi-convert asi/liblila_asi.so asi/libasi_v2.so tests/bench_roofline $(KERN_OBJ) $(RT_OBJ) $(CLI_OBJ) $(ASI_OBJ) asi/asi_v2_cli.o
