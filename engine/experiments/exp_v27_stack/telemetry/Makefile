CC := gcc
CFLAGS := -O3 -march=native -Wall -Wextra -Werror=implicit-function-declaration -std=c11 -pthread -fopenmp -mavx2 -mfma -mf16c -D_GNU_SOURCE -fPIC
INCLUDES := -Iinclude -I../include -I../layer23_vm_planner -I../layer23_vm_planner/engine_v27/asi -I../layer23_vm_planner/engine_v27/runtime
LDFLAGS := -lm -lpthread -fopenmp -Wl,-z,noexecstack

ENG_DIR := ../layer23_vm_planner/engine_v27/asi
VM_DIR  := ../layer23_vm_planner
BLD     := build

ENG_SRCS := \
	$(ENG_DIR)/asi_v2.c \
	$(ENG_DIR)/asi_ed25519.c \
	$(ENG_DIR)/lila_lm_head_candidate.c \
	$(ENG_DIR)/asi_tokenizer.c \
	$(ENG_DIR)/lila_asi.c \
	$(ENG_DIR)/asi_arch.c \
	$(ENG_DIR)/asi_dense.c \
	$(ENG_DIR)/asi_grammar_sparse.c \
	$(ENG_DIR)/e05_bridge.c \
	$(ENG_DIR)/asi_state_centric.c \
	$(ENG_DIR)/asi_kernels.c \
	$(ENG_DIR)/asi_graph.c \
	$(ENG_DIR)/asi_pairing.c \
	$(ENG_DIR)/asi_vision.c

ENG_OBJS := $(patsubst $(ENG_DIR)/%.c,$(BLD)/%.o,$(ENG_SRCS))

VM_OBJS := \
	$(BLD)/asi_graph_vm.o \
	$(BLD)/asi_planner.o

TEL_OBJS := \
	$(BLD)/asi_telemetry.o

CTRL_OBJS := \
	$(BLD)/asi_control.o

.PHONY: all stage1 stage2 stage3 stage4 clean

all: stage1

stage1: $(BLD)/liblila_asi_v27_tel.so $(BLD)/test_stage1_lifecycle

$(BLD):
	mkdir -p $(BLD)

$(BLD)/asi_telemetry.o: src/asi_telemetry.c include/asi_telemetry.h | $(BLD)
	$(CC) $(CFLAGS) $(INCLUDES) -c -o $@ $<

$(BLD)/asi_control.o: src/asi_control.c include/asi_control.h include/asi_telemetry.h | $(BLD)
	$(CC) $(CFLAGS) $(INCLUDES) -c -o $@ $<

$(BLD)/asi_graph_vm.o: $(VM_DIR)/asi_graph_vm.c $(VM_DIR)/asi_graph_vm.h ../include/asi_graph_v2.h include/asi_telemetry.h | $(BLD)
	$(CC) $(CFLAGS) $(INCLUDES) -c -o $@ $<

$(BLD)/asi_planner.o: $(VM_DIR)/asi_planner.c $(VM_DIR)/asi_planner.h $(VM_DIR)/asi_graph_vm.h include/asi_telemetry.h | $(BLD)
	$(CC) $(CFLAGS) $(INCLUDES) -c -o $@ $<

$(BLD)/%.o: $(ENG_DIR)/%.c | $(BLD)
	$(CC) $(CFLAGS) $(INCLUDES) -c -o $@ $<

$(BLD)/liblila_asi_v27_tel.so: $(TEL_OBJS) $(ENG_OBJS) $(VM_OBJS)
	$(CC) $(CFLAGS) -shared -o $@ $^ $(LDFLAGS)

$(BLD)/test_stage1_lifecycle: tests/test_stage1_lifecycle.c $(BLD)/liblila_asi_v27_tel.so
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ $< -L$(BLD) -llila_asi_v27_tel -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)

$(BLD)/test_stage2_layers_sieve: tests/test_stage2_layers_sieve.c $(BLD)/liblila_asi_v27_tel.so
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ $< -L$(BLD) -llila_asi_v27_tel -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)

$(BLD)/test_stage3_spec_anchor: tests/test_stage3_spec_anchor.c $(BLD)/liblila_asi_v27_tel.so
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ $< -L$(BLD) -llila_asi_v27_tel -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)

$(BLD)/test_stage4_parity_bench: tests/test_stage4_parity_bench.c $(BLD)/liblila_asi_v27_tel.so
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ $< -L$(BLD) -llila_asi_v27_tel -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)

$(BLD)/asi-control-host: src/asi_control_host.c $(CTRL_OBJS) $(BLD)/liblila_asi_v27_tel.so
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ src/asi_control_host.c $(CTRL_OBJS) -L$(BLD) -llila_asi_v27_tel -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)

stage2: stage1 $(BLD)/test_stage2_layers_sieve
stage3: stage2 $(BLD)/test_stage3_spec_anchor
stage4: stage3 $(BLD)/test_stage4_parity_bench $(BLD)/asi-control-host

clean:
	rm -rf $(BLD)
