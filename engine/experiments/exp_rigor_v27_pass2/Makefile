CC := gcc
V27_DIR := ../exp_v27_stack/layer23_vm_planner
TEL_DIR := ../exp_v27_stack/telemetry
CFLAGS := -O3 -march=native -Wall -Wextra -std=c11 -pthread -fopenmp -mavx2 -mfma -mf16c -D_GNU_SOURCE \
	-I. -Ifix_08b/runtime -Ifix_08b/asi -I$(V27_DIR) -I../exp_v27_stack/include -I$(TEL_DIR)/include -I$(V27_DIR)/engine_v27/asi -I$(V27_DIR)/engine_v27/runtime
LDFLAGS := -lm -lpthread -fopenmp -Wl,-z,noexecstack

ENG_OBJS := \
	$(V27_DIR)/engine_v27/asi/asi_v2.o \
	$(V27_DIR)/engine_v27/asi/asi_ed25519.o \
	$(V27_DIR)/engine_v27/asi/lila_lm_head_candidate.o \
	$(V27_DIR)/engine_v27/asi/asi_tokenizer.o \
	$(V27_DIR)/engine_v27/asi/lila_asi.o \
	$(V27_DIR)/engine_v27/asi/asi_arch.o \
	$(V27_DIR)/engine_v27/asi/asi_dense.o \
	$(V27_DIR)/engine_v27/asi/asi_grammar_sparse.o \
	$(V27_DIR)/engine_v27/asi/e05_bridge.o \
	$(V27_DIR)/engine_v27/asi/asi_state_centric.o \
	$(V27_DIR)/engine_v27/asi/asi_kernels.o \
	$(V27_DIR)/engine_v27/asi/asi_graph.o \
	$(V27_DIR)/engine_v27/asi/asi_pairing.o \
	$(V27_DIR)/engine_v27/asi/asi_vision.o \
	$(TEL_DIR)/build/asi_telemetry.o

all: exp_p2_ppl

exp_p2_ppl.o: exp_p2_ppl.c asi_graph_vm.h asi_planner.h
	$(CC) $(CFLAGS) -c -o $@ $<

exp_p2_ppl: exp_p2_ppl.o asi_graph_vm.o asi_planner.o
	$(CC) $(CFLAGS) -o $@ $^ $(ENG_OBJS) $(LDFLAGS)

asi_graph_vm.o: asi_graph_vm.c asi_graph_vm.h
	$(CC) $(CFLAGS) -c -o $@ $<

asi_planner.o: asi_planner.c asi_planner.h asi_graph_vm.h
	$(CC) $(CFLAGS) -c -o $@ $<

exp_quartz_bench.o: exp_quartz_bench.c asi_graph_vm.h asi_planner.h
	$(CC) $(CFLAGS) -c -o $@ $<

exp_quartz_bench: exp_quartz_bench.o asi_graph_vm.o asi_planner.o
	$(CC) $(CFLAGS) -o $@ $^ $(ENG_OBJS) $(LDFLAGS)

exp_rigor_27b_spec.o: exp_rigor_27b_spec.c asi_graph_vm.h asi_planner.h
	$(CC) $(CFLAGS) -c -o $@ $<

exp_rigor_27b_spec: exp_rigor_27b_spec.o asi_graph_vm.o asi_planner.o
	$(CC) $(CFLAGS) -o $@ $^ $(ENG_OBJS) $(LDFLAGS)

clean:
	rm -f asi_graph_vm.o asi_planner.o exp_quartz_bench.o exp_quartz_bench