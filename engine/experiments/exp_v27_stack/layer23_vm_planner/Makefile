CC := gcc
CFLAGS := -O3 -march=native -Wall -Wextra -std=c11 -pthread -fopenmp -mavx2 -mfma -mf16c -D_GNU_SOURCE -I. -I../include -Iengine_v27/asi -Iengine_v27/runtime
LDFLAGS := -lm -lpthread -fopenmp -Wl,-z,noexecstack

ENG_OBJS := \
	engine_v27/asi/asi_v2.o \
	engine_v27/asi/asi_ed25519.o \
	engine_v27/asi/lila_lm_head_candidate.o \
	engine_v27/asi/asi_tokenizer.o \
	engine_v27/asi/lila_asi.o \
	engine_v27/asi/asi_arch.o \
	engine_v27/asi/asi_dense.o \
	engine_v27/asi/asi_grammar_sparse.o \
	engine_v27/asi/e05_bridge.o \
	engine_v27/asi/asi_state_centric.o \
	engine_v27/asi/asi_kernels.o \
	engine_v27/asi/asi_graph.o \
	engine_v27/asi/asi_pairing.o \
	engine_v27/asi/asi_vision.o

all: asi-v27-vm-cli

asi_graph_vm.o: asi_graph_vm.c asi_graph_vm.h ../include/asi_graph_v2.h
	$(CC) $(CFLAGS) -c -o $@ $<

asi_planner.o: asi_planner.c asi_planner.h asi_graph_vm.h ../include/asi_graph_v2.h
	$(CC) $(CFLAGS) -c -o $@ $<

asi_v27_vm_cli.o: asi_v27_vm_cli.c asi_graph_vm.h asi_planner.h
	$(CC) $(CFLAGS) -c -o $@ $<

asi-v27-vm-cli: asi_v27_vm_cli.o asi_graph_vm.o asi_planner.o $(ENG_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -f asi_graph_vm.o asi_planner.o asi_v27_vm_cli.o asi-v27-vm-cli
