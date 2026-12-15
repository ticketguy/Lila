CC := gcc
ASI_DIR := ../../asi
RT_DIR := ../../runtime
BUILD_DIR := build

CFLAGS_COMMON := -std=c11 -Wall -Wextra -D_GNU_SOURCE -Iinclude -I$(ASI_DIR) -I$(RT_DIR)
CFLAGS_OPT := $(CFLAGS_COMMON) -O3 -march=native -mavx2 -mfma -mf16c -pthread -fopenmp
CFLAGS_ASAN := $(CFLAGS_COMMON) -O2 -g -march=native -mavx2 -mfma -mf16c -Wno-unknown-pragmas -fno-omit-frame-pointer -fsanitize=address,undefined

LDFLAGS_OPT := -lm -lpthread -fopenmp -Wl,-z,noexecstack
LDFLAGS_ASAN := -lm -lpthread -fsanitize=address,undefined

ASI_OBJS := $(ASI_DIR)/asi_v2.o $(ASI_DIR)/asi_arch.o $(ASI_DIR)/asi_dense.o $(ASI_DIR)/lila_lm_head_candidate.o $(ASI_DIR)/lila_asi.o

.PHONY: all test-asan bench clean

all: $(BUILD_DIR)/test_grammar_sparse_head_asan $(BUILD_DIR)/bench_qwen35_toolcall

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_grammar_sparse_head_asan: src/asi_grammar_sparse.c include/asi_grammar_sparse.h tests/test_grammar_sparse_head.c | $(BUILD_DIR)
	$(CC) $(CFLAGS_ASAN) -o $@ src/asi_grammar_sparse.c tests/test_grammar_sparse_head.c $(LDFLAGS_ASAN)

$(BUILD_DIR)/bench_qwen35_toolcall: src/asi_grammar_sparse.c include/asi_grammar_sparse.h tests/bench_qwen35_toolcall.c $(ASI_OBJS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_OPT) -o $@ src/asi_grammar_sparse.c tests/bench_qwen35_toolcall.c $(ASI_OBJS) -Wl,--wrap=lila_lhc_forward_pool $(LDFLAGS_OPT)

test-asan: $(BUILD_DIR)/test_grammar_sparse_head_asan
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./$(BUILD_DIR)/test_grammar_sparse_head_asan | tee $(BUILD_DIR)/test_grammar_sparse_head_asan.log

bench: $(BUILD_DIR)/bench_qwen35_toolcall
	./$(BUILD_DIR)/bench_qwen35_toolcall /tmp/qwen35_0.8b.asi $(BUILD_DIR)/bench_qwen35_toolcall.json $(BUILD_DIR)/bench_qwen35_toolcall.csv | tee $(BUILD_DIR)/bench_qwen35_toolcall.log

clean:
	rm -rf $(BUILD_DIR)
