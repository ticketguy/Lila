CC ?= gcc
CFLAGS_AVX2 = -std=c11 -O3 -mavx2 -mfma -Wall -Wextra -Werror -pthread
CFLAGS_SCALAR = -std=c11 -O3 -Wall -Wextra -Werror -pthread
LDFLAGS = -lm

.PHONY: all run clean

all: exp_s1_tile_profiler exp_s1_tile_profiler_scalar

exp_s1_tile_profiler: exp_s1_tile_profiler.c
	$(CC) $(CFLAGS_AVX2) $< -o $@ $(LDFLAGS)

exp_s1_tile_profiler_scalar: exp_s1_tile_profiler.c
	$(CC) $(CFLAGS_SCALAR) $< -o $@ $(LDFLAGS)

run: exp_s1_tile_profiler
	./exp_s1_tile_profiler --size-mib 512 --ms 500 --min-ops 128 --csv exp_s1_results.csv

clean:
	rm -f exp_s1_tile_profiler exp_s1_tile_profiler_scalar
