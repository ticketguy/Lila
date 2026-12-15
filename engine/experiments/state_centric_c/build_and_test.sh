#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EXP_DIR="$ROOT_DIR/engine/experiments/state_centric_c"
BUILD_DIR="$EXP_DIR/build"
ASI_DIR="$ROOT_DIR/engine/asi"
RT_DIR="$ROOT_DIR/engine/runtime"

mkdir -p "$BUILD_DIR"

COMMON_SRCS=(
    "$ASI_DIR/asi_v2.c"
    "$ASI_DIR/asi_dense.c"
    "$ASI_DIR/lila_lm_head_candidate.c"
    "$EXP_DIR/src/asi_arch_sc.c"
    "$EXP_DIR/src/lila_asi_sc.c"
    "$EXP_DIR/src/asi_state_centric.c"
)

INCLUDES=(
    "-I$EXP_DIR/include"
    "-I$EXP_DIR/src"
    "-I$ASI_DIR"
    "-I$RT_DIR"
)

echo "=== [1/3] Building optimized liblila_asi_state_centric.so ==="
gcc -O3 -march=native -mavx2 -mfma -mf16c -Wall -Wextra -std=c11 -pthread -fopenmp \
    -fPIC -shared -D_GNU_SOURCE \
    "${INCLUDES[@]}" \
    "${COMMON_SRCS[@]}" \
    -o "$BUILD_DIR/liblila_asi_state_centric.so" \
    -lm -lpthread -fopenmp -Wl,-z,noexecstack \
    2>&1 | tee "$BUILD_DIR/lib_build.log"

echo "=== [2/3] Building ASan + UBSan + LSan test_state_centric ==="
gcc -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined,leak \
    -march=native -mavx2 -mfma -mf16c -Wall -Wextra -std=c11 -pthread -fopenmp \
    -D_GNU_SOURCE \
    "${INCLUDES[@]}" \
    "$EXP_DIR/tests/test_state_centric.c" \
    "${COMMON_SRCS[@]}" \
    -o "$BUILD_DIR/test_state_centric_asan" \
    -lm -lpthread -fopenmp \
    2>&1 | tee "$BUILD_DIR/asan_build.log"

echo "=== [3/3] Running test_state_centric_asan on /tmp/qwen35_0.8b.asi ==="
ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:strict_string_checks=1" \
UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1" \
    "$BUILD_DIR/test_state_centric_asan" /tmp/qwen35_0.8b.asi /tmp/e06_sc_test \
    2>&1 | tee "$BUILD_DIR/test_state_centric_asan.log"
