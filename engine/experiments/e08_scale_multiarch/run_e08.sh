#!/usr/bin/env bash
set -euo pipefail

DIR="/home/ticket/workspaces/lila/source/engine/experiments/e08_scale_multiarch"
cd "$DIR"

mkdir -p bin

CFLAGS_COMMON="-std=c11 -Wall -Wextra -Werror -pthread"
LDFLAGS_COMMON="-lm -pthread"

echo "[1/3] Compiling Native AVX2/FMA/F16C builds (-O3 -march=native)..."
for name in exp8a_paged_kv exp8b_univ_sieve exp8c_moe_stream exp8d_tok_rope exp8e_ultrascale_stream; do
    gcc $CFLAGS_COMMON -O3 -march=native "${name}.c" -o "bin/${name}_avx2" $LDFLAGS_COMMON
done

echo "[2/3] Compiling Portable Scalar C11 builds (-O3 -march=x86-64)..."
for name in exp8a_paged_kv exp8b_univ_sieve exp8c_moe_stream exp8d_tok_rope exp8e_ultrascale_stream; do
    gcc $CFLAGS_COMMON -O3 -march=x86-64 "${name}.c" -o "bin/${name}_scalar" $LDFLAGS_COMMON
done

echo "[3/3] Compiling ASan + UBSan builds (-O1 -g -fsanitize=address,undefined)..."
for name in exp8a_paged_kv exp8b_univ_sieve exp8c_moe_stream exp8d_tok_rope exp8e_ultrascale_stream; do
    gcc $CFLAGS_COMMON -O1 -g -march=native -fsanitize=address,undefined -fno-omit-frame-pointer \
        "${name}.c" -o "bin/${name}_asan" $LDFLAGS_COMMON
done

echo "All 12 binaries compiled cleanly with zero warnings!"
