#!/usr/bin/env bash
set -u
DIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline"
MODEL="/mnt/c/Workstation/AI-Models/Language/Qwen/AtomicChat-Qwen3.8-27B-Uncensored/Qwen3.8-27B-Uncensored-Q8_0.gguf"

flock /tmp/asi_bench.lock taskset -c 0,2 \
  /usr/bin/time -v timeout 900 \
  "$DIR/llama.cpp/build/bin/llama-bench" \
  -m "$MODEL" \
  -lm mmap --repack 0 --no-warmup --progress \
  -t 2 -p 0 -n 2 -r 1 \
  > "$DIR/arm_a_bench_v2.txt" 2> "$DIR/arm_a_bench_v2_err.txt"
rc=$?
echo "ARM_A_N2_RC=$rc"

if [ $rc -eq 124 ]; then
  echo "=== -n 2 timed out at 900s; retrying once with -n 1 ==="
  flock /tmp/asi_bench.lock taskset -c 0,2 \
    /usr/bin/time -v timeout 900 \
    "$DIR/llama.cpp/build/bin/llama-bench" \
    -m "$MODEL" \
    -lm mmap --repack 0 --no-warmup --progress \
    -t 2 -p 0 -n 1 -r 1 \
    > "$DIR/arm_a_bench_n1.txt" 2> "$DIR/arm_a_bench_n1_err.txt"
  rc2=$?
  echo "ARM_A_N1_RC=$rc2"
fi
