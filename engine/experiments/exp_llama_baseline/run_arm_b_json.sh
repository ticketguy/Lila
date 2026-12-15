#!/usr/bin/env bash
set -u
DIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline"
MODEL="/tmp/qwen38_27b_q4_0.gguf"

python3 - <<'PY'
import os
p = "/tmp/qwen38_27b_q4_0.gguf"
fd = os.open(p, os.O_RDONLY)
try:
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
finally:
    os.close(fd)
PY

sdd_before=$(awk '{print $3}' /sys/block/sdd/stat)
echo "SDD_BEFORE=$sdd_before"

flock /tmp/asi_bench.lock taskset -c 0,2 \
  /usr/bin/time -v timeout 900 \
  "$DIR/llama.cpp/build/bin/llama-bench" \
  -m "$MODEL" \
  -lm mmap --repack 0 --no-warmup -o json \
  -t 2 -p 0 -n 4 -r 1 \
  > "$DIR/arm_b_bench_json.json" 2> "$DIR/arm_b_bench_json_err.txt"
rc=$?

sdd_after=$(awk '{print $3}' /sys/block/sdd/stat)
sdd_bytes=$(( (sdd_after - sdd_before) * 512 ))
echo "ARM_B_JSON_RC=$rc SDD_AFTER=$sdd_after SDD_BYTES=$sdd_bytes"
