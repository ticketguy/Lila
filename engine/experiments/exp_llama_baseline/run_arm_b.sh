#!/usr/bin/env bash
set -u
DIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline"
MODEL="/tmp/qwen38_27b_q4_0.gguf"

if [ ! -f "$MODEL" ]; then
  echo "MISSING_MODEL: $MODEL"
  exit 1
fi

echo "=== Evict page cache for $MODEL ==="
python3 - <<'PY'
import os
p = "/tmp/qwen38_27b_q4_0.gguf"
fd = os.open(p, os.O_RDONLY)
try:
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
finally:
    os.close(fd)
print("fadvise DONTNEED ok")
PY

sdd_before=$(awk '{print $3}' /sys/block/sdd/stat)
echo "SDD_SECTORS_BEFORE=$sdd_before"

flock /tmp/asi_bench.lock taskset -c 0,2 \
  /usr/bin/time -v timeout 900 \
  "$DIR/llama.cpp/build/bin/llama-bench" \
  -m "$MODEL" \
  -lm mmap --repack 0 --no-warmup --progress \
  -t 2 -p 0 -n 4 -r 1 \
  > "$DIR/arm_b_bench.txt" 2> "$DIR/arm_b_bench_err.txt"
bench_rc=$?

sdd_after=$(awk '{print $3}' /sys/block/sdd/stat)
sdd_bytes=$(( (sdd_after - sdd_before) * 512 ))
echo "ARM_B_BENCH_RC=$bench_rc SDD_SECTORS_AFTER=$sdd_after SDD_BYTES_BENCH=$sdd_bytes"

echo "=== Evict page cache before llama-cli sanity check ==="
python3 - <<'PY'
import os
p = "/tmp/qwen38_27b_q4_0.gguf"
fd = os.open(p, os.O_RDONLY)
try:
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
finally:
    os.close(fd)
print("fadvise DONTNEED ok")
PY

cli_sdd_before=$(awk '{print $3}' /sys/block/sdd/stat)
flock /tmp/asi_bench.lock taskset -c 0,2 \
  /usr/bin/time -v timeout 600 \
  "$DIR/llama.cpp/build/bin/llama-cli" \
  -m "$MODEL" \
  -lm mmap --no-repack --no-warmup -st -t 2 -c 128 --temp 0 -n 4 \
  -p "Explain how CPU caches work:" < /dev/null \
  > "$DIR/arm_b_cli_out.txt" 2> "$DIR/arm_b_cli_err.txt"
cli_rc=$?
cli_sdd_after=$(awk '{print $3}' /sys/block/sdd/stat)
cli_sdd_bytes=$(( (cli_sdd_after - cli_sdd_before) * 512 ))
echo "ARM_B_CLI_RC=$cli_rc SDD_BYTES_CLI=$cli_sdd_bytes"
