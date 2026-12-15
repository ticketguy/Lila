#!/usr/bin/env bash
set -u
DIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_quartz_static_pin"
LBIN="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
Q8="/mnt/c/Workstation/AI-Models/Language/Qwen/AtomicChat-Qwen3.8-27B-Uncensored/Qwen3.8-27B-Uncensored-Q8_0.gguf"
Q4="/tmp/qwen38_27b_q4_0.gguf"

gcc -O2 -Wall -Wextra -std=c11 -D_GNU_SOURCE -o "$DIR/proc_io_wrap" "$DIR/proc_io_wrap.c" || exit 1

df -BG /mnt/c /
avail=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc '0-9')
echo "C_AVAIL_G=${avail:-0}"
if [ "${avail:-0}" -lt 18 ]; then
  echo "LOW_DISK_C: ${avail:-0}G"
  exit 1
fi

if [ ! -f "$Q4" ]; then
  echo "=== Quantizing Q8_0 -> Q4_0 ($Q4) ==="
  flock /tmp/asi_bench.lock "$LBIN/llama-quantize" --allow-requantize "$Q8" "$Q4" Q4_0 2 \
    > "$DIR/llama_quantize.log" 2>&1
  qrc=$?
  echo "QUANTIZE_RC=$qrc"
  if [ $qrc -ne 0 ]; then
    tail -n 30 "$DIR/llama_quantize.log"
    exit 1
  fi
fi
ls -lh "$Q4"

echo "=== Evicting page cache on $Q4 ==="
python3 - <<'PY'
import os
fd = os.open("/tmp/qwen38_27b_q4_0.gguf", os.O_RDONLY)
try:
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
finally:
    os.close(fd)
PY

echo "=== Running llama-bench --mmap B=1 (n=8) inside 5G cgroup (MemorySwapMax=0) ==="
flock /tmp/asi_bench.lock \
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 \
  "$DIR/proc_io_wrap" \
  "$LBIN/llama-bench" \
  -m "$Q4" -lm mmap --repack 0 --no-warmup -o json \
  -t 2 -p 0 -n 8 -r 1 \
  > "$DIR/llama_5g_n8.json" 2> "$DIR/llama_5g_n8.err"
lrc=$?
echo "LLAMA_5G_RC=$lrc"
cat "$DIR/llama_5g_n8.json"
cat "$DIR/llama_5g_n8.err"
