#!/usr/bin/env bash
set -u
RDIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27"
LBIN="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
Q4="/tmp/qwen38_27b_q4_0.gguf"
M27="/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi"

make -C "$RDIR" || exit 1

echo "=== 1. llama.cpp --mmap Q4_0 Cold Load + pp64 (5G cgroup) ==="
python3 - <<'PY'
import os
fd = os.open("/tmp/qwen38_27b_q4_0.gguf", os.O_RDONLY)
try:
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
finally:
    os.close(fd)
PY

flock /tmp/asi_bench.lock \
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 \
  "$RDIR/proc_io_wrap" \
  "$LBIN/llama-bench" \
  -m "$Q4" -lm mmap --repack 0 --no-warmup -o json \
  -t 2 -p 64 -n 0 -r 1 \
  > "$RDIR/llama_pp64.json" 2> "$RDIR/llama_pp64.err"
echo "LLAMA_PP64_RC=$?"
cat "$RDIR/llama_pp64.json"
cat "$RDIR/llama_pp64.err"

echo "=== 2. ASI Quartz+Wafer (--pin-mb 3200, batch=16) Cold Load + pp64 (5G cgroup) ==="
P64=$(python3 -c "print(','.join(['9707']*64))")
flock /tmp/asi_bench.lock \
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 \
  "$RDIR/exp_quartz_bench" \
  --model "$M27" --ram-budget-mb 5120 --pin-mb 3200 \
  --threads 2 --batch 16 --n-tokens 0 --prompt-tokens "$P64" --cold-start \
  > "$RDIR/asi_pp64.txt" 2> "$RDIR/asi_pp64.err"
echo "ASI_PP64_RC=$?"
cat "$RDIR/asi_pp64.txt"
