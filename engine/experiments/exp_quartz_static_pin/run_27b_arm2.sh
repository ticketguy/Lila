#!/usr/bin/env bash
set -u
DIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_quartz_static_pin"
M27="/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi"
PIN_MB="${1:-3500}"

echo "=== 27B Arm 2: ASI B=1 Quartz-Pinned (--pin-mb $PIN_MB, 5G cgroup, MemorySwapMax=0) ==="
flock /tmp/asi_bench.lock \
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 \
  "$DIR/exp_quartz_bench" \
  --model "$M27" --ram-budget-mb 5120 --pin-mb "$PIN_MB" \
  --threads 2 --n-tokens 8 --prompt-tokens 9707 --cold-start \
  > "$DIR/arm2_27b_pinned.txt" 2> "$DIR/arm2_27b_pinned.err"
rc=$?
echo "ARM2_RC=$rc"
cat "$DIR/arm2_27b_pinned.txt"
