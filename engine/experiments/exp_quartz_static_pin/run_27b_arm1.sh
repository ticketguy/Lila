#!/usr/bin/env bash
set -u
DIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_quartz_static_pin"
M27="/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi"

echo "=== 27B Arm 1: ASI B=1 Unpinned (--pin-mb 25, 5G cgroup, MemorySwapMax=0) ==="
flock /tmp/asi_bench.lock \
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 \
  "$DIR/exp_quartz_bench" \
  --model "$M27" --ram-budget-mb 5120 --pin-mb 25 \
  --threads 2 --n-tokens 8 --prompt-tokens 9707 --cold-start \
  > "$DIR/arm1_27b_unpinned.txt" 2> "$DIR/arm1_27b_unpinned.err"
rc=$?
echo "ARM1_RC=$rc"
cat "$DIR/arm1_27b_unpinned.txt"
