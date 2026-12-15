#!/usr/bin/env bash
set -u
RDIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27"
QDIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_quartz_static_pin"
M27="/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi"
mkdir -p "$RDIR/csv" "$RDIR/prompts"

echo "=== Test --pin-mb 3700 (n=4, 5G cgroup) ==="
flock /tmp/asi_bench.lock \
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 \
  "$QDIR/exp_quartz_bench" \
  --model "$M27" --ram-budget-mb 5120 --pin-mb 3700 \
  --threads 2 --n-tokens 4 --prompt-tokens 9707 --cold-start \
  > "$RDIR/pin3700_n4.txt" 2> "$RDIR/pin3700_n4.err"
rc=$?
echo "PIN3700_RC=$rc"
cat "$RDIR/pin3700_n4.txt"
cat "$RDIR/pin3700_n4.err" | tail -n 10
