#!/usr/bin/env bash
set -u
DIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_quartz_static_pin"
M08="/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen35_08b_v27_vm.asi"

echo "=== 0.8B Unpinned (--pin-mb 25) ==="
flock /tmp/asi_bench.lock taskset -c 0,2 \
  "$DIR/exp_quartz_bench" --model "$M08" --ram-budget-mb 192 --pin-mb 25 --threads 2 --n-tokens 16 --prompt-tokens 9707 --cold-start \
  > "$DIR/gate08b_unpinned.txt" 2> "$DIR/gate08b_unpinned.err"
echo "UNPINNED_RC=$?"
cat "$DIR/gate08b_unpinned.txt"

echo "=== 0.8B Quartz-Pinned (--pin-mb 128) ==="
flock /tmp/asi_bench.lock taskset -c 0,2 \
  "$DIR/exp_quartz_bench" --model "$M08" --ram-budget-mb 192 --pin-mb 128 --threads 2 --n-tokens 16 --prompt-tokens 9707 --cold-start \
  > "$DIR/gate08b_pinned.txt" 2> "$DIR/gate08b_pinned.err"
echo "PINNED_RC=$?"
cat "$DIR/gate08b_pinned.txt"
