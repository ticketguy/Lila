#!/usr/bin/env bash
set -e
LOCK=/tmp/asi_bench.lock
VM=/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer23_vm_planner/asi-v27-vm-cli
G2=/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer23_vm_planner/gate2_loop_moe.asi
M3L=/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/bench_27b/moe_3loop_quartz.asi

python3 /home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/bench_27b/gen_moe_quartz_test.py

echo "=== 4A: Gate 2 3-Loop MoE (gate2_loop_moe.asi, n=4 tokens) ==="
flock "$LOCK" bash -c '
  taskset -c 0,2 "'"$VM"'" --model "'"$G2"'" --tokens 5 --max-tokens 4 --threads 2 --batch 1
'

echo ""
echo "=== 4B: 3-Loop Top-2 MoE Quartz Cache (moe_3loop_quartz.asi, LARGER_THAN_RAM --ram-budget-mb 24, n=1 vs n=4) ==="
flock "$LOCK" bash -c '
  python3 -c "import os; fd=os.open(\"'"$M3L"'\", os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
  echo "--- n=1 (1 token, 3 loop passes on blk.0 + 8 cold layers) ---"
  taskset -c 0,2 "'"$VM"'" --model "'"$M3L"'" --tokens 5 --max-tokens 1 --ram-budget-mb 24 --threads 2 --batch 1 --check-pagecache
  python3 -c "import os; fd=os.open(\"'"$M3L"'\", os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
  echo "--- n=4 (4 consecutive tokens, 3 loop passes each) ---"
  taskset -c 0,2 "'"$VM"'" --model "'"$M3L"'" --tokens 5 --max-tokens 4 --ram-budget-mb 24 --threads 2 --batch 1 --check-pagecache
'
