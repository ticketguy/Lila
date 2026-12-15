#!/usr/bin/env bash
set -u
LOCK=/tmp/asi_bench.lock
VM=/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer23_vm_planner/asi-v27-vm-cli
M27=/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi

echo "=== Task 2: Real Qwen3.8-27B Coherence Proof (n=20) ==="
flock "$LOCK" bash -c '
  python3 -c "import os; fd=os.open(\"'"$M27"'\", os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
  echo "LOAD_BEFORE=$(cat /proc/loadavg)"
  taskset -c 0,2 /usr/bin/time -f "VMHWM_KB=%M MAJFLT=%F ELAPSED=%e" \
    "'"$VM"'" --model "'"$M27"'" \
    --prompt "Explain in two clear sentences how CPU caches speed up programs:" \
    --max-tokens 16 --ram-budget-mb 2048 --threads 2 --batch 1 --check-pagecache 2>&1
  echo "EXIT=$?"
  echo "LOAD_AFTER=$(cat /proc/loadavg)"
'
