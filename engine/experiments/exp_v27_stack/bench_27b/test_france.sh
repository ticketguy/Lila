#!/usr/bin/env bash
set -e
cd /home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer23_vm_planner
make
flock /tmp/asi_bench.lock bash -c '
  python3 -c "import os; fd=os.open(\"../models/qwen38_27b_v27_r4.asi\", os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
  taskset -c 0,2 ./asi-v27-vm-cli --model ../models/qwen38_27b_v27_r4.asi \
    --prompt "The capital of France is" --max-tokens 6 --ram-budget-mb 2048 --threads 2 --batch 1
'
