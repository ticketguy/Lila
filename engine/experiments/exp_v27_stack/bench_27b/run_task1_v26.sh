#!/usr/bin/env bash
set -u
LOCK=/tmp/asi_bench.lock
V26=/home/ticket/workspaces/lila/source/engine/lila-asi-cli
M08=/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen35_08b_v27_vm.asi
M27=/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi

echo "=== 1A: lila-asi-cli v2.6.0 on 0.8B ==="
flock "$LOCK" bash -c '
  echo "LOAD_BEFORE=$(cat /proc/loadavg)"
  taskset -c 0,2 /usr/bin/time -f "VMHWM_KB=%M MAJFLT=%F ELAPSED=%e" \
    "'"$V26"'" "'"$M08"'" -p "Explain in two clear sentences how CPU caches speed up programs:" -n 16 -t 2 --mode exact --raw-prompt 2>&1
  echo "EXIT=$?"
  echo "LOAD_AFTER=$(cat /proc/loadavg)"
'

echo ""
echo "=== 1B: lila-asi-cli v2.6.0 on 27B (timeout 45s) ==="
flock "$LOCK" bash -c '
  echo "LOAD_BEFORE=$(cat /proc/loadavg)"
  timeout 45s taskset -c 0,2 /usr/bin/time -f "VMHWM_KB=%M MAJFLT=%F ELAPSED=%e" \
    "'"$V26"'" "'"$M27"'" -p "Hi" -n 2 -t 2 --mode exact --raw-prompt 2>&1
  echo "EXIT=$?"
  echo "LOAD_AFTER=$(cat /proc/loadavg)"
'
