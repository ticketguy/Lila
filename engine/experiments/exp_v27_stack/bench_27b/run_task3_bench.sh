#!/usr/bin/env bash
set -u
LOCK=/tmp/asi_bench.lock
VM=/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer23_vm_planner/asi-v27-vm-cli
M27=/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi
TOKS="9707"

drop_cache() {
  python3 -c "import os; fd=os.open(\"$M27\", os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
}

echo "=== ARM 1: Baseline mmap + MADV_WILLNEED/DONTNEED (B=1, n=4, tokens=$TOKS) ==="
flock "$LOCK" bash -c '
  python3 -c "import os; fd=os.open(\"'"$M27"'\", os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
  echo "LOAD_BEFORE=$(cat /proc/loadavg)"
  taskset -c 0,2 /usr/bin/time -f "VMHWM_KB=%M MAJFLT=%F ELAPSED=%e" \
    "'"$VM"'" --model "'"$M27"'" --tokens "'"$TOKS"'" --max-tokens 4 \
    --threads 2 --batch 1 --mmap-stream --check-pagecache 2>&1
  echo "EXIT=$?"
  echo "LOAD_AFTER=$(cat /proc/loadavg)"
'

echo ""
echo "=== ARM 2: ASI v2.7 Stack (Quartz 2048 MiB + Wafer-Stream O_DIRECT QD=16, B=1, n=4) ==="
flock "$LOCK" bash -c '
  python3 -c "import os; fd=os.open(\"'"$M27"'\", os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
  echo "LOAD_BEFORE=$(cat /proc/loadavg)"
  taskset -c 0,2 /usr/bin/time -f "VMHWM_KB=%M MAJFLT=%F ELAPSED=%e" \
    "'"$VM"'" --model "'"$M27"'" --tokens "'"$TOKS"'" --max-tokens 4 \
    --ram-budget-mb 2048 --threads 2 --batch 1 --check-pagecache 2>&1
  echo "EXIT=$?"
  echo "LOAD_AFTER=$(cat /proc/loadavg)"
'

echo ""
echo "=== ARM 3A: ASI v2.7 Stack + Die-Bing B=2 (1 shared SSD pass, n=4) ==="
flock "$LOCK" bash -c '
  python3 -c "import os; fd=os.open(\"'"$M27"'\", os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
  echo "LOAD_BEFORE=$(cat /proc/loadavg)"
  taskset -c 0,2 /usr/bin/time -f "VMHWM_KB=%M MAJFLT=%F ELAPSED=%e" \
    "'"$VM"'" --model "'"$M27"'" --tokens "'"$TOKS"'" --max-tokens 4 \
    --ram-budget-mb 2048 --threads 2 --batch 2 --check-pagecache 2>&1
  echo "EXIT=$?"
  echo "LOAD_AFTER=$(cat /proc/loadavg)"
'

echo ""
echo "=== ARM 3B: ASI v2.7 Stack + Die-Bing B=4 (1 shared SSD pass, n=4) ==="
flock "$LOCK" bash -c '
  python3 -c "import os; fd=os.open(\"'"$M27"'\", os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
  echo "LOAD_BEFORE=$(cat /proc/loadavg)"
  taskset -c 0,2 /usr/bin/time -f "VMHWM_KB=%M MAJFLT=%F ELAPSED=%e" \
    "'"$VM"'" --model "'"$M27"'" --tokens "'"$TOKS"'" --max-tokens 4 \
    --ram-budget-mb 2048 --threads 2 --batch 4 --check-pagecache 2>&1
  echo "EXIT=$?"
  echo "LOAD_AFTER=$(cat /proc/loadavg)"
'
