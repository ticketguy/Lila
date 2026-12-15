#!/usr/bin/env bash
set -euo pipefail

cd /home/ticket/workspaces/lila/source/engine/experiments/exp_c1_combo_parallel

flock /tmp/asi_bench.lock bash -c '
    set -euo pipefail
    cd /home/ticket/workspaces/lila/source/engine/experiments/exp_c1_combo_parallel
    gcc -O3 -march=native -mavx2 -mfma -mf16c -Wall -Wextra -Wno-unknown-pragmas \
        -I../../asi -I../../runtime \
        exp_c1_combo_parallel.c ../../asi/asi_v2.c ../../asi/asi_ed25519.c \
        -lm -lpthread -o exp_c1_combo_parallel
    PHYS_CORES=$(awk -F"[-,]" "{print \$1}" /sys/devices/system/cpu/cpu*/topology/thread_siblings_list | sort -nu | paste -sd,)
    echo "Detected physical cores: $PHYS_CORES"
    echo "Loadavg before: $(cat /proc/loadavg)"
    taskset -c "$PHYS_CORES" ./exp_c1_combo_parallel 2 9
    echo "Loadavg after: $(cat /proc/loadavg)"
' 2>&1 | tee benchmark_output.txt
