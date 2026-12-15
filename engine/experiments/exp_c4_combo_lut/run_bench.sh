#!/usr/bin/env bash
set -euo pipefail
cd /home/ticket/workspaces/lila/source/engine/experiments/exp_c4_combo_lut

PHYS=$(for f in /sys/devices/system/cpu/cpu*/topology/thread_siblings_list; do
    cut -d, -f1 "$f" | cut -d- -f1
done | sort -nu | paste -sd,)

{
    echo "=== PRE-RUN loadavg ==="
    cat /proc/loadavg
    echo "=== CPU topology (thread_siblings_list) ==="
    head -n 1 /sys/devices/system/cpu/cpu*/topology/thread_siblings_list
    echo "=== RUN: taskset -c $PHYS ./exp_c4_combo_lut 2 11 ==="
    taskset -c "$PHYS" ./exp_c4_combo_lut 2 11
    echo "=== POST-RUN loadavg ==="
    cat /proc/loadavg
} 2>&1 | tee benchmark_output.txt
