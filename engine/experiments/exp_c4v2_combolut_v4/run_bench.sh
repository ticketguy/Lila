#!/usr/bin/env bash
set -euo pipefail
cd /home/ticket/workspaces/lila/source/engine/experiments/exp_c4v2_combolut_v4

PHYS=$(for f in /sys/devices/system/cpu/cpu*/topology/thread_siblings_list; do
    cut -d, -f1 "$f" | cut -d- -f1
done | sort -nu | paste -sd,)

flock /tmp/asi_bench.lock bash -c "
{
    echo '=== PRE-RUN loadavg ==='
    cat /proc/loadavg
    echo '=== CPU topology (thread_siblings_list) ==='
    head -n 1 /sys/devices/system/cpu/cpu*/topology/thread_siblings_list
    echo '=== RUN: taskset -c $PHYS ./exp_c4v2_combolut_v4 2 9 ==='
    taskset -c '$PHYS' ./exp_c4v2_combolut_v4 2 9
    echo '=== POST-RUN loadavg ==='
    cat /proc/loadavg
} 2>&1 | tee benchmark_output.txt
"
