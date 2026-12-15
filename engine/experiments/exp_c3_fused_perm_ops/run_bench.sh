#!/usr/bin/env bash
set -euo pipefail
cd /home/ticket/workspaces/lila/source/engine/experiments/exp_c3_fused_perm_ops

PHYS=$(for f in /sys/devices/system/cpu/cpu*/topology/thread_siblings_list; do
    cut -d, -f1 "$f" | cut -d- -f1
done | sort -nu | paste -sd,)

echo "Pinned physical cores: $PHYS"
echo "loadavg before: $(cat /proc/loadavg)"
taskset -c "$PHYS" ./exp_c3_fused_perm_ops 2 11 | tee benchmark_output.txt
echo "loadavg after: $(cat /proc/loadavg)"
