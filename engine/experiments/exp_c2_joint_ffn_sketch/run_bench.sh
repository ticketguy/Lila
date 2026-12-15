#!/usr/bin/env bash
set -euo pipefail

cd /home/ticket/workspaces/lila/source/engine/experiments/exp_c2_joint_ffn_sketch

# Phase 1: Serialized & pinned timed sweep under flock (~25s total for both models, avoids thermal throttling)
flock /tmp/asi_bench.lock bash -c '
set -euo pipefail
cd /home/ticket/workspaces/lila/source/engine/experiments/exp_c2_joint_ffn_sketch
PHYS=$(for f in /sys/devices/system/cpu/cpu*/topology/thread_siblings_list; do
    cut -d, -f1 "$f" | cut -d- -f1
done | sort -nu | paste -sd,)
{
    echo "=== Exp C2 Serialized & Pinned Timing Run (warmup=5, 15 timed runs) ==="
    echo "Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "Pinned physical cores: $PHYS"
    echo "Loadavg before: $(cat /proc/loadavg)"
    taskset -c "$PHYS" ./exp_c2_joint_ffn_sketch 2 --timing-only
    echo "Loadavg after: $(cat /proc/loadavg)"
} > results_timing.txt 2>&1
'

# Phase 2: Deterministic quality evaluation (exact per-layer cosine, top-K recall, end-to-end 24-pos logits)
# Does not affect timings; run cleanly outside lock after serialized timing finishes.
{
    echo ""
    echo "=== Exp C2 Deterministic Quality Run (24 pos x 24 layers = 576 FFN evals + 24 E2E decode tokens) ==="
    echo "Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    ./exp_c2_joint_ffn_sketch 2 --quality-only
} > results_quality.txt 2>&1

cat results_timing.txt results_quality.txt > results.txt
