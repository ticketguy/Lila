#!/usr/bin/env bash
set -euo pipefail

cd /home/ticket/workspaces/lila/source/engine/experiments/exp_c2v2_energy_shells

gcc -std=c11 -O3 -march=native -mavx2 -mfma -mf16c -fopenmp -pthread \
    -Wall -Wextra -D_GNU_SOURCE \
    -I /home/ticket/workspaces/lila/source/engine/asi \
    -I /home/ticket/workspaces/lila/source/engine/runtime \
    exp_c2v2_energy_shells.c \
    -L /home/ticket/workspaces/lila/source/engine/asi -llila_asi \
    -Wl,-rpath,/home/ticket/workspaces/lila/source/engine/asi \
    -lm -o exp_c2v2_energy_shells

# Serialized & pinned timed sweep under flock on physical cores 0,2
flock /tmp/asi_bench.lock bash -c '
set -euo pipefail
cd /home/ticket/workspaces/lila/source/engine/experiments/exp_c2v2_energy_shells
{
    echo "=== Exp C2-v2: Universal Energy-Shell Permutation + Mean-Field Energy Sharing ==="
    echo "Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "Pinned physical cores: 0,2"
    echo "Loadavg before: $(cat /proc/loadavg)"
    taskset -c 0,2 ./exp_c2v2_energy_shells 2 --timing-only
    echo "Loadavg after: $(cat /proc/loadavg)"
} > benchmark_timing.txt 2>&1
'

# Deterministic quality evaluation (Part 1, Part 2, Part 3, Part 4 quality)
if [ "${1:-}" != "--timing-only" ]; then
{
    echo ""
    echo "=== Exp C2-v2 Deterministic Quality & Energy Evaluation ==="
    echo "Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    ./exp_c2v2_energy_shells 2 --quality-only
} > benchmark_quality.txt 2>&1
fi

cat benchmark_timing.txt benchmark_quality.txt > benchmark_output.txt
