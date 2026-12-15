#!/usr/bin/env bash
set -euo pipefail

cd /home/ticket/workspaces/lila/source/engine/experiments/exp_s2_wafer_quartz
OUT="benchmark_output.txt"
: > "$OUT"

cleanup() {
    ./exp_s2_wafer_quartz --cleanup || rm -f /tmp/exp_s2_wafer_1g.bin
}
trap cleanup EXIT

{
    echo "=== Exp S2: Wafer-Stream + Quartz Runner Benchmark ==="
    echo "Date: $(date -Is)"
    echo "Pinned CPUs: 0,2 (2 physical cores)"
    echo "loadavg_before: $(cat /proc/loadavg)"
    echo ""

    echo "--- Step 1: Build 1.0 GiB Wafer File ---"
    taskset -c 0,2 ./exp_s2_wafer_quartz --build
    echo ""

    echo "--- Step 2: Bit-Exact Numerical Parity ---"
    taskset -c 0,2 ./exp_s2_wafer_quartz --parity
    echo ""

    echo "--- Step 3: Head-to-Head Regimes (Warmup + 3 Cold-Evicted Runs) ---"
    for reg in r1 r2 r3 r4_b2 r4_b4 r5_quartz r5_mmap; do
        echo ">>> Running $reg (loadavg=$(cat /proc/loadavg))"
        taskset -c 0,2 ./exp_s2_wafer_quartz --regime "$reg" --runs 3 --ring-slots 32 --qd 16
        echo ""
    done

    echo "loadavg_after: $(cat /proc/loadavg)"
    echo "--- Step 4: Cleanup ---"
    ./exp_s2_wafer_quartz --cleanup
} 2>&1 | tee "$OUT"
