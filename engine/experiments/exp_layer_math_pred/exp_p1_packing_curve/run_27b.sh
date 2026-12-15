#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

MODEL="../../exp_v27_stack/models/qwen38_27b_v27_r4.asi"
OUT="results_27b.log"
: > "$OUT"

for K in 1 4 8 16 32; do
    for r in 1 2 3; do
        echo "=== 27B K=$K run=$r ===" | tee -a "$OUT"
        flock /tmp/asi_bench.lock taskset -c 0,2 ./exp_p1_packing \
            --model "$MODEL" --ram-budget-mb 1024 --batch "$K" --threads 2 \
            --token 9707 --ref-argmax 13 | tee -a "$OUT"
    done
done
