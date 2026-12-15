#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

make

MODEL="../../exp_v27_stack/models/qwen38_27b_v27_r4.asi"
PROMPT='{"status": "ok", "endpoints": [{"path": "/v1/health", "method": "GET"}, {"path": "/v1/status", "method": "'

flock /tmp/asi_bench.lock taskset -c 0,2 ./exp_p3_jacobi_tree \
    --model "$MODEL" \
    --ram-budget-mb 1024 \
    --threads 2 \
    --k-sweet 8 \
    --n-tokens 12 \
    --skip-m2 \
    --cold-start \
    --print-output \
    --prompt "$PROMPT" | tee results_27b.log
