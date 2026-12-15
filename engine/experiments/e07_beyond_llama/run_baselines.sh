#!/usr/bin/env bash
set -euo pipefail
cd /home/ticket/workspaces/lila/source/engine/experiments/e07_beyond_llama

echo "THP status: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo unknown)"
python3 parse_tuning.py
echo ""
gcc -O3 -march=native -pthread bench_llmasm_q8.c -o bench_llmasm_q8 -lm
./bench_llmasm_q8
echo ""
echo "=== ASI Baseline via liblila_asi.so (lila_qwen35_08b_trained.asi) ==="
gcc -O2 bench_asi_baseline.c -o bench_asi_baseline -ldl
./bench_asi_baseline exact    2 0
./bench_asi_baseline balanced 2 0
./bench_asi_baseline fast     2 0
./bench_asi_baseline fast     2 1
./bench_asi_baseline fast     4 0
./bench_asi_baseline fast     4 1
echo ""
echo "=== lila-asi-cli --bench sanity check ==="
/home/ticket/workspaces/lila/source/engine/lila-asi-cli /home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi --bench -t 2 -n 64 --mode fast
