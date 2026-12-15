#!/usr/bin/env bash
set -euo pipefail
cd /home/ticket/workspaces/lila/source/engine/experiments/e07_beyond_llama

echo "=== [1] Parse llama.cpp tuning/search.json ==="
python3 parse_tuning.py

echo ""
echo "=== [2] ASI Per-Stage Profile (LILA_ASI_PROFILE=1, T=2 & T=4) ==="
gcc -O2 profile_asi_breakdown.c -o profile_asi_breakdown -ldl
./profile_asi_breakdown 2 2>&1 | tail -n 30
./profile_asi_breakdown 4 2>&1 | tail -n 30

echo ""
echo "=== [3] Exp 1: Instant Load Sub-Stage Breakdown ==="
gcc -O3 -march=native -mf16c exp1_instant_load.c -o exp1_instant_load_v2 -lm
./exp1_instant_load_v2

echo ""
echo "=== [4] Exp 2 (Upgraded): BLIS 6x16 Q6_K GEMM + Chunkwise WY-BLIS DeltaNet ==="
gcc -O3 -march=native -mf16c -pthread exp2_prefill_breakthrough.c -o exp2_prefill_v2 -lm
./exp2_prefill_v2

echo ""
echo "=== [5] Exp 3A: Real SwiGLU FFN Sparsity & Pruning on lila_qwen35_08b_trained.asi ==="
gcc -O3 -march=native -mf16c -pthread exp3_sparsity_probe.c -o exp3_sparsity_probe -lm
./exp3_sparsity_probe
