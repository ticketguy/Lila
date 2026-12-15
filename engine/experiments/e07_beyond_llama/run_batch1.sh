#!/usr/bin/env bash
set -euo pipefail
cd /home/ticket/workspaces/lila/source/engine/experiments/e07_beyond_llama

echo "=== [PART 1] BASELINES ==="
bash run_baselines.sh

echo ""
echo "=== [PART 2] EXP 1: INSTANT LOAD ==="
gcc -O3 -march=native -mf16c -pthread exp1_instant_load.c -o exp1_instant_load -lm
./exp1_instant_load

echo ""
echo "=== [PART 3] EXP 2: PREFILL BREAKTHROUGH ==="
gcc -O3 -march=native -mf16c -pthread exp2_prefill_breakthrough.c -o exp2_prefill_breakthrough -lm
./exp2_prefill_breakthrough

echo ""
echo "=== [PART 4] EXP 3B: 2/3/4-BIT LUT GEMV ==="
gcc -O3 -march=native -mf16c -pthread exp3_lut_gemv.c -o exp3_lut_gemv -lm
./exp3_lut_gemv
