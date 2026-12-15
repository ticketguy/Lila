#!/usr/bin/env bash
set -euo pipefail
BDIR="/home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/build"
M_Q6K="/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi"
M_Q4R="/tmp/v27_ab_rowmajor.asi"

exec 9>/tmp/asi_bench.lock
flock 9

for bin in ab_harness_v26 ab_harness_v27; do
  echo "=== $bin Q6_K SPEC=0 (prose, n=16) ==="
  LILA_ASI_PROFILE=1 LILA_ASI_LMHEAD_MODE=1bit1024 LILA_ASI_LMHEAD_K=2048 LILA_ASI_SPECULATIVE=0 \
    taskset -c 0,2 "$BDIR/$bin" decode "$M_Q6K" --threads 2 --n-gen 16 --domain prose 2>&1 | tail -n 12
done

echo "=== Inspect Q6_K tensor quant types (layer 0 & layer 3) ==="
/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer1_convert/asi-convert-v27 --inspect "$M_Q6K" 2>&1 | head -n 30 || true

if [ -f "$M_Q4R" ]; then
  for dom in prose code json; do
    for sp in 0 1; do
      echo "=== ab_harness_v27 Q4R SPEC=$sp dom=$dom ==="
      LILA_ASI_PROFILE=1 LILA_ASI_SPEC_STATS=1 LILA_ASI_LMHEAD_MODE=1bit1024 LILA_ASI_LMHEAD_K=2048 \
        LILA_ASI_SPECULATIVE=$sp LILA_ASI_FFN_SPARSE_KEEP=1.0 \
        taskset -c 0,2 "$BDIR/ab_harness_v27" decode "$M_Q4R" --threads 2 --n-gen 64 --domain "$dom" 2>&1 | tail -n 10
    done
  done
fi
