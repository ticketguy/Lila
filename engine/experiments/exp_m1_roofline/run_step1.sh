#!/usr/bin/env bash
set -euo pipefail
cd /home/ticket/workspaces/lila/source/engine

for m in trained v26_r4; do
  MODEL="../../models/lila_qwen35_08b_${m}.asi"
  for t in 2 4; do
    echo "=== ${m} SPEC=1 (fast) t=${t} ==="
    LILA_ASI_SPEC_STATS=1 LILA_ASI_LMHEAD_STATS=1 \
      ./lila-asi-cli "$MODEL" --bench -t "$t" -n 32 --mode fast 2>&1 | grep -E 'Preset Mode|Prefill|Decode|SPEC STATS|LMHEAD STATS' || true
    echo "=== ${m} SPEC=0 (1bit1024 K=2048 keep=0.5) t=${t} ==="
    LILA_ASI_MODE=fast LILA_ASI_LMHEAD_MODE=1bit1024 LILA_ASI_LMHEAD_K=2048 \
      LILA_ASI_FFN_SPARSE_KEEP=0.5 LILA_ASI_SPECULATIVE=0 LILA_ASI_SPEC_GATE=0 \
      LILA_ASI_LMHEAD_STATS=1 \
      ./lila-asi-cli "$MODEL" --bench -t "$t" -n 32 --mode custom 2>&1 | grep -E 'Preset Mode|Prefill|Decode|LMHEAD STATS' || true
  done
  echo "=== ${m} EXACT t=2 ==="
  ./lila-asi-cli "$MODEL" --bench -t 2 -n 32 --mode exact 2>&1 | grep -E 'Preset Mode|Prefill|Decode' || true
  echo "=== ${m} EXACT t=4 ==="
  ./lila-asi-cli "$MODEL" --bench -t 4 -n 32 --mode exact 2>&1 | grep -E 'Preset Mode|Prefill|Decode' || true
done
