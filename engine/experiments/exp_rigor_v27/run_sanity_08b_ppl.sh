#!/usr/bin/env bash
set -euo pipefail
RDIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27"
LBIN="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"

make -C "$RDIR" exp_rigor_27b_ppl

if [ ! -s /tmp/test_08b.kld ]; then
  echo "=== 0.8B Q4_K_M KLD generation ==="
  flock /tmp/asi_bench.lock taskset -c 0,2 \
    "$LBIN/llama-perplexity" \
    -m /tmp/qwen35_08b_q4km.gguf -lm mmap --no-repack -t 2 -c 512 --chunks 2 \
    --save-all-logits /tmp/test_08b.kld \
    -f "$RDIR/heldout_27b_512.txt" \
    > "$RDIR/sanity_08b_llama.out" 2> "$RDIR/sanity_08b_llama.err"
  grep -E "Final estimate|calculating perplexity" "$RDIR/sanity_08b_llama.err" || true
fi

echo "=== 0.8B ASI Q6_K exp_rigor_27b_ppl sanity ==="
flock /tmp/asi_bench.lock taskset -c 0,2 \
  "$RDIR/exp_rigor_27b_ppl" \
  --model /home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi \
  --kld /tmp/test_08b.kld --pin-mb 1024 --batch 64 \
  > "$RDIR/sanity_08b_asi.out" 2> "$RDIR/sanity_08b_asi.err"
cat "$RDIR/sanity_08b_asi.out"
rm -f /tmp/test_08b.kld
