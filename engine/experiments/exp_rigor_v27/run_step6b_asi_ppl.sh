#!/usr/bin/env bash
set -u
RDIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27"
LBIN="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
Q8="/mnt/c/Workstation/AI-Models/Language/Qwen/AtomicChat-Qwen3.8-27B-Uncensored/Qwen3.8-27B-Uncensored-Q8_0.gguf"
M27="/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi"
TXT="$RDIR/heldout_27b_512.txt"
KLD="/tmp/q8_27b_512.kld"

make -C "$RDIR" exp_rigor_27b_ppl || exit 1

echo "=== 1. Q8_0 Reference Logits (-c 512 --chunks 2) ==="
flock /tmp/asi_bench.lock taskset -c 0,2 \
  "$LBIN/llama-perplexity" \
  -m "$Q8" -lm mmap --no-repack -t 2 -c 512 --chunks 2 \
  --save-all-logits "$KLD" -f "$TXT" \
  > "$RDIR/ppl_q8_27b_reverify.out" 2> "$RDIR/ppl_q8_27b_reverify.err"
q8_rc=$?
echo "Q8_PPL_RC=$q8_rc"
tail -n 10 "$RDIR/ppl_q8_27b_reverify.err"
if [ $q8_rc -ne 0 ]; then
  exit $q8_rc
fi

echo "=== 2. ASI Q4_REPACK PPL + KL vs Q8_0 (5G cgroup, branch_mode=0, batch=64) ==="
flock /tmp/asi_bench.lock \
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 \
  "$RDIR/exp_rigor_27b_ppl" \
  --model "$M27" --kld "$KLD" --pin-mb 3200 --batch 64 \
  > "$RDIR/ppl_q4_asi_27b_v2.out" 2> "$RDIR/ppl_q4_asi_27b_v2.err"
asi_rc=$?
if [ $asi_rc -ne 0 ]; then
  echo "Fallback to --pin-mb 3000 --batch 32"
  flock /tmp/asi_bench.lock \
    systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
    taskset -c 0,2 \
    "$RDIR/exp_rigor_27b_ppl" \
    --model "$M27" --kld "$KLD" --pin-mb 3000 --batch 32 \
    > "$RDIR/ppl_q4_asi_27b_v2.out" 2> "$RDIR/ppl_q4_asi_27b_v2.err"
  asi_rc=$?
fi
echo "Q4_ASI_PPL_RC=$asi_rc"
cat "$RDIR/ppl_q4_asi_27b_v2.out"
cat "$RDIR/ppl_q4_asi_27b_v2.err"

if [ $q8_rc -eq 0 ] && [ $asi_rc -eq 0 ]; then
  if grep -q "asi_ppl=" "$RDIR/ppl_q4_asi_27b_v2.out"; then
    rm -f "$KLD"
    echo "Deleted $KLD"
    df -h / /mnt/c
  fi
fi
