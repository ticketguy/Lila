#!/usr/bin/env bash
set -u
RDIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27"
LBIN="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
Q8="/mnt/c/Workstation/AI-Models/Language/Qwen/AtomicChat-Qwen3.8-27B-Uncensored/Qwen3.8-27B-Uncensored-Q8_0.gguf"
Q4="/tmp/qwen38_27b_q4_0.gguf"
M27="/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi"
TXT="$RDIR/heldout_27b_512.txt"
KLD="/tmp/q8_27b_512.kld"

sed -n '1,240p' /home/ticket/workspaces/lila/source/paper/ASI_DECODE_DATAFLOW.md > "$TXT"
wc -w "$TXT"

make -C "$RDIR" exp_rigor_27b_ppl || exit 1

echo "=== 1. Q8_0 Reference PPL + Save Logits (-c 512 --chunks 2) ==="
flock /tmp/asi_bench.lock taskset -c 0,2 \
  "$LBIN/llama-perplexity" \
  -m "$Q8" -lm mmap --no-repack -t 2 -c 512 --chunks 2 \
  --save-all-logits "$KLD" -f "$TXT" \
  > "$RDIR/ppl_q8_27b.out" 2> "$RDIR/ppl_q8_27b.err"
q8_rc=$?
echo "Q8_PPL_RC=$q8_rc"
tail -n 20 "$RDIR/ppl_q8_27b.err"
if [ $q8_rc -ne 0 ]; then
  exit $q8_rc
fi

echo "=== 2. llama.cpp Q4_0 PPL + KL vs Q8_0 (5G cgroup) ==="
python3 - <<'PY'
import os
fd = os.open("/tmp/qwen38_27b_q4_0.gguf", os.O_RDONLY)
try:
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
finally:
    os.close(fd)
PY

flock /tmp/asi_bench.lock \
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 \
  "$LBIN/llama-perplexity" \
  -m "$Q4" -lm mmap --no-repack -t 2 -c 512 --chunks 2 \
  --kl-divergence --kl-divergence-base "$KLD" -f "$TXT" \
  > "$RDIR/ppl_q4_llama_27b.out" 2> "$RDIR/ppl_q4_llama_27b.err"
q4_rc=$?
echo "Q4_LLAMA_PPL_RC=$q4_rc"
tail -n 25 "$RDIR/ppl_q4_llama_27b.err"

echo "=== 3. ASI Q4_REPACK PPL + KL vs Q8_0 (5G cgroup) ==="
BOS_FLAG=""
if grep -q "add_bos_token.*true" "$RDIR/ppl_q8_27b.err"; then
  BOS_ID=$(grep -oE "bos_token_id[^0-9]*[0-9]+" "$RDIR/ppl_q8_27b.err" | grep -oE "[0-9]+" | head -1)
  if [ -n "$BOS_ID" ]; then BOS_FLAG="--bos-id $BOS_ID"; fi
fi
echo "ASI_BOS_FLAG=$BOS_FLAG"

flock /tmp/asi_bench.lock \
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 \
  "$RDIR/exp_rigor_27b_ppl" \
  --model "$M27" --kld "$KLD" --pin-mb 3200 --batch 16 $BOS_FLAG \
  > "$RDIR/ppl_q4_asi_27b.out" 2> "$RDIR/ppl_q4_asi_27b.err"
asi_rc=$?
echo "Q4_ASI_PPL_RC=$asi_rc"
cat "$RDIR/ppl_q4_asi_27b.out"

if [ $q8_rc -eq 0 ] && [ $q4_rc -eq 0 ] && [ $asi_rc -eq 0 ]; then
  echo "=== Cleaning up /tmp/qwen38_27b_q4_0.gguf and $KLD ==="
  rm -f "$Q4" "$KLD"
  df -h / /mnt/c
fi
