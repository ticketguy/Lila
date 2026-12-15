#!/usr/bin/env bash
set -euo pipefail
P2="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
LBIN="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
Q8="/mnt/c/Workstation/AI-Models/Language/Qwen/AtomicChat-Qwen3.8-27B-Uncensored/Qwen3.8-27B-Uncensored-Q8_0.gguf"
M27_Q4R="/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi"
TXT="$P2/heldout_mixed_2048.txt"

Q4_GGUF="/tmp/p2_27b_q4_0.gguf"
PATHB_ASI="/tmp/p2_27b_pathb_q4_0.asi"
KLD="/tmp/p2_27b_q8_2040.kld"

log_sys() {
  local tag="$1"
  echo "--- SYS [$tag] loadavg=$(cat /proc/loadavg) pswpout=$(awk '/^pswpout /{print $2}' /proc/vmstat) sdd_sec=$(awk '{print $3}' /sys/block/sdd/stat) mhz=$(awk -F: '/cpu MHz/{printf "%.0f,", $2}' /proc/cpuinfo) ---"
}

exec 9>/tmp/asi_bench.lock
flock 9

log_sys "START"
echo "=== 0. Convert 27B Q8_0 -> Q4_0 GGUF & ASI Path B (Q4_0 g32 + Q8_0 ssm_gates) ==="
"$LBIN/llama-quantize" --allow-requantize "$Q8" "$Q4_GGUF" Q4_0
"$P2/asi_convert_p2" "$Q8" "$PATHB_ASI" --requant auto --wafer-align 262144 --build-sieve
ls -lh "$Q4_GGUF" "$PATHB_ASI"

echo "=== 1. Q8_0 Reference PPL + Save Logits (-c 512 --chunks 8 => 2040 scored tokens) ==="
log_sys "STAGE1_PRE"
taskset -c 0,2 "$LBIN/llama-perplexity" \
  -m "$Q8" -lm mmap --no-repack -t 2 -c 512 --chunks 8 \
  --save-all-logits "$KLD" -f "$TXT" \
  > "$P2/logs/p1b_27b_q8.out" 2> "$P2/logs/p1b_27b_q8.err"
grep -E "calculating perplexity|Final estimate" "$P2/logs/p1b_27b_q8.err" || true
log_sys "STAGE1_POST"

echo "=== 2. llama.cpp Q4_0 PPL + KL vs Q8_0 (5G cgroup) ==="
python3 -c 'import os; fd=os.open("/tmp/p2_27b_q4_0.gguf", os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)'
log_sys "STAGE2_PRE"
systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 "$LBIN/llama-perplexity" \
  -m "$Q4_GGUF" -lm mmap --no-repack -t 2 -c 512 --chunks 8 \
  --kl-divergence --kl-divergence-base "$KLD" -f "$TXT" \
  > "$P2/logs/p1b_27b_llama_q4_0.out" 2> "$P2/logs/p1b_27b_llama_q4_0.err"
tail -n 30 "$P2/logs/p1b_27b_llama_q4_0.out"
log_sys "STAGE2_POST"

echo "=== 3. ASI Path B Q4_0-g32 vs Q8_0 (5G cgroup) ==="
log_sys "STAGE3_PRE"
systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 "$P2/exp_p2_ppl" \
  --model "$PATHB_ASI" --kld "$KLD" --pin-mb 3200 --batch 64 --sieve 0 \
  --csv "$P2/logs/p1b_27b_pathb_q4_0.csv" \
  > "$P2/logs/p1b_27b_pathb_q4_0.out" 2> "$P2/logs/p1b_27b_pathb_q4_0.err"
cat "$P2/logs/p1b_27b_pathb_q4_0.out"
log_sys "STAGE3_POST"

echo "=== 4. ASI Q4_REPACK (qwen38_27b_v27_r4.asi) vs Q8_0 (5G cgroup, kl_cut16) ==="
log_sys "STAGE4_PRE"
systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 "$P2/exp_p2_ppl" \
  --model "$M27_Q4R" --kld "$KLD" --pin-mb 3200 --batch 64 --sieve 0 \
  --csv "$P2/logs/p1b_27b_q4_repack.csv" \
  > "$P2/logs/p1b_27b_q4_repack.out" 2> "$P2/logs/p1b_27b_q4_repack.err"
cat "$P2/logs/p1b_27b_q4_repack.out"
log_sys "STAGE4_POST"

echo "=== 5. Bootstrap 95% CIs ==="
python3 "$P2/bootstrap_ci.py" "$P2/logs/p1b_27b_pathb_q4_0.csv" "$P2/logs/p1b_27b_q4_repack.csv" | tee "$P2/logs/p1b_27b_bootstrap.txt"

echo "=== 6. Cleanup temp 27B files ==="
rm -f "$Q4_GGUF" "$PATHB_ASI" "$KLD"
df -h / /mnt/c
echo "PHASE1B_27B_COMPLETE"
