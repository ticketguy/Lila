#!/usr/bin/env bash
set -uo pipefail
P2="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
LBIN="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
Q8="/mnt/c/Workstation/AI-Models/Language/Qwen/AtomicChat-Qwen3.8-27B-Uncensored/Qwen3.8-27B-Uncensored-Q8_0.gguf"
MTP="/home/ticket/workspaces/lila/source/engine/experiments/exp_t3_mtp_self_spec/mtp_blk64_q4r.bin"
LOG="$P2/logs/phase3b_27b.log"

Q4_GGUF="/tmp/p2_27b_q4_0.gguf"
ASI_Q4X2="/tmp/p2_27b_pathb_q4_0x2.asi"

cleanup() {
  rm -f "$Q4_GGUF" "$ASI_Q4X2"
}
trap cleanup EXIT

log_sys() {
  local tag="$1"
  echo "--- SYS [$tag] ts=$(date -Iseconds) loadavg=$(cat /proc/loadavg) pswpout=$(awk '/^pswpout /{print $2}' /proc/vmstat) sdd_sec=$(awk '{print $3}' /sys/block/sdd/stat) mhz=$(awk -F: '/cpu MHz/{printf "%.0f,", $2}' /proc/cpuinfo) ---"
}

drop_cache() {
  python3 -c "import os; fd=os.open('$1', os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)"
}

exec 9>/tmp/asi_bench.lock
flock 9

{
  log_sys "PHASE3B_START"
  echo "=== Stage 0: Prepare 27B Q4_0 GGUF & ASI Path B Q4_0x2 ==="
  "$LBIN/llama-quantize" --allow-requantize "$Q8" "$Q4_GGUF" Q4_0 2 || exit 1
  "$P2/asi_convert_p2" "$Q8" "$ASI_Q4X2" --requant q4_0x2 --wafer-align 262144 --build-sieve || exit 1
  ls -lh "$Q4_GGUF" "$ASI_Q4X2"
  log_sys "STAGE0_DONE"

  PROMPT_27B="The quick brown fox jumps over the lazy dog. Explain how out-of-core SSD streaming works for 27B parameter language models under a 5 GiB RAM cap."

  echo "=== Task 2: 27B Cold & Warm TTFT (N=3, process start -> 1st token, 5G cgroup) ==="
  for mode in cold warm; do
    for rep in 1 2 3; do
      if [ "$mode" = "cold" ]; then drop_cache "$ASI_Q4X2"; fi
      t0=$(date +%s%N)
      systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
        taskset -c 0,2 "$P2/exp_quartz_bench" --model "$ASI_Q4X2" --pin-mb 3200 --threads 2 --n-tokens 1 --prompt-tokens 9707 || echo "ASI_TTFT_ERR"
      t1=$(date +%s%N)
      echo "TASK2_TTFT arm=asi_pathb_q4_0x2 mode=$mode rep=$rep wall_ms=$(python3 -c "print(round(($t1-$t0)/1e6, 2))")"
      log_sys "TASK2_ASI_${mode}_${rep}"

      if [ "$mode" = "cold" ]; then drop_cache "$Q4_GGUF"; fi
      t0=$(date +%s%N)
      systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
        taskset -c 0,2 "$LBIN/llama-cli" -m "$Q4_GGUF" -t 2 -c 2048 -p "$PROMPT_27B" -n 1 --single-turn --no-display-prompt --simple-io --temp 0 < /dev/null || echo "LLAMA_TTFT_ERR"
      t1=$(date +%s%N)
      echo "TASK2_TTFT arm=llama_q4_0 mode=$mode rep=$rep wall_ms=$(python3 -c "print(round(($t1-$t0)/1e6, 2))")"
      log_sys "TASK2_LLAMA_${mode}_${rep}"
    done
  done

  echo "=== Task 3: 27B B=1 Interleaved A-B-C (3 rounds, 32 tokens each, 5G cgroup) ==="
  for round in 1 2 3; do
    echo "--- Task 3 Round $round ---"
    log_sys "TASK3_R${round}_A_PRE"
    systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
      taskset -c 0,2 "$LBIN/llama-cli" -m "$Q4_GGUF" -t 2 -c 2048 -p "$PROMPT_27B" -n 32 --single-turn --no-display-prompt --simple-io --temp 0 < /dev/null || echo "TASK3_A_ERR"
    log_sys "TASK3_R${round}_B_PRE"
    systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
      taskset -c 0,2 "$P2/exp_quartz_bench" --model "$ASI_Q4X2" --pin-mb 0 --threads 2 --n-tokens 32 --prompt-tokens 9707 || echo "TASK3_B_ERR"
    log_sys "TASK3_R${round}_C_PRE"
    systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
      taskset -c 0,2 "$P2/exp_quartz_bench" --model "$ASI_Q4X2" --pin-mb 3200 --threads 2 --n-tokens 32 --prompt-tokens 9707 || echo "TASK3_C_ERR"
    log_sys "TASK3_R${round}_POST"
  done

  echo "=== Task 4: 27B Fair Speculative Baselines (--pin-mb 3200, 64 tokens, 5G cgroup) ==="
  for mode in b1 settree mtp_settree; do
    for dom in code prose json; do
      log_sys "TASK4_${mode}_${dom}_PRE"
      if [ "$mode" = "mtp_settree" ]; then
        systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
          taskset -c 0,2 "$P2/exp_rigor_27b_spec" --model "$ASI_Q4X2" --mtp "$MTP" --pin-mb 3200 --threads 2 --n-tokens 64 --domain "$dom" --mode "$mode" || echo "TASK4_${mode}_${dom}_ERR"
      else
        systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
          taskset -c 0,2 "$P2/exp_rigor_27b_spec" --model "$ASI_Q4X2" --pin-mb 3200 --threads 2 --n-tokens 64 --domain "$dom" --mode "$mode" || echo "TASK4_${mode}_${dom}_ERR"
      fi
      log_sys "TASK4_${mode}_${dom}_POST"
    done
  done

  echo "=== Task 5: 27B Pin Sweep (--pin-mb 2000..3600 step 200, 3 reps x 8 tokens, 5G cgroup) ==="
  for pin in 2000 2200 2400 2600 2800 3000 3200 3400 3600; do
    for rep in 1 2 3; do
      log_sys "TASK5_PIN${pin}_R${rep}_PRE"
      systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
        taskset -c 0,2 "$P2/exp_quartz_bench" --model "$ASI_Q4X2" --pin-mb "$pin" --threads 2 --n-tokens 8 --prompt-tokens 9707 || echo "TASK5_PIN${pin}_R${rep}_ERR"
      log_sys "TASK5_PIN${pin}_R${rep}_POST"
    done
  done

  echo "=== Stage 6: Cleanup & Disk Check ==="
  cleanup
  ls -la /tmp/p2_* 2>&1 || true
  df -h / /mnt/c
  log_sys "PHASE3B_COMPLETE"
} 2>&1 | tee "$LOG"
