#!/usr/bin/env bash
set -u
df -BG /mnt/c
avail=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc '0-9')
if [ "${avail:-0}" -lt 22 ]; then
  echo "INSUFFICIENT_DISK: ${avail:-0}G"
  exit 1
fi
flock /tmp/asi_bench.lock \
  /home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin/llama-quantize \
  --allow-requantize \
  "/mnt/c/Workstation/AI-Models/Language/Qwen/AtomicChat-Qwen3.8-27B-Uncensored/Qwen3.8-27B-Uncensored-Q8_0.gguf" \
  /tmp/qwen38_27b_q4_0.gguf Q4_0 2 \
  > /home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/quantize.log 2>&1
rc=$?
echo "QUANTIZE_RC=$rc"
if [ $rc -eq 0 ] && [ -f /tmp/qwen38_27b_q4_0.gguf ]; then
  stat -c'%s' /tmp/qwen38_27b_q4_0.gguf
  ls -lh /tmp/qwen38_27b_q4_0.gguf
else
  tail -n 40 /home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/quantize.log
  exit 1
fi
