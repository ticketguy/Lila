#!/usr/bin/env bash
set -u
echo "=== Verify 5G cgroup v2 enforcement ==="
systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 bash -c '
  cg=$(cut -d: -f3 /proc/self/cgroup)
  echo "CGROUP=$cg"
  echo "memory.max=$(cat /sys/fs/cgroup${cg}/memory.max)"
  echo "memory.swap.max=$(cat /sys/fs/cgroup${cg}/memory.swap.max)"
'

echo "=== Build llama-lookup and llama-perplexity ==="
cmake --build /home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build \
  --target llama-lookup llama-perplexity -j 2
echo "BUILD_RC=$?"
ls -lh /home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin/llama-lookup \
       /home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin/llama-perplexity
