#!/usr/bin/env bash
set -euo pipefail
P2="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
CONV="/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer1_convert/asi-convert-v27"
LBIN="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
TXT="$P2/heldout_mixed_2048.txt"
KLD="/tmp/p2_08b_q4km.kld"

make -C "$P2" exp_p2_ppl

echo "=== Converting /tmp/p2_08b_q4km.gguf (none & q4_repack) ==="
"$CONV" /tmp/p2_08b_q4km.gguf /tmp/p2_08b_q4km_exact.asi --requant none --wafer-align 262144 --build-sieve
"$CONV" /tmp/p2_08b_q4km.gguf /tmp/p2_08b_heretic_q4r.asi --requant q4_repack --wafer-align 262144 --build-sieve

echo "=== Reference llama-perplexity (-c 512 --chunks 8 => 2040 scored tokens) ==="
flock /tmp/asi_bench.lock taskset -c 0,2 \
  "$LBIN/llama-perplexity" \
  -m /tmp/p2_08b_q4km.gguf -lm mmap --no-repack -t 2 -c 512 --chunks 8 \
  --save-all-logits "$KLD" -f "$TXT" \
  > "$P2/logs/p1a_llama_08b.out" 2> "$P2/logs/p1a_llama_08b.err"
grep -E "calculating perplexity|Final estimate" "$P2/logs/p1a_llama_08b.err" || true

echo "=== A1: ASI exact Q4_K_M weights (Sieve OFF, Q8_K ON) ==="
flock /tmp/asi_bench.lock taskset -c 0,2 \
  "$P2/exp_p2_ppl" --model /tmp/p2_08b_q4km_exact.asi --kld "$KLD" --pin-mb 1024 --batch 64 --sieve 0 --fp32-dot 0 \
  --csv "$P2/logs/p1a_a1_exact_q4km.csv" > "$P2/logs/p1a_a1.out" 2> "$P2/logs/p1a_a1.err"
cat "$P2/logs/p1a_a1.out"

echo "=== A2: ASI exact Q4_K_M weights (Sieve ON K=2048) ==="
flock /tmp/asi_bench.lock taskset -c 0,2 \
  "$P2/exp_p2_ppl" --model /tmp/p2_08b_q4km_exact.asi --kld "$KLD" --pin-mb 1024 --batch 64 --sieve 1 --sieve-k 2048 --fp32-dot 0 \
  --csv "$P2/logs/p1a_a2_exact_sieve.csv" > "$P2/logs/p1a_a2.out" 2> "$P2/logs/p1a_a2.err"
cat "$P2/logs/p1a_a2.out"

echo "=== A3: ASI heretic Q4_REPACK (Sieve OFF, Q8_64 ON) ==="
flock /tmp/asi_bench.lock taskset -c 0,2 \
  "$P2/exp_p2_ppl" --model /tmp/p2_08b_heretic_q4r.asi --kld "$KLD" --pin-mb 1024 --batch 64 --sieve 0 --fp32-dot 0 \
  --csv "$P2/logs/p1a_a3_heretic_q4r.csv" > "$P2/logs/p1a_a3.out" 2> "$P2/logs/p1a_a3.err"
cat "$P2/logs/p1a_a3.out"

echo "=== A4: ASI heretic Q4_REPACK (Sieve OFF, FP32-dot ON) ==="
flock /tmp/asi_bench.lock taskset -c 0,2 \
  "$P2/exp_p2_ppl" --model /tmp/p2_08b_heretic_q4r.asi --kld "$KLD" --pin-mb 1024 --batch 64 --sieve 0 --fp32-dot 1 \
  --csv "$P2/logs/p1a_a4_heretic_q4r_fp32dot.csv" > "$P2/logs/p1a_a4.out" 2> "$P2/logs/p1a_a4.err"
cat "$P2/logs/p1a_a4.out"

echo "=== A5: ASI lila_qwen35_08b_trained.asi (Q6_K, Sieve OFF) ==="
flock /tmp/asi_bench.lock taskset -c 0,2 \
  "$P2/exp_p2_ppl" --model /home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi --kld "$KLD" --pin-mb 1024 --batch 64 --sieve 0 --fp32-dot 0 \
  --csv "$P2/logs/p1a_a5_trained_q6k.csv" > "$P2/logs/p1a_a5.out" 2> "$P2/logs/p1a_a5.err"
cat "$P2/logs/p1a_a5.out"

echo "=== Bootstrap 95% CIs ==="
python3 "$P2/bootstrap_ci.py" "$P2"/logs/p1a_a*.csv | tee "$P2/logs/p1a_bootstrap.txt"
