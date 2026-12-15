#!/usr/bin/env bash
set -euo pipefail
P2="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
KLD="/tmp/p2_08b_q4km.kld"

make -C "$P2" exp_p2_ppl

exec 9>/tmp/asi_bench.lock
flock 9

echo "=== A2: ASI exact Q4_K_M weights (Sieve ON K=2048) ==="
taskset -c 0,2 \
  "$P2/exp_p2_ppl" --model /tmp/p2_08b_q4km_exact.asi --kld "$KLD" --pin-mb 1024 --batch 64 --sieve 1 --sieve-k 2048 --fp32-dot 0 \
  --csv "$P2/logs/p1a_a2_exact_sieve.csv" > "$P2/logs/p1a_a2.out" 2> "$P2/logs/p1a_a2.err"
cat "$P2/logs/p1a_a2.out"

echo "=== A3: ASI heretic Q4_REPACK (Sieve OFF, Q8_64 ON) ==="
taskset -c 0,2 \
  "$P2/exp_p2_ppl" --model /tmp/p2_08b_heretic_q4r.asi --kld "$KLD" --pin-mb 1024 --batch 64 --sieve 0 --fp32-dot 0 \
  --csv "$P2/logs/p1a_a3_heretic_q4r.csv" > "$P2/logs/p1a_a3.out" 2> "$P2/logs/p1a_a3.err"
cat "$P2/logs/p1a_a3.out"

echo "=== A4: ASI heretic Q4_REPACK (Sieve OFF, FP32-dot ON) ==="
taskset -c 0,2 \
  "$P2/exp_p2_ppl" --model /tmp/p2_08b_heretic_q4r.asi --kld "$KLD" --pin-mb 1024 --batch 64 --sieve 0 --fp32-dot 1 \
  --csv "$P2/logs/p1a_a4_heretic_q4r_fp32dot.csv" > "$P2/logs/p1a_a4.out" 2> "$P2/logs/p1a_a4.err"
cat "$P2/logs/p1a_a4.out"

echo "=== A5: ASI lila_qwen35_08b_trained.asi (Q6_K, Sieve OFF) ==="
taskset -c 0,2 \
  "$P2/exp_p2_ppl" --model /home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi --kld "$KLD" --pin-mb 1024 --batch 64 --sieve 0 --fp32-dot 0 \
  --csv "$P2/logs/p1a_a5_trained_q6k.csv" > "$P2/logs/p1a_a5.out" 2> "$P2/logs/p1a_a5.err"
cat "$P2/logs/p1a_a5.out"

echo "=== Bootstrap 95% CIs ==="
python3 "$P2/bootstrap_ci.py" "$P2"/logs/p1a_a*.csv | tee "$P2/logs/p1a_bootstrap.txt"
