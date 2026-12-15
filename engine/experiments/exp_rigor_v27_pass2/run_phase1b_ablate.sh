#!/usr/bin/env bash
set -euo pipefail
P2="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
KLD="/tmp/p2_08b_q4km.kld"
GGUF="/tmp/p2_08b_q4km.gguf"

make -C "$P2" exp_p2_ppl
g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra -I/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/include "$P2/asi_convert_p2.cpp" -o "$P2/asi_convert_p2"

CONV="$P2/asi_convert_p2"
PPL="$P2/exp_p2_ppl"

echo "=== Converting B1..B4 variants ==="
"$CONV" "$GGUF" /tmp/p2_b1_q4_0.asi --requant q4_0 --wafer-align 262144
"$CONV" "$GGUF" /tmp/p2_b2_ssm_gates.asi --requant q4_repack --keep-ssm-gates --wafer-align 262144
"$CONV" "$GGUF" /tmp/p2_b3_sensitive.asi --requant q4_repack --keep-sensitive --wafer-align 262144
"$CONV" "$GGUF" /tmp/p2_b4_l0_6.asi --requant q4_repack --layer-range 0 6 --wafer-align 262144
"$CONV" "$GGUF" /tmp/p2_b4_l6_12.asi --requant q4_repack --layer-range 6 12 --wafer-align 262144
"$CONV" "$GGUF" /tmp/p2_b4_l12_18.asi --requant q4_repack --layer-range 12 18 --wafer-align 262144
"$CONV" "$GGUF" /tmp/p2_b4_l18_24.asi --requant q4_repack --layer-range 18 24 --wafer-align 262144

ls -lh /tmp/p2_b*.asi

exec 9>/tmp/asi_bench.lock
flock 9

for tag_model in \
  "b1_q4_0:/tmp/p2_b1_q4_0.asi" \
  "b2_ssm_gates:/tmp/p2_b2_ssm_gates.asi" \
  "b3_sensitive:/tmp/p2_b3_sensitive.asi" \
  "b4_l0_6:/tmp/p2_b4_l0_6.asi" \
  "b4_l6_12:/tmp/p2_b4_l6_12.asi" \
  "b4_l12_18:/tmp/p2_b4_l12_18.asi" \
  "b4_l18_24:/tmp/p2_b4_l18_24.asi"; do
  tag="${tag_model%%:*}"
  mdl="${tag_model#*:}"
  echo "=== $tag (2 chunks = 510 tok) ==="
  taskset -c 0,2 "$PPL" --model "$mdl" --kld "$KLD" --pin-mb 1024 --batch 64 --max-chunks 2 \
    > "$P2/logs/p1b_${tag}.out" 2> "$P2/logs/p1b_${tag}.err"
  cat "$P2/logs/p1b_${tag}.out"
done

echo "=== B5: Full 8 chunks (2040 tok) on best candidate ==="
# Pick best among b1_q4_0, b2_ssm_gates, b3_sensitive by kl_cut16
BEST_MDL=$(python3 - <<'PY'
import re, glob
best = (1e9, None)
for p in ["/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/p1b_b1_q4_0.out",
          "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/p1b_b2_ssm_gates.out",
          "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/p1b_b3_sensitive.out"]:
    s = open(p).read()
    m = re.search(r"kl_cut16=([0-9.]+)", s)
    if m:
        v = float(m.group(1))
        if v < best[0]:
            best = (v, p)
name = best[1].split("p1b_")[1].replace(".out", "")
print(f"/tmp/p2_{name}.asi")
PY
)
echo "BEST_MDL=$BEST_MDL"
taskset -c 0,2 "$PPL" --model "$BEST_MDL" --kld "$KLD" --pin-mb 1024 --batch 64 --max-chunks 8 \
  --csv "$P2/logs/p1b_best_2040.csv" > "$P2/logs/p1b_best_2040.out" 2> "$P2/logs/p1b_best_2040.err"
cat "$P2/logs/p1b_best_2040.out"
python3 "$P2/bootstrap_ci.py" "$P2/logs/p1b_best_2040.csv" | tee "$P2/logs/p1b_best_bootstrap.txt"
