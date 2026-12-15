#!/usr/bin/env bash
set -u
RDIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27"
M27="/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi"

for dom in prose code json; do
  echo "=== Arm B ASI Set-Tree (NO MTP) domain=$dom n=64 ==="
  flock /tmp/asi_bench.lock \
    systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
    taskset -c 0,2 \
    "$RDIR/exp_rigor_27b_spec" \
    --model "$M27" --mode settree --mtp none \
    --ram-budget-mb 5120 --pin-mb 2500 --threads 2 --k-sweet 8 \
    --n-tokens 64 --domain "$dom" \
    --csv-prefix "$RDIR/csv/arm_b" --cold-start \
    > "$RDIR/arm_b_${dom}.out" 2> "$RDIR/arm_b_${dom}.err"
  rc=$?
  echo "ARM_B_${dom}_RC=$rc"
  cat "$RDIR/arm_b_${dom}.out"
  if [ $rc -ne 0 ]; then
    tail -n 15 "$RDIR/arm_b_${dom}.err"
    exit $rc
  fi
done

echo "=== B=1 Parity Check (n=16 per domain = 48 tokens) ==="
for dom in prose code json; do
  flock /tmp/asi_bench.lock \
    systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
    taskset -c 0,2 \
    "$RDIR/exp_rigor_27b_spec" \
    --model "$M27" --mode b1 --mtp none \
    --ram-budget-mb 5120 --pin-mb 3200 --threads 2 --k-sweet 8 \
    --n-tokens 16 --domain "$dom" \
    --csv-prefix "$RDIR/csv/parity_b1" --cold-start \
    > "$RDIR/parity_b1_${dom}.out" 2> "$RDIR/parity_b1_${dom}.err"
  echo "PARITY_B1_${dom}_RC=$?"
  cat "$RDIR/parity_b1_${dom}.out"
done

python3 - "$RDIR/csv" <<'PY'
import sys
d = sys.argv[1]
tot = mis = 0
for dom in ("prose", "code", "json"):
    b1 = open(f"{d}/parity_b1_{dom}_b1_tokens.txt").read().strip().split(",")
    ab = open(f"{d}/arm_b_{dom}_tokens.txt").read().strip().split(",")[:len(b1)]
    m = sum(1 for x, y in zip(b1, ab) if x != y)
    tot += len(b1); mis += m
    print(f"PARITY domain={dom} checked={len(b1)} mismatches={m}")
print(f"PARITY_TOTAL checked={tot} mismatches={mis}")
PY
