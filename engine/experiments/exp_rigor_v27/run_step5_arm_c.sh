#!/usr/bin/env bash
set -u
RDIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27"
M27="/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi"
MTP="/home/ticket/workspaces/lila/source/engine/experiments/exp_t3_mtp_self_spec/mtp_blk64_q4r.bin"

for dom in prose code json; do
  echo "=== Arm C ASI MTP+Set-Tree domain=$dom n=64 (--pin-mb 1900) ==="
  flock /tmp/asi_bench.lock \
    systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
    taskset -c 0,2 \
    "$RDIR/exp_rigor_27b_spec" \
    --model "$M27" --mode mtp_settree --mtp "$MTP" \
    --ram-budget-mb 5120 --pin-mb 1900 --threads 2 --k-sweet 8 \
    --n-tokens 64 --domain "$dom" \
    --csv-prefix "$RDIR/csv/arm_c" --cold-start \
    > "$RDIR/arm_c_${dom}.out" 2> "$RDIR/arm_c_${dom}.err"
  rc=$?
  echo "ARM_C_${dom}_RC=$rc"
  cat "$RDIR/arm_c_${dom}.out"
  if [ $rc -ne 0 ]; then
    tail -n 15 "$RDIR/arm_c_${dom}.err"
    exit $rc
  fi
done

python3 - "$RDIR/csv" <<'PY'
import sys
d = sys.argv[1]
tot = mis = 0
for dom in ("prose", "code", "json"):
    ab = open(f"{d}/arm_b_{dom}_tokens.txt").read().strip().split(",")
    ac = open(f"{d}/arm_c_{dom}_tokens.txt").read().strip().split(",")
    m = sum(1 for x, y in zip(ab, ac) if x != y)
    tot += len(ab); mis += m
    print(f"PARITY_BC domain={dom} checked={len(ab)} mismatches={m}")
print(f"PARITY_BC_TOTAL checked={tot} mismatches={mis}")
PY
