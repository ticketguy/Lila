#!/usr/bin/env bash
set -u
RDIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27"
QDIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_quartz_static_pin"
LBIN="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
M27="/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi"
Q4="/tmp/qwen38_27b_q4_0.gguf"

mkdir -p "$RDIR/csv" "$RDIR/prompts"

echo "=== 1A. Optional --pin-mb 3700 check (n=4, 5G cgroup) ==="
flock /tmp/asi_bench.lock \
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
  taskset -c 0,2 \
  "$QDIR/exp_quartz_bench" \
  --model "$M27" --ram-budget-mb 5120 --pin-mb 3700 \
  --threads 2 --n-tokens 4 --prompt-tokens 9707 --cold-start \
  > "$RDIR/pin_3700.txt" 2> "$RDIR/pin_3700.err"
rc3700=$?
echo "PIN3700_RC=$rc3700"
cat "$RDIR/pin_3700.txt"

BEST_PIN=3200
if [ $rc3700 -eq 0 ] && [ -s "$RDIR/pin_3700.txt" ]; then
  read -r cg3700 sw3700 med3700 <<< "$(python3 -c '
import re
s=open("'"$RDIR"'/pin_3700.txt").read()
cg=float(re.search(r"cg_peak_mb=([0-9.]+)",s).group(1))
sw=int(re.search(r"pswpout_delta=([0-9]+)",s).group(1))
med=float(re.search(r"med_s_tok=([0-9.]+)",s).group(1))
print(cg, sw, med)
')"
  echo "3700 parsed: cg=$cg3700 sw=$sw3700 med=$med3700"
  ok3700=$(python3 -c "print(1 if ($cg3700 <= 4650 and $sw3700 == 0 and $med3700 < 28.02) else 0)")
  if [ "$ok3700" = "1" ]; then
    BEST_PIN=3700
    echo "=== 1B. Optional --pin-mb 3900 check (n=4, 5G cgroup) ==="
    flock /tmp/asi_bench.lock \
      systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 \
      taskset -c 0,2 \
      "$QDIR/exp_quartz_bench" \
      --model "$M27" --ram-budget-mb 5120 --pin-mb 3900 \
      --threads 2 --n-tokens 4 --prompt-tokens 9707 --cold-start \
      > "$RDIR/pin_3900.txt" 2> "$RDIR/pin_3900.err"
    rc3900=$?
    echo "PIN3900_RC=$rc3900"
    cat "$RDIR/pin_3900.txt"
    if [ $rc3900 -eq 0 ] && [ -s "$RDIR/pin_3900.txt" ]; then
      ok3900=$(python3 -c '
import re
s=open("'"$RDIR"'/pin_3900.txt").read()
cg=float(re.search(r"cg_peak_mb=([0-9.]+)",s).group(1))
sw=int(re.search(r"pswpout_delta=([0-9]+)",s).group(1))
med=float(re.search(r"med_s_tok=([0-9.]+)",s).group(1))
print(1 if (cg <= 4850 and sw == 0 and med < '"$med3700"') else 0)
')
      if [ "$ok3900" = "1" ]; then
        BEST_PIN=3900
      fi
    fi
  fi
fi
echo "$BEST_PIN" > "$RDIR/best_pin_b1.txt"
echo "BEST_PIN_B1=$BEST_PIN"

echo "=== 2A. llama.cpp --mmap cold load + pp64 (5G cgroup) ==="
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
  "$QDIR/proc_io_wrap" \
  "$LBIN/llama-bench" \
  -m "$Q4" -lm mmap --repack 0 --no-warmup -o json \
  -t 2 -p 64 -n 0 -r 1 \
  > "$RDIR/llama_27b_pp64.json" 2> "$RDIR/llama_27b_pp64.err"
echo "LLAMA_PP64_RC=$?"
cat "$RDIR/llama_27b_pp64.json"
cat "$RDIR/llama_27b_pp64.err"
