#!/usr/bin/env bash
set -u
RDIR="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27"
LBIN="/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
Q4="/tmp/qwen38_27b_q4_0.gguf"
CSV="$RDIR/csv/arm_a_llama_lookup.csv"

gcc -O2 -Wall -Wextra -std=c11 -D_GNU_SOURCE -o "$RDIR/proc_io_wrap" "$RDIR/proc_io_wrap.c" || exit 1
echo "domain,rc,wall_s,n_predict,dec_s,tok_s,n_drafted,n_accept,accept_pct,proc_rb_gb_tok,sdd_gb_tok,vmhwm_mb,cg_peak_mb,majflt,pswpin,pswpout" > "$CSV"

for dom in prose code json; do
  echo "=== Arm A llama-lookup domain=$dom ==="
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
    "$RDIR/proc_io_wrap" \
    "$LBIN/llama-lookup" \
    -m "$Q4" -lm mmap --no-repack \
    -t 2 -c 512 --temp 0 --spec-draft-n-max 7 -n 64 \
    -f "$RDIR/prompts/${dom}.txt" \
    > "$RDIR/arm_a_${dom}.out" 2> "$RDIR/arm_a_${dom}.err"
  rc=$?

  python3 - "$dom" "$rc" "$RDIR/arm_a_${dom}.out" "$RDIR/arm_a_${dom}.err" "$CSV" <<'PY'
import re, sys
dom, rc, out_p, err_p, csv_p = sys.argv[1:]
txt = open(out_p, errors="replace").read() + "\n" + open(err_p, errors="replace").read()
def grab(pat, default="0"):
    m = re.search(pat, txt)
    return m.group(1) if m else default

n_pred = int(grab(r"decoded\s+(\d+)\s+tokens", "64"))
dec_s  = float(grab(r"decoded\s+\d+\s+tokens in\s+([\d.]+)\s+seconds", "0"))
tok_s  = float(grab(r"decoded\s+\d+\s+tokens in\s+[\d.]+\s+seconds,\s+speed:\s+([\d.]+)\s+t/s", "0"))
n_dft  = int(grab(r"n_drafted\s*=\s*(\d+)", "0"))
n_acc  = int(grab(r"n_accept\s*=\s*(\d+)", "0"))
acc_p  = float(grab(r"accept\s*=\s*([\d.]+)%", "0"))
wall_s = float(grab(r"wall_s=([\d.]+)", "0"))
rb     = int(grab(r"proc_rb_bytes=(\d+)", "0"))
sdd    = int(grab(r"sdd_bytes=(\d+)", "0"))
vmhwm  = float(grab(r"vmhwm_mb=([\d.]+)", "0"))
cgp    = float(grab(r"cg_peak_mb=([\d.-]+)", "0"))
maj    = int(grab(r"majflt=(\d+)", "0"))
swi    = int(grab(r"pswpin_delta=(\d+)", "0"))
swo    = int(grab(r"pswpout_delta=(\d+)", "0"))
denom  = max(n_pred, 1)
row = f"{dom},{rc},{wall_s:.3f},{n_pred},{dec_s:.3f},{tok_s:.5f},{n_dft},{n_acc},{acc_p:.2f},{rb/denom/1e9:.4f},{sdd/denom/1e9:.4f},{vmhwm:.1f},{cgp:.1f},{maj},{swi},{swo}"
print("CSV_ROW:", row)
with open(csv_p, "a") as f:
    f.write(row + "\n")
PY
done
cat "$CSV"
