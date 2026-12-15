#!/usr/bin/env bash
set -euo pipefail
P2="/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"

echo "=== Phase 1A: Verify Two-Path Auto-Detect Converter ==="
"$P2/asi_convert_p2" /tmp/p2_08b_q4km.gguf /tmp/p2_08b_auto.asi --requant auto --wafer-align 262144 --build-sieve
"$P2/asi_convert_p2" /tmp/p2_08b_q4km.gguf /tmp/p2_08b_auto2.asi --requant q4_repack --wafer-align 262144 --build-sieve

python3 - <<'PY'
import hashlib, struct

def read_weights_sha_and_meta(path):
    with open(path, "rb") as f:
        hdr = f.read(64)
        magic, ver, arch, flags, n_sec, res, tot, tbl_off = struct.unpack_from("<IIIIIIQQ", hdr, 0)
        f.seek(tbl_off)
        secs = [struct.unpack("<IIQQQ", f.read(32)) for _ in range(n_sec)]
        w_sha = None
        meta = None
        for stype, sflags, off, sz, csum in secs:
            f.seek(off)
            if stype == 0x02:
                h = hashlib.sha256()
                rem = sz
                while rem > 0:
                    chunk = f.read(min(rem, 4 * 1024 * 1024))
                    h.update(chunk)
                    rem -= len(chunk)
                w_sha = h.hexdigest()
            elif stype == 0x08:
                meta = f.read(sz).decode("utf-8")
        return w_sha, meta

sha_ref, _ = read_weights_sha_and_meta("/tmp/p2_08b_q4km_exact.asi")
sha_a1, meta_a1 = read_weights_sha_and_meta("/tmp/p2_08b_auto.asi")
sha_a2, meta_a2 = read_weights_sha_and_meta("/tmp/p2_08b_auto2.asi")
print("REF_WEIGHTS_SHA256:", sha_ref)
print("AUTO_SHA256:       ", sha_a1, "MATCH=", sha_a1 == sha_ref)
print("GUARD_SHA256:      ", sha_a2, "MATCH=", sha_a2 == sha_ref)
print("AUTO_META:         ", meta_a1)
print("GUARD_META:        ", meta_a2)
assert sha_a1 == sha_ref and sha_a2 == sha_ref, "Weight payload mismatch!"
assert "path_a_lossless_native" in meta_a1 and "path_a_lossless_native" in meta_a2
print("GATE_1A_PASS")
PY

rm -f /tmp/p2_08b_auto.asi /tmp/p2_08b_auto2.asi

echo "=== Phase 2: Compile & Run 27B Lossless rANS Probe ==="
g++ -O3 -march=native -Wall -Wextra -std=c++17 -fopenmp "$P2/rans_probe.cpp" -o "$P2/rans_probe"
flock /tmp/asi_bench.lock taskset -c 0,2 "$P2/rans_probe" \
  /home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi 16 \
  | tee "$P2/logs/phase2_rans_probe.txt"
