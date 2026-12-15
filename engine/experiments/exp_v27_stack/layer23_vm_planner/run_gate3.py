import os
import subprocess

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.abspath(os.path.join(BASE, "..", "models", "qwen35_08b_v27_vm.asi"))
CLI = os.path.join(BASE, "asi-v27-vm-cli")

def drop_pagecache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)

def main():
    ref_tokens = None
    for b in [1, 2, 4]:
        drop_pagecache(MODEL)
        cmd = [
            "flock", "/tmp/asi_bench.lock",
            "taskset", "-c", "0,2",
            CLI,
            "--model", MODEL,
            "--tokens", "760,6511,314,9338,374",
            "--max-tokens", "16",
            "--threads", "2",
            "--ram-budget-mb", "192",
            "--batch", str(b),
            "--check-pagecache",
        ]
        print(f"=== Gate 3 (B={b}, budget=192 MiB) ===")
        out = subprocess.check_output(cmd, text=True)
        print(out.strip())
        for line in out.splitlines():
            if line.startswith("TOKENS:"):
                toks = line[7:]
                if ref_tokens is None:
                    ref_tokens = toks
                else:
                    assert toks == ref_tokens, f"B={b} token mismatch: {toks} != {ref_tokens}"
    print("GATE 3 ALL BATCHES (B=1, 2, 4) PASS!")

if __name__ == "__main__":
    main()
