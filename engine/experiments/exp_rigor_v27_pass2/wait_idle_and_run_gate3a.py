#!/usr/bin/env python3
import fcntl
import os
import subprocess
import time

P2 = "/home/ticketlabs/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
LOCK = "/tmp/asi_bench.lock"


def wait_idle(thresh=0.50, timeout_s=900):
    t0 = time.time()
    while True:
        la = float(open("/proc/loadavg").read().split()[0])
        if la < thresh:
            print(f"CPU_IDLE: loadavg={open('/proc/loadavg').read().strip()}", flush=True)
            return True
        if time.time() - t0 > timeout_s:
            print(f"CPU_WAIT_TIMEOUT: loadavg={open('/proc/loadavg').read().strip()}", flush=True)
            return False
        time.sleep(15)


def main():
    os.chdir(P2)
    with open(LOCK, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if not wait_idle(0.50, 900):
            raise SystemExit(2)

        print("=== Running 0.8B Rebuilt v2.6.1 vs Real v2.6.0 (sealed 0x11) ===", flush=True)
        subprocess.run(["python3", f"{P2}/run_rebuilt_vs_real_v26_sealed_08b.py"], check=True)

        print("=== Cooling down 15s before TinyLlama ===", flush=True)
        time.sleep(15)
        wait_idle(0.50, 300)

        print("=== Running TinyLlama-1.1B-Q4_0 (N=15) ===", flush=True)
        subprocess.run(["python3", f"{P2}/run_tinyllama_q4_0_bench.py"], check=True)

        for p in ["/tmp/p2_tinyllama_q4_0.asi", "/tmp/p2_tinyllama_q4_0x2.asi", "/tmp/v26_r4_sealed.asi"]:
            if os.path.exists(p):
                os.remove(p)
        print("=== GATE3A_RUNS_COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
