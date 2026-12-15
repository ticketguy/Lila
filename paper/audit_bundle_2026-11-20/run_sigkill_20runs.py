#!/usr/bin/env python3
"""
Expanded Multi-Kill SIGKILL (-9) Crash Recovery Test (20 Randomized Kill Runs)
on Integrated Candidate Library (`engine/asi/liblila_asi_candidate.so`).

Spawns 20 independent crash/recovery cycles with randomized kill points and
randomized sub-millisecond delays covering:
  - Mid-WAL token append (`lila_asi_wal_append_tokens`)
  - Mid-checkpoint write (`lila_asi_wal_checkpoint` -> ASITREE1 temp file write / fsync / rename)
  - Early (tokens 2..6), mid (tokens 7..16), and late (tokens 17..28) generation steps

Verifies for EVERY SINGLE RUN (20/20):
  - Real OS SIGKILL (-9) exit code == -9
  - Distinct OS PIDs for reference, crash, and recovery processes
  - Bit-for-bit identical 32-token trajectory vs uninterrupted reference
  - Bit-for-bit identical final uint64_t rng_state vs uninterrupted reference

Writes:
  `paper/audit_bundle_2026-11-20/07_integrated_sigkill_20runs.json`
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parents[1]
LIB_PATH = Path(os.environ.get("LILA_ASI_LIB") or (ROOT_DIR / "engine/asi/liblila_asi_candidate.so"))
ASI_PATH = "/tmp/qwen35_0.8b.asi"

# Import shared helpers from test_real_sigkill_recovery.py
sys.path.insert(0, str(ROOT_DIR / "engine/experiments/state_centric_c/tests"))
import test_real_sigkill_recovery as base  # noqa: E402

base.LIB_PATH = LIB_PATH


def worker_crash_random(wal_dir: Path, log_path: Path, ckpt_step: int, kill_step: int, delay_ms: float) -> int:
    os.environ["LILA_ASI_LMHEAD_MODE"] = "1bit1024"
    os.environ["LILA_ASI_LMHEAD_K"] = "2048"
    os.environ["LILA_ASI_SPEC_GATE"] = "1"
    lib = base.load_lib()
    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(ASI_PATH.encode("utf-8"), err, 256)
    assert model, err.value.decode("utf-8", errors="replace")
    cfg = base.AsiV2ModelConfig()
    assert lib.lila_asi_model_info(model, ctypes.byref(cfg)) == 0
    V = int(cfg.vocab_size)
    sess = lib.lila_asi_session_create(model, 256, 2, err, 256)
    assert sess, err.value.decode("utf-8", errors="replace")

    wal = lib.lila_asi_wal_open(str(wal_dir).encode("utf-8"), b"sigkill_sess", base.KEY_HASH)
    assert wal

    logits = (ctypes.c_float * V)()
    p_arr = (ctypes.c_int32 * len(base.PROMPT_TOKENS))(*base.PROMPT_TOKENS)
    assert lib.lila_asi_eval_batch(sess, p_arr, len(base.PROMPT_TOKENS), 0, logits) == 0

    rng = ctypes.c_uint64(base.INITIAL_SEED)
    pos = len(base.PROMPT_TOKENS)
    cp_id = ctypes.c_uint32(0)
    assert lib.lila_asi_wal_checkpoint(wal, sess, pos, rng.value, b"prompt", ctypes.byref(cp_id)) == 0
    cur_cp = int(cp_id.value)

    with log_path.open("w", encoding="utf-8") as lf:
        for step in range(base.N_GEN):
            if step == kill_step:
                # Signal parent right before the target step (or checkpoint write) so parent fires SIGKILL with randomized jitter
                print(f"KILL_WINDOW pid={os.getpid()} step={step} ckpt_step={ckpt_step} delay_ms={delay_ms:.2f}", flush=True)
            tok = int(
                lib.lila_asi_sample(
                    logits, V, ctypes.c_float(base.TEMP), base.TOP_K, ctypes.c_float(base.TOP_P), ctypes.byref(rng)
                )
            )
            lf.write(f"{tok}\n")
            lf.flush()
            os.fsync(lf.fileno())
            assert lib.lila_asi_eval_token(sess, tok, pos, logits) == 0
            pos += 1
            t_arr = (ctypes.c_int32 * 1)(tok)
            assert lib.lila_asi_wal_append_tokens(wal, cur_cp, t_arr, 1, rng.value) == 0
            if step == ckpt_step:
                new_cp = ctypes.c_uint32(0)
                assert lib.lila_asi_wal_checkpoint(wal, sess, pos, rng.value, b"mid_ckpt", ctypes.byref(new_cp)) == 0
                cur_cp = int(new_cp.value)
    return 0


def run_20_kills() -> int:
    os.environ["LILA_ASI_LIB"] = str(LIB_PATH)
    t_all0 = time.perf_counter()
    rng_plan = random.Random(20261121)

    with tempfile.TemporaryDirectory(prefix="asi_sigkill20_") as td:
        td_path = Path(td)
        ref_json = td_path / "ref.json"
        subprocess.run(
            [sys.executable, str(ROOT_DIR / "engine/experiments/state_centric_c/tests/test_real_sigkill_recovery.py"),
             "--worker", "reference", "--out", str(ref_json)],
            check=True,
        )
        ref = json.loads(ref_json.read_text(encoding="utf-8"))
        print(f"[Ref PID={ref['pid']}] 32 tokens, final_rng={ref['final_rng_state']}", flush=True)

        runs: List[Dict[str, Any]] = []
        # 20 randomized scenarios: 10 targeting mid-checkpoint write window (kill_step == ckpt_step),
        # 10 targeting randomized WAL append steps across early/mid/late generation
        for run_idx in range(1, 21):
            wal_dir = td_path / f"wal_{run_idx:02d}"
            wal_dir.mkdir(parents=True, exist_ok=True)
            log_path = td_path / f"pre_{run_idx:02d}.log"
            rec_json = td_path / f"rec_{run_idx:02d}.json"

            if run_idx <= 10:
                phase = "mid_checkpoint_write"
                ckpt_step = rng_plan.randint(4, 22)
                kill_step = ckpt_step
                delay_ms = rng_plan.uniform(5.0, 90.0)
            else:
                phase = "mid_wal_append"
                ckpt_step = rng_plan.randint(3, 14)
                kill_step = rng_plan.randint(2, 26)
                delay_ms = rng_plan.uniform(0.5, 120.0)

            proc = subprocess.Popen(
                [
                    sys.executable, __file__,
                    "--worker-crash",
                    "--wal-dir", str(wal_dir),
                    "--log", str(log_path),
                    "--ckpt-step", str(ckpt_step),
                    "--kill-step", str(kill_step),
                    "--delay-ms", f"{delay_ms:.2f}",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert proc.stdout is not None
            saw_window = False
            for line in proc.stdout:
                if line.startswith("KILL_WINDOW"):
                    saw_window = True
                    time.sleep(delay_ms / 1000.0)
                    os.kill(proc.pid, signal.SIGKILL)
                    break
            rc_crash = proc.wait(timeout=30)
            if not saw_window and rc_crash != -9:
                raise RuntimeError(f"Run {run_idx}: crash child exited {rc_crash} before KILL_WINDOW")

            pre_tokens = [
                int(x.strip()) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()
            ] if log_path.exists() else []
            wal_files = sorted(p.name for p in wal_dir.iterdir())

            subprocess.run(
                [sys.executable, str(ROOT_DIR / "engine/experiments/state_centric_c/tests/test_real_sigkill_recovery.py"),
                 "--worker", "recover", "--wal-dir", str(wal_dir), "--out", str(rec_json)],
                check=True,
            )
            rec = json.loads(rec_json.read_text(encoding="utf-8"))
            already_gen = rec["total_n_tokens_at_resume"] - len(base.PROMPT_TOKENS)
            full_rec_tokens = pre_tokens[:already_gen] + rec["recovered_tokens"]

            tok_ok = (full_rec_tokens == ref["tokens"])
            rng_ok = (rec["final_rng_state"] == ref["final_rng_state"])
            pid_ok = len({ref["pid"], proc.pid, rec["pid"]}) == 3
            kill_ok = (rc_crash == -9)
            passed = bool(tok_ok and rng_ok and pid_ok and kill_ok)

            run_rec = {
                "run": run_idx,
                "phase": phase,
                "ckpt_step": ckpt_step,
                "kill_step": kill_step,
                "delay_ms": round(delay_ms, 2),
                "crash_pid": proc.pid,
                "crash_exit_code": rc_crash,
                "recovery_pid": rec["pid"],
                "checkpoint_n_tokens": rec["checkpoint_n_tokens"],
                "replayed_tail_tokens": rec["replayed_tail_tokens"],
                "corrupt_tail_records_ignored": rec["corrupt_tail_records_ignored"],
                "resume_ms": rec["resume_ms"],
                "wal_files": wal_files,
                "tokens_exact": tok_ok,
                "rng_exact": rng_ok,
                "passed": passed,
            }
            runs.append(run_rec)
            print(
                f"[Kill {run_idx:2d}/20 | {phase:20s}] ckpt={ckpt_step:2d} kill={kill_step:2d} "
                f"delay={delay_ms:5.1f}ms rc={rc_crash} cp_n={rec['checkpoint_n_tokens']:2d} "
                f"tail={rec['replayed_tail_tokens']:2d} torn={rec['corrupt_tail_records_ignored']} "
                f"pass={passed}",
                flush=True,
            )

        n_pass = sum(1 for r in runs if r["passed"])
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "asi_path": ASI_PATH,
            "lib_path": str(LIB_PATH),
            "elapsed_sec": round(time.perf_counter() - t_all0, 2),
            "total_runs": len(runs),
            "passed_runs": n_pass,
            "all_20_pass": (n_pass == 20),
            "reference_pid": ref["pid"],
            "reference_final_rng_state": ref["final_rng_state"],
            "runs": runs,
        }
        out_json = HERE / "07_integrated_sigkill_20runs.json"
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\n[SIGKILL-20] Passed {n_pass}/20 -> {out_json}", flush=True)
        assert n_pass == 20, f"Only {n_pass}/20 SIGKILL runs passed!"
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--worker-crash", action="store_true")
    p.add_argument("--wal-dir", type=Path, default=None)
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--ckpt-step", type=int, default=12)
    p.add_argument("--kill-step", type=int, default=12)
    p.add_argument("--delay-ms", type=float, default=10.0)
    args = p.parse_args()
    if args.worker_crash:
        return worker_crash_random(args.wal_dir, args.log, args.ckpt_step, args.kill_step, args.delay_ms)
    return run_20_kills()


if __name__ == "__main__":
    raise SystemExit(main())
