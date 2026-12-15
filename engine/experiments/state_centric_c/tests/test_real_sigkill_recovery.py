#!/usr/bin/env python3
"""
Rigorous Exp E06 Audit — Real OS SIGKILL (kill -9) Process-Kill Crash Recovery Test.

Runs 3 separate OS processes using liblila_asi_state_centric.so on /tmp/qwen35_0.8b.asi:
  1. Reference child process: generates 32 tokens (temp=0.7, top_k=40, top_p=0.95,
     fixed seed=0xDEADBEEFCAFEBABE) uninterrupted, saving exact 32 token IDs & final rng_state.
  2. Crash child process: enables Session WAL, checkpoints at prompt + token 12,
     durably appends each token + rng_state to WAL, prints READY_FOR_SIGKILL after
     token 18, and continues generating — parent immediately sends real OS SIGKILL (-9)
     and verifies returncode == -9.
  3. Brand-new Recovery child process: opens ONLY the WAL + checkpoint files on disk,
     calls lila_asi_wal_resume(), and finishes generating to token 32.

Verifies:
  - Child exit code == -9 (real OS SIGKILL)
  - Bit-for-bit identical 32-token sequence vs uninterrupted reference
  - Bit-for-bit identical final uint64_t rng_state vs uninterrupted reference

Saves JSON to:
  source/paper/audit_bundle_2026-11-20/06_e06_sigkill_recovery.json
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

EXP_DIR = Path(__file__).resolve().parents[1]
ENGINE_DIR = EXP_DIR.parents[1]
ROOT_DIR = ENGINE_DIR.parent
AUDIT_DIR = ROOT_DIR / "paper" / "audit_bundle_2026-11-20"
LIB_PATH = Path(os.environ.get("LILA_ASI_LIB") or (EXP_DIR / "build" / "liblila_asi_state_centric.so"))
ASI_PATH = "/tmp/qwen35_0.8b.asi"

# Fixed real Qwen3.5 prompt tokens ("<|im_start|>user\nExplain how a compass works.<|im_end|>\n<|im_start|>assistant\n")
PROMPT_TOKENS = [248045, 872, 198, 840, 20772, 1268, 264, 34254, 4375, 13, 248046, 198, 248045, 77091, 198]
INITIAL_SEED = 0xDEADBEEFCAFEBABE
N_GEN = 32
TEMP = 0.7
TOP_K = 40
TOP_P = 0.95
KEY_HASH = bytes([0xA5] * 32)


class AsiV2ModelConfig(ctypes.Structure):
    _fields_ = [
        ("arch_id", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("intermediate_size", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("rope_dim", ctypes.c_uint32),
        ("rope_theta", ctypes.c_float),
        ("rms_norm_eps", ctypes.c_float),
        ("embed_scale", ctypes.c_float),
        ("full_attention_interval", ctypes.c_uint32),
        ("ssm_conv_kernel", ctypes.c_uint32),
        ("ssm_state_size", ctypes.c_uint32),
        ("ssm_group_count", ctypes.c_uint32),
        ("ssm_inner_size", ctypes.c_uint32),
        ("ssm_time_step_rank", ctypes.c_uint32),
        ("default_quant_type", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 4),
    ]


class AsiWalResumeInfo(ctypes.Structure):
    _fields_ = [
        ("restored_cp_id", ctypes.c_uint32),
        ("checkpoint_n_tokens", ctypes.c_uint32),
        ("replayed_tail_tokens", ctypes.c_uint32),
        ("total_n_tokens", ctypes.c_uint32),
        ("rng_state", ctypes.c_uint64),
        ("corrupt_tail_records_ignored", ctypes.c_uint32),
    ]


def load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.lila_asi_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.lila_asi_open.restype = ctypes.c_void_p
    lib.lila_asi_close.argtypes = [ctypes.c_void_p]
    lib.lila_asi_model_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsiV2ModelConfig)]
    lib.lila_asi_model_info.restype = ctypes.c_int

    lib.lila_asi_session_create.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.lila_asi_session_create.restype = ctypes.c_void_p
    lib.lila_asi_session_free.argtypes = [ctypes.c_void_p]

    lib.lila_asi_eval_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_asi_eval_batch.restype = ctypes.c_int

    lib.lila_asi_eval_token.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_asi_eval_token.restype = ctypes.c_int

    lib.lila_asi_sample.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_float,
        ctypes.c_uint32, ctypes.c_float, ctypes.POINTER(ctypes.c_uint64)
    ]
    lib.lila_asi_sample.restype = ctypes.c_int32

    lib.lila_asi_wal_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.lila_asi_wal_open.restype = ctypes.c_void_p
    lib.lila_asi_wal_close.argtypes = [ctypes.c_void_p]

    lib.lila_asi_wal_checkpoint.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_uint64, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32)
    ]
    lib.lila_asi_wal_checkpoint.restype = ctypes.c_int

    lib.lila_asi_wal_append_tokens.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32, ctypes.c_uint64
    ]
    lib.lila_asi_wal_append_tokens.restype = ctypes.c_int

    lib.lila_asi_wal_resume.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(AsiWalResumeInfo)
    ]
    lib.lila_asi_wal_resume.restype = ctypes.c_int
    return lib


def _setup_env() -> None:
    os.environ["LILA_ASI_LMHEAD_MODE"] = "1bit1024"
    os.environ["LILA_ASI_LMHEAD_K"] = "2048"
    os.environ["LILA_ASI_SPECULATIVE"] = "0"
    os.environ["LILA_ASI_ADAPTIVE_MARGIN"] = "0"


def worker_reference(out_path: Path) -> int:
    _setup_env()
    lib = load_lib()
    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(ASI_PATH.encode(), err, len(err))
    assert model, err.value.decode()
    cfg = AsiV2ModelConfig()
    assert lib.lila_asi_model_info(model, ctypes.byref(cfg)) == 0
    V = int(cfg.vocab_size)
    sess = lib.lila_asi_session_create(model, 512, 2, err, len(err))
    assert sess, err.value.decode()
    logits = (ctypes.c_float * V)()

    P = len(PROMPT_TOKENS)
    arr = (ctypes.c_int32 * P)(*PROMPT_TOKENS)
    assert lib.lila_asi_eval_batch(sess, arr, P, 0, logits) == 0

    rng = ctypes.c_uint64(INITIAL_SEED)
    tokens: List[int] = []
    pos = P
    for _ in range(N_GEN):
        tok = int(lib.lila_asi_sample(logits, V, ctypes.c_float(TEMP), TOP_K, ctypes.c_float(TOP_P), ctypes.byref(rng)))
        tokens.append(tok)
        assert lib.lila_asi_eval_token(sess, tok, pos, logits) == 0
        pos += 1

    out_path.write_text(json.dumps({
        "pid": os.getpid(),
        "tokens": tokens,
        "final_rng_state": f"0x{rng.value:016x}",
    }, indent=2) + "\n", encoding="utf-8")

    lib.lila_asi_session_free(sess)
    lib.lila_asi_close(model)
    return 0


def worker_crash(wal_dir: Path, pre_crash_log: Path) -> int:
    _setup_env()
    lib = load_lib()
    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(ASI_PATH.encode(), err, len(err))
    assert model, err.value.decode()
    cfg = AsiV2ModelConfig()
    assert lib.lila_asi_model_info(model, ctypes.byref(cfg)) == 0
    V = int(cfg.vocab_size)
    sess = lib.lila_asi_session_create(model, 512, 2, err, len(err))
    assert sess, err.value.decode()
    logits = (ctypes.c_float * V)()

    wal = lib.lila_asi_wal_open(str(wal_dir).encode(), b"sigkill_sess", KEY_HASH)
    assert wal, "lila_asi_wal_open failed"

    P = len(PROMPT_TOKENS)
    arr = (ctypes.c_int32 * P)(*PROMPT_TOKENS)
    assert lib.lila_asi_eval_batch(sess, arr, P, 0, logits) == 0

    rng = ctypes.c_uint64(INITIAL_SEED)
    cp_id = ctypes.c_uint32(0)
    assert lib.lila_asi_wal_checkpoint(wal, sess, P, rng.value, b"prompt_root", ctypes.byref(cp_id)) == 0

    pos = P
    emitted: List[int] = []
    for step in range(N_GEN):
        tok = int(lib.lila_asi_sample(logits, V, ctypes.c_float(TEMP), TOP_K, ctypes.c_float(TOP_P), ctypes.byref(rng)))
        assert lib.lila_asi_eval_token(sess, tok, pos, logits) == 0
        pos += 1
        t_arr = (ctypes.c_int32 * 1)(tok)
        assert lib.lila_asi_wal_append_tokens(wal, cp_id.value, t_arr, 1, rng.value) == 0
        emitted.append(tok)
        # Write durable log of emitted tokens so parent can reconstruct full 32-token stream
        with pre_crash_log.open("a", encoding="utf-8") as lf:
            lf.write(f"{step}:{tok}:0x{rng.value:016x}\n")
            lf.flush()
            os.fsync(lf.fileno())

        # Take a mid-generation ASITREE1 checkpoint after token 12 (step == 11)
        if step == 11:
            assert lib.lila_asi_wal_checkpoint(wal, sess, pos, rng.value, b"mid_tok12", ctypes.byref(cp_id)) == 0
            print(f"CHECKPOINT_WRITTEN step=12 cp_id={cp_id.value} pos={pos}", flush=True)

        # Signal parent after 18 tokens (12 checkpointed + 6 WAL tail tokens) are durably on disk!
        if step == 17:
            print(f"READY_FOR_SIGKILL pid={os.getpid()} emitted=18 pos={pos}", flush=True)
            # Keep running (slowly) so parent's SIGKILL hits us mid-generation!
            time.sleep(10.0)

    lib.lila_asi_wal_close(wal)
    lib.lila_asi_session_free(sess)
    lib.lila_asi_close(model)
    return 0


def worker_recover(wal_dir: Path, out_path: Path) -> int:
    _setup_env()
    lib = load_lib()
    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(ASI_PATH.encode(), err, len(err))
    assert model, err.value.decode()
    cfg = AsiV2ModelConfig()
    assert lib.lila_asi_model_info(model, ctypes.byref(cfg)) == 0
    V = int(cfg.vocab_size)
    sess = lib.lila_asi_session_create(model, 512, 2, err, len(err))
    assert sess, err.value.decode()
    logits = (ctypes.c_float * V)()

    wal = lib.lila_asi_wal_open(str(wal_dir).encode(), b"sigkill_sess", KEY_HASH)
    assert wal, "lila_asi_wal_open (recover) failed"

    t0 = time.perf_counter()
    info = AsiWalResumeInfo()
    rc = lib.lila_asi_wal_resume(wal, sess, logits, ctypes.byref(info))
    resume_ms = (time.perf_counter() - t0) * 1000.0
    assert rc == 0, f"lila_asi_wal_resume failed: rc={rc}"

    P = len(PROMPT_TOKENS)
    already_gen = int(info.total_n_tokens) - P
    rng = ctypes.c_uint64(info.rng_state)
    pos = int(info.total_n_tokens)

    recovered_tail: List[int] = []
    for _ in range(already_gen, N_GEN):
        tok = int(lib.lila_asi_sample(logits, V, ctypes.c_float(TEMP), TOP_K, ctypes.c_float(TOP_P), ctypes.byref(rng)))
        recovered_tail.append(tok)
        assert lib.lila_asi_eval_token(sess, tok, pos, logits) == 0
        pos += 1

    out_path.write_text(json.dumps({
        "pid": os.getpid(),
        "resume_ms": round(resume_ms, 2),
        "restored_cp_id": int(info.restored_cp_id),
        "checkpoint_n_tokens": int(info.checkpoint_n_tokens),
        "replayed_tail_tokens": int(info.replayed_tail_tokens),
        "total_n_tokens_at_resume": int(info.total_n_tokens),
        "resumed_rng_state": f"0x{info.rng_state:016x}",
        "corrupt_tail_records_ignored": int(info.corrupt_tail_records_ignored),
        "recovered_tokens": recovered_tail,
        "final_rng_state": f"0x{rng.value:016x}",
    }, indent=2) + "\n", encoding="utf-8")

    lib.lila_asi_wal_close(wal)
    lib.lila_asi_session_free(sess)
    lib.lila_asi_close(model)
    return 0


def run_parent() -> int:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="lila_e06_sigkill_") as tmpdir:
        tmp = Path(tmpdir)
        ref_json = tmp / "ref.json"
        rec_json = tmp / "rec.json"
        wal_dir = tmp / "wal"
        wal_dir.mkdir()
        pre_crash_log = tmp / "pre_crash_tokens.log"

        print("=== [1/3] Running uninterrupted reference child process (32 tokens, temp=0.7) ===", flush=True)
        r1 = subprocess.run([sys.executable, __file__, "--worker", "reference", "--out", str(ref_json)], check=True)
        ref = json.loads(ref_json.read_text(encoding="utf-8"))
        print(f"  Reference PID={ref['pid']}: {len(ref['tokens'])} tokens, final_rng={ref['final_rng_state']}", flush=True)

        print("\n=== [2/3] Spawning WAL child process and sending REAL OS SIGKILL (-9) mid-generation ===", flush=True)
        proc = subprocess.Popen(
            [sys.executable, __file__, "--worker", "crash", "--wal-dir", str(wal_dir), "--log", str(pre_crash_log)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        crash_lines: List[str] = []
        killed = False
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            crash_lines.append(line)
            print(f"  [crash child] {line}", flush=True)
            if line.startswith("READY_FOR_SIGKILL"):
                os.kill(proc.pid, signal.SIGKILL)
                killed = True
                break
        rc_crash = proc.wait()
        print(f"  Crash child PID={proc.pid} exited with returncode={rc_crash} (expected -9)", flush=True)
        assert killed, "Did not reach READY_FOR_SIGKILL"
        assert rc_crash == -9, f"Expected exit code -9 (SIGKILL), got {rc_crash}"

        # Parse pre-crash emitted tokens
        pre_tokens: List[int] = []
        for ln in pre_crash_log.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split(":")
            if len(parts) == 3:
                pre_tokens.append(int(parts[1]))

        wal_files = sorted(p.name for p in wal_dir.iterdir())
        print(f"  On-disk WAL artifacts after SIGKILL: {wal_files}", flush=True)

        print("\n=== [3/3] Spawning brand-new recovery child process from WAL + checkpoint on disk ===", flush=True)
        subprocess.run([sys.executable, __file__, "--worker", "recover", "--wal-dir", str(wal_dir), "--out", str(rec_json)], check=True)
        rec = json.loads(rec_json.read_text(encoding="utf-8"))
        print(
            f"  Recovery PID={rec['pid']}: restored cp_id={rec['restored_cp_id']} "
            f"(cp_ntok={rec['checkpoint_n_tokens']}, replayed_tail={rec['replayed_tail_tokens']}, "
            f"resume_ms={rec['resume_ms']}ms), generated {len(rec['recovered_tokens'])} remaining tokens, "
            f"final_rng={rec['final_rng_state']}",
            flush=True,
        )

        # Stitch pre-crash tokens (up to resume point) + recovered tail tokens
        already_gen = rec["total_n_tokens_at_resume"] - len(PROMPT_TOKENS)
        full_recovered_tokens = pre_tokens[:already_gen] + rec["recovered_tokens"]

        tokens_exact_match = (full_recovered_tokens == ref["tokens"])
        rng_exact_match = (rec["final_rng_state"] == ref["final_rng_state"])
        distinct_pids = len({ref["pid"], proc.pid, rec["pid"]}) == 3

        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "asi_path": ASI_PATH,
            "lib_path": str(LIB_PATH),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "config": {
                "n_gen": N_GEN,
                "temperature": TEMP,
                "top_k": TOP_K,
                "top_p": TOP_P,
                "initial_seed": f"0x{INITIAL_SEED:016x}",
                "lmhead_mode": "1bit1024",
                "lmhead_k": 2048,
                "n_threads": 2,
            },
            "reference_process": ref,
            "crash_process": {
                "pid": proc.pid,
                "signal_sent": "SIGKILL (9)",
                "exit_code": rc_crash,
                "pre_crash_tokens_emitted": len(pre_tokens),
                "wal_files_on_disk": wal_files,
                "stdout_lines": crash_lines,
            },
            "recovery_process": rec,
            "verification": {
                "distinct_os_pids": distinct_pids,
                "sigkill_exit_code_minus_9": (rc_crash == -9),
                "tokens_bit_for_bit_identical": tokens_exact_match,
                "final_rng_state_bit_for_bit_identical": rng_exact_match,
                "all_pass": bool(distinct_pids and rc_crash == -9 and tokens_exact_match and rng_exact_match),
            },
        }
        out_json = Path(os.environ.get("LILA_SIGKILL_OUT_JSON") or (AUDIT_DIR / "06_e06_sigkill_recovery.json"))
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\n[E06-SIGKILL] Verification: {json.dumps(report['verification'], indent=2)}", flush=True)
        print(f"[E06-SIGKILL] Wrote {out_json}", flush=True)
        assert report["verification"]["all_pass"], "SIGKILL recovery verification FAILED!"
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["reference", "crash", "recover"], default=None)
    parser.add_argument("--wal-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()

    if args.worker == "reference":
        return worker_reference(args.out)
    if args.worker == "crash":
        return worker_crash(args.wal_dir, args.log)
    if args.worker == "recover":
        return worker_recover(args.wal_dir, args.out)
    return run_parent()


if __name__ == "__main__":
    raise SystemExit(main())
