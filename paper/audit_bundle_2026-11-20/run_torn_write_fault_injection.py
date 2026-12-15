#!/usr/bin/env python3
"""
Partial-Write / Torn-WAL Fault-Injection Recovery Test
on Unpromoted Integrated Candidate (`engine/asi/liblila_asi_candidate.so`).

Tests 4 injected on-disk corruption/partial-write scenarios against a real
WAL + ASITREE1 checkpoint written by liblila_asi_candidate.so:
  1. truncated_last_record             : chop the final WAL record in half (no newline)
  2. corrupted_tail_crc                : mutate hex chars in CRC field of final WAL record
  3. partial_garbage_tail              : append "deadbeef|T|999|1|partial_torn" (no newline)
  4. truncated_record_plus_orphan_ckpt_tmp : truncate final WAL record + leave partial ckpt_orphan.tmp

Verifies for EVERY scenario (4/4):
  - corrupt_tail_records_ignored >= 1
  - Full recovered 32-token trajectory == uninterrupted reference (32/32)
  - Final uint64_t rng_state == uninterrupted reference
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parents[1]
LIB_PATH = Path(os.environ.get("LILA_ASI_LIB") or (ROOT_DIR / "engine/asi/liblila_asi_candidate.so"))
ASI_PATH = "/tmp/qwen35_0.8b.asi"

OUT_JSON = HERE / "07_integrated_torn_write_fault_injection.json"
OUT_LOG = HERE / "07_integrated_torn_write_fault_injection.log"

sys.path.insert(0, str(ROOT_DIR / "engine/experiments/state_centric_c/tests"))
import test_real_sigkill_recovery as base  # noqa: E402

base.LIB_PATH = LIB_PATH


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _worker_create_wal(wal_dir: Path, log_path: Path, n_append: int = 12) -> int:
    """Create a real ASITREE1 checkpoint + n_append durable WAL token records via candidate .so."""
    base._setup_env()
    lib = base.load_lib()
    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(ASI_PATH.encode("utf-8"), err, 256)
    assert model, err.value.decode("utf-8", "replace")
    cfg = base.AsiV2ModelConfig()
    assert lib.lila_asi_model_info(model, ctypes.byref(cfg)) == 0
    vocab_size = int(cfg.vocab_size)
    sess = lib.lila_asi_session_create(model, 512, 2, err, 256)
    assert sess, err.value.decode("utf-8", "replace")

    try:
        wal = lib.lila_asi_wal_open(str(wal_dir).encode("utf-8"), b"sigkill_sess", base.KEY_HASH)
        assert wal, "lila_asi_wal_open failed"

        logits = (ctypes.c_float * vocab_size)()
        prompt_len = len(base.PROMPT_TOKENS)
        p_arr = (ctypes.c_int32 * prompt_len)(*base.PROMPT_TOKENS)
        assert lib.lila_asi_eval_batch(sess, p_arr, prompt_len, 0, logits) == 0

        rng = ctypes.c_uint64(base.INITIAL_SEED)
        cp_id = ctypes.c_uint32(0)
        assert lib.lila_asi_wal_checkpoint(wal, sess, prompt_len, rng.value, b"prompt", ctypes.byref(cp_id)) == 0
        pos = prompt_len

        with log_path.open("w", encoding="utf-8") as lf:
            for step in range(n_append):
                tok = int(
                    lib.lila_asi_sample(
                        logits,
                        vocab_size,
                        ctypes.c_float(base.TEMP),
                        base.TOP_K,
                        ctypes.c_float(base.TOP_P),
                        ctypes.byref(rng),
                    )
                )
                assert lib.lila_asi_eval_token(sess, tok, pos, logits) == 0
                pos += 1
                t_arr = (ctypes.c_int32 * 1)(tok)
                assert lib.lila_asi_wal_append_tokens(wal, cp_id.value, t_arr, 1, rng.value) == 0
                lf.write(f"{step}:{tok}:0x{rng.value:016x}\n")

        lib.lila_asi_wal_close(wal)
        return 0
    finally:
        lib.lila_asi_session_free(sess)
        lib.lila_asi_close(model)


def _inject_fault(scenario: str, wal_dir: Path) -> Dict[str, Any]:
    wal_file = wal_dir / "sigkill_sess.wal"
    raw = wal_file.read_text(encoding="utf-8")
    lines = raw.splitlines(keepends=True)
    assert len(lines) >= 2, f"Expected >=2 WAL lines, got {len(lines)}"
    last_line = lines[-1]

    if scenario == "truncated_last_record":
        stripped = last_line.rstrip("\r\n")
        half = max(4, len(stripped) // 2)
        lines[-1] = stripped[:half]  # Chop in half, no trailing newline
        wal_file.write_text("".join(lines), encoding="utf-8")
        return {"original_tail_line": stripped, "injected_tail_line": lines[-1]}

    if scenario == "corrupted_tail_crc":
        # Flip the first two hex digits of the 8-hex-digit CRC prefix
        assert len(last_line) > 10 and last_line[8] == "|"
        flipped_0 = "f" if last_line[0].lower() != "f" else "0"
        flipped_1 = "e" if last_line[1].lower() != "e" else "1"
        corrupted = flipped_0 + flipped_1 + last_line[2:]
        lines[-1] = corrupted
        wal_file.write_text("".join(lines), encoding="utf-8")
        return {"original_tail_line": last_line.rstrip("\r\n"), "injected_tail_line": corrupted.rstrip("\r\n")}

    if scenario == "partial_garbage_tail":
        garbage = "deadbeef|T|999|1|partial_torn"
        wal_file.write_text(raw + garbage, encoding="utf-8")
        return {"appended_tail": garbage}

    if scenario == "truncated_record_plus_orphan_ckpt_tmp":
        stripped = last_line.rstrip("\r\n")
        half = max(4, len(stripped) // 2)
        lines[-1] = stripped[:half]
        wal_file.write_text("".join(lines), encoding="utf-8")
        orphan = wal_dir / "ckpt_orphan.tmp"
        orphan.write_bytes(b"ASITREE1\x00\x00\x00\x00partial_unflushed_checkpoint")
        return {
            "original_tail_line": stripped,
            "injected_tail_line": lines[-1],
            "orphan_tmp_file": orphan.name,
            "orphan_tmp_bytes": orphan.stat().st_size,
        }

    raise ValueError(f"Unknown fault scenario: {scenario}")


def run_all() -> int:
    os.environ["LILA_ASI_LIB"] = str(LIB_PATH)
    t0 = time.perf_counter()
    log_lines: List[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    lib_sha = _sha256_file(LIB_PATH)
    asi_sha = _sha256_file(Path(ASI_PATH))
    log("=== Partial-Write / Torn-WAL Fault-Injection Recovery Test ===")
    log(f"lib : {LIB_PATH} (sha256={lib_sha})")
    log(f"asi : {ASI_PATH} (sha256={asi_sha})")

    scenarios = [
        "truncated_last_record",
        "corrupted_tail_crc",
        "partial_garbage_tail",
        "truncated_record_plus_orphan_ckpt_tmp",
    ]
    results: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="asi_torn_wal_") as td:
        td_path = Path(td)
        ref_json = td_path / "ref.json"
        subprocess.run(
            [
                sys.executable,
                str(ROOT_DIR / "engine/experiments/state_centric_c/tests/test_real_sigkill_recovery.py"),
                "--worker",
                "reference",
                "--out",
                str(ref_json),
            ],
            check=True,
        )
        ref = json.loads(ref_json.read_text(encoding="utf-8"))
        log(f"[Ref PID={ref['pid']}] {len(ref['tokens'])} tokens, final_rng={ref['final_rng_state']}")

        base_wal = td_path / "base_wal"
        base_wal.mkdir()
        pre_log = td_path / "pre_tokens.log"
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--worker-create",
                "--wal-dir",
                str(base_wal),
                "--log",
                str(pre_log),
                "--n-append",
                "12",
            ],
            check=True,
        )
        pre_tokens = [int(ln.split(":")[1]) for ln in pre_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        log(f"[Base WAL] created 1 checkpoint + {len(pre_tokens)} appended token records")

        for sc_name in scenarios:
            sc_wal = td_path / f"wal_{sc_name}"
            shutil.copytree(base_wal, sc_wal)
            fault_detail = _inject_fault(sc_name, sc_wal)
            rec_json = td_path / f"rec_{sc_name}.json"

            subprocess.run(
                [
                    sys.executable,
                    str(ROOT_DIR / "engine/experiments/state_centric_c/tests/test_real_sigkill_recovery.py"),
                    "--worker",
                    "recover",
                    "--wal-dir",
                    str(sc_wal),
                    "--out",
                    str(rec_json),
                ],
                check=True,
            )
            rec = json.loads(rec_json.read_text(encoding="utf-8"))
            already_gen = int(rec["total_n_tokens_at_resume"]) - len(base.PROMPT_TOKENS)
            full_rec_tokens = pre_tokens[:already_gen] + rec["recovered_tokens"]

            torn_ok = int(rec["corrupt_tail_records_ignored"]) >= 1
            tok_ok = full_rec_tokens == ref["tokens"]
            rng_ok = rec["final_rng_state"] == ref["final_rng_state"]
            passed = bool(torn_ok and tok_ok and rng_ok)

            rec_entry = {
                "scenario": sc_name,
                "fault_detail": fault_detail,
                "recovery_pid": rec["pid"],
                "checkpoint_n_tokens": rec["checkpoint_n_tokens"],
                "replayed_tail_tokens": rec["replayed_tail_tokens"],
                "corrupt_tail_records_ignored": rec["corrupt_tail_records_ignored"],
                "resume_ms": rec["resume_ms"],
                "recovered_tokens_count": len(rec["recovered_tokens"]),
                "tokens_exact_32_of_32": tok_ok,
                "rng_exact": rng_ok,
                "torn_ignored_ge_1": torn_ok,
                "passed": passed,
            }
            results.append(rec_entry)
            log(
                f"[{sc_name}] torn_ignored={rec['corrupt_tail_records_ignored']} "
                f"replayed={rec['replayed_tail_tokens']} rec_gen={len(rec['recovered_tokens'])} "
                f"tokens_exact={tok_ok} rng_exact={rng_ok} pass={passed}"
            )

    n_pass = sum(1 for r in results if r["passed"])
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "lib_path": str(LIB_PATH),
        "lib_sha256": lib_sha,
        "asi_path": ASI_PATH,
        "asi_sha256": asi_sha,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_scenarios": len(results),
        "passed_scenarios": n_pass,
        "all_pass": n_pass == len(results),
        "reference_pid": ref["pid"],
        "reference_final_rng_state": ref["final_rng_state"],
        "scenarios": results,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"\n[TORN-WAL] Passed {n_pass}/{len(results)} -> {OUT_JSON}")
    OUT_LOG.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    assert report["all_pass"], f"Only {n_pass}/{len(results)} torn-WAL fault-injection scenarios passed!"
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--worker-create", action="store_true")
    p.add_argument("--wal-dir", type=Path, default=None)
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--n-append", type=int, default=12)
    args = p.parse_args()
    if args.worker_create:
        return _worker_create_wal(args.wal_dir, args.log, args.n_append)
    return run_all()


if __name__ == "__main__":
    raise SystemExit(main())
