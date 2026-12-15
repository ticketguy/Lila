#!/usr/bin/env python3
"""
Phase 6 Verification Suite:
  - RFC 8032 Ed25519 + SHA-256 C verification
  - Cartridge signing & bit-tamper rejection (Python + C + CLI + env enforcement)
  - Portable x86-64 scalar (0 AVX2 %ymm instructions) vs AVX2 token parity on real .asi
  - Real Qwen3.5-0.8B .asi temporary copy sign + verify
  - Portable bundle MANIFEST.sha256 + self_test verification
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parents[1]
ASI_DIR = ENGINE_DIR / "asi"
REAL_MODEL = Path("/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi")

if str(ASI_DIR) not in sys.path:
    sys.path.insert(0, str(ASI_DIR))

import asi_v2  # noqa: E402
import toolchain  # noqa: E402


def _make_synth_asi(path: Path) -> Path:
    cfg = asi_v2.pack_model_config(
        arch_id=asi_v2.ARCH_IDS["hybrid_qwen35"],
        n_layers=2,
        hidden_size=256,
        intermediate_size=256,
        n_heads=8,
        n_kv_heads=2,
        head_dim=32,
        vocab_size=64,
        max_seq_len=256,
        rope_dim=32,
        full_attention_interval=4,
        ssm_conv_kernel=4,
        ssm_state_size=128,
        ssm_group_count=2,
        ssm_inner_size=256,
        ssm_time_step_rank=2,
    )
    weights = asi_v2.pack_weights_section(
        [
            ("token_embd.weight", 0, asi_v2.TENSOR_LAYOUT_ROW_MAJOR, (256, 64), b"\x11" * (256 * 64 * 4)),
            ("blk.0.attn_norm.weight", 0, asi_v2.TENSOR_LAYOUT_ROW_MAJOR, (256, 1), b"\x22" * (256 * 4)),
        ]
    )
    tok = json.dumps({"tokens": [f"tok{i}" for i in range(64)]}).encode("utf-8")
    meta = json.dumps({"name": "synth-phase6"}).encode("utf-8")
    return asi_v2.write_asi_v2(
        path,
        arch_id=asi_v2.ARCH_IDS["hybrid_qwen35"],
        flags=0,
        sections=[
            (asi_v2.SEC_MODEL_CONFIG, 0, cfg),
            (asi_v2.SEC_WEIGHTS, 0, weights),
            (asi_v2.SEC_TOKENIZER, 0, tok),
            (asi_v2.SEC_METADATA, 0, meta),
        ],
    )


def _greedy_tokens_for_lib(lib_path: Path, asi_path: Path, prompt_ids=(1, 2, 3), steps=4) -> list[int]:
    lib = ctypes.CDLL(str(lib_path))
    lib.lila_asi_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.lila_asi_open.restype = ctypes.c_void_p
    lib.lila_asi_close.argtypes = [ctypes.c_void_p]
    lib.lila_asi_model_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.lila_asi_model_info.restype = ctypes.c_int
    lib.lila_asi_session_create.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.lila_asi_session_create.restype = ctypes.c_void_p
    lib.lila_asi_session_free.argtypes = [ctypes.c_void_p]
    lib.lila_asi_eval_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_asi_eval_batch.restype = ctypes.c_int
    lib.lila_asi_eval_token.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_asi_eval_token.restype = ctypes.c_int
    lib.lila_asi_sample.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32, ctypes.c_float, ctypes.POINTER(ctypes.c_uint64)
    ]
    lib.lila_asi_sample.restype = ctypes.c_int32

    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(str(asi_path).encode("utf-8"), err, 256)
    if not model:
        raise RuntimeError(f"open failed ({lib_path.name}): {err.value.decode()}")
    try:
        cfg_buf = (ctypes.c_uint32 * 24)()
        if lib.lila_asi_model_info(model, cfg_buf) != 0:
            raise RuntimeError("model_info failed")
        vocab_size = cfg_buf[7]
        sess = lib.lila_asi_session_create(model, 128, 2, err, 256)
        if not sess:
            raise RuntimeError(f"session_create failed: {err.value.decode()}")
        try:
            logits = (ctypes.c_float * vocab_size)()
            ids_arr = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
            if lib.lila_asi_eval_batch(sess, ids_arr, len(prompt_ids), 0, logits) != 0:
                raise RuntimeError("eval_batch failed")
            rng = ctypes.c_uint64(12345)
            out = []
            pos = len(prompt_ids)
            for s in range(steps):
                nxt = int(lib.lila_asi_sample(logits, vocab_size, 0.0, 40, 0.95, ctypes.byref(rng)))
                out.append(nxt)
                if s + 1 < steps:
                    if lib.lila_asi_eval_token(sess, nxt, pos, logits) != 0:
                        raise RuntimeError("eval_token failed")
                    pos += 1
            return out
        finally:
            lib.lila_asi_session_free(sess)
    finally:
        lib.lila_asi_close(model)


class Phase6PortableAndSigningTests(unittest.TestCase):
    def test_01_signing_tamper_matrix_python_c_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            priv_path, pub_hex_path, pub_hex = asi_v2.save_ed25519_keypair(tmp, name="owner")
            priv_raw, pub_raw = asi_v2.load_ed25519_private_key(priv_path)
            other_priv, other_pub = asi_v2.generate_ed25519_keypair()

            unsigned_asi = _make_synth_asi(tmp / "unsigned.asi")
            with self.assertRaises(ValueError):
                asi_v2.verify_asi_v2(unsigned_asi)

            # Enforce LILA_ASI_REQUIRE_SIGNATURE=1 rejects unsigned via CLI
            cli = ENGINE_DIR / "lila-asi-cli-portable"
            env_req = os.environ.copy()
            env_req["LILA_ASI_REQUIRE_SIGNATURE"] = "1"
            env_req["LILA_ASI_TRUSTED_PUBKEY"] = pub_hex
            r_un = subprocess.run([str(cli), str(unsigned_asi), "--info"], env=env_req, capture_output=True, text=True)
            self.assertNotEqual(r_un.returncode, 0, "Unsigned .asi should fail when LILA_ASI_REQUIRE_SIGNATURE=1")

            signed_asi = tmp / "signed.asi"
            asi_v2.sign_asi_v2(unsigned_asi, signed_asi, private_key_bytes=priv_raw, publisher="sammie")
            rep = asi_v2.verify_asi_v2(signed_asi, trusted_pubkey=pub_raw, use_c=True)
            self.assertTrue(rep["valid"])
            self.assertTrue(rep["c_verified"])
            self.assertEqual(rep["publisher"], "sammie")

            # CLI --verify succeeds with matching key and fails with wrong key
            r_ok = subprocess.run([str(cli), str(signed_asi), "--verify", "--pubkey", pub_hex], env=env_req, capture_output=True, text=True)
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
            self.assertIn("SIGNATURE VERIFIED", r_ok.stdout)

            r_wrong_pk = subprocess.run([str(cli), str(signed_asi), "--verify", "--pubkey", other_pub.hex()], capture_output=True, text=True)
            self.assertNotEqual(r_wrong_pk.returncode, 0)

            # Verify through both portable scalar & AVX2 shared libraries via ctypes
            for lib_name in ("libasi_v2.so", "liblila_asi_portable_scalar.so", "liblila_asi_portable_avx2.so"):
                lib = ctypes.CDLL(str(ASI_DIR / lib_name))
                lib.asi_v2_open.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
                lib.asi_v2_open.restype = ctypes.c_int
                lib.asi_v2_close.argtypes = [ctypes.c_void_p]
                lib.asi_v2_verify_signature.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
                lib.asi_v2_verify_signature.restype = ctypes.c_int
                cart = (ctypes.c_uint8 * 512)()
                err = ctypes.create_string_buffer(256)
                self.assertEqual(lib.asi_v2_open(str(signed_asi).encode(), cart, err, 256), 0, lib_name)
                try:
                    self.assertEqual(lib.asi_v2_verify_signature(cart, pub_raw, None, err, 256), 0, lib_name)
                finally:
                    lib.asi_v2_close(cart)

            # Tamper matrix: flip 1 bit in header, metadata, weights, and signature
            raw = bytearray(signed_asi.read_bytes())
            _, secs = asi_v2.read_asi_v2_sections(signed_asi)
            # Find section offsets from section table
            hdr_off = 12  # flags byte
            weight_off = None
            meta_off = None
            sig_off = None
            for i in range(len(secs)):
                off = 64 + i * 32
                stype = int.from_bytes(raw[off : off + 4], "little")
                soff = int.from_bytes(raw[off + 8 : off + 16], "little")
                if stype == asi_v2.SEC_WEIGHTS:
                    weight_off = soff + 160
                elif stype == asi_v2.SEC_METADATA:
                    meta_off = soff + 4
                elif stype == asi_v2.SEC_SIGNATURE:
                    sig_off = soff + 90  # inside 64-byte signature

            for label, byte_pos in (
                ("header_arch", 8),
                ("weights_blob", weight_off),
                ("metadata_blob", meta_off),
                ("signature_bytes", sig_off),
            ):
                tampered = tmp / f"tampered_{label}.asi"
                mod = bytearray(raw)
                mod[byte_pos] ^= 0x01
                tampered.write_bytes(mod)
                with self.assertRaises(ValueError, msg=f"Python verify passed for {label}"):
                    asi_v2.verify_asi_v2(tampered, trusted_pubkey=pub_raw, use_c=True)
                rc = subprocess.run([str(cli), str(tampered), "--verify", "--pubkey", pub_hex], capture_output=True).returncode
                self.assertNotEqual(rc, 0, f"CLI verify passed for {label}")

    def test_02_portable_scalar_has_zero_ymm_and_matches_avx2_parity(self) -> None:
        scalar_so = ASI_DIR / "liblila_asi_portable_scalar.so"
        avx2_so = ASI_DIR / "liblila_asi_portable_avx2.so"
        self.assertTrue(scalar_so.exists(), f"Missing {scalar_so}")
        self.assertTrue(avx2_so.exists(), f"Missing {avx2_so}")

        od = subprocess.run(["objdump", "-d", str(scalar_so)], capture_output=True, text=True, check=True)
        ymm_count = sum(1 for ln in od.stdout.splitlines() if "%ymm" in ln)
        self.assertEqual(ymm_count, 0, f"Portable scalar binary leaked {ymm_count} AVX2 %ymm instructions!")

        if REAL_MODEL.exists():
            toks_scalar = _greedy_tokens_for_lib(scalar_so, REAL_MODEL, prompt_ids=(151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198), steps=5)
            toks_avx2 = _greedy_tokens_for_lib(avx2_so, REAL_MODEL, prompt_ids=(151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198), steps=5)
            self.assertEqual(toks_scalar, toks_avx2, f"Scalar {toks_scalar} != AVX2 {toks_avx2}")

    def test_03_real_model_temp_sign_preserves_weights_and_verifies(self) -> None:
        if not REAL_MODEL.exists():
            self.skipTest(f"Real model not found: {REAL_MODEL}")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            priv_raw, pub_raw = asi_v2.generate_ed25519_keypair()
            copy_signed = tmp / "real_signed.asi"
            asi_v2.sign_asi_v2(REAL_MODEL, copy_signed, private_key_bytes=priv_raw, publisher="sammie-local")

            _, orig_secs = asi_v2.read_asi_v2_sections(REAL_MODEL)
            _, signed_secs = asi_v2.read_asi_v2_sections(copy_signed)
            orig_w = next(b for t, _, _, b in orig_secs if t == asi_v2.SEC_WEIGHTS)
            signed_w = next(b for t, _, _, b in signed_secs if t == asi_v2.SEC_WEIGHTS)
            self.assertEqual(hashlib.sha256(orig_w).digest(), hashlib.sha256(signed_w).digest())

            rep = asi_v2.verify_asi_v2(copy_signed, trusted_pubkey=pub_raw, use_c=True)
            self.assertTrue(rep["c_verified"])
            cli = ENGINE_DIR / "lila-asi-cli-portable"
            r = subprocess.run([str(cli), str(copy_signed), "--verify", "--pubkey", pub_raw.hex()], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_04_portable_bundle_and_self_test_pass(self) -> None:
        bundle_dir = ENGINE_DIR / "dist" / "lila-asi-v2.6-portable"
        rc = toolchain.main(["bundle", "--out-dir", str(bundle_dir)])
        self.assertEqual(rc, 0)
        self.assertTrue((bundle_dir / "MANIFEST.sha256").is_file())
        self.assertTrue(Path(str(bundle_dir) + ".tar.gz").is_file())
        self.assertTrue(Path(str(bundle_dir) + ".zip").is_file())
        proc = subprocess.run([sys.executable, str(bundle_dir / "self_test.py")], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("ALL CHECKS PASSED", proc.stdout)


if __name__ == "__main__":
    unittest.main()
