#!/usr/bin/env python3
"""
Portable Lila ASI v2.6 Toolchain CLI.

Subcommands:
  keygen   --out-dir <dir> [--name lila]
  pack     --gguf <model.gguf> --out <model.asi> [--sign-key <key.pem>] [--publisher lila]
  sign     --in <model.asi> [--out <signed.asi>] --key <key.pem> [--publisher lila]
  verify   <model.asi> [--pubkey <hex_or_file>] [--no-c]
  info     <model.asi>
  bench    <model.asi> [-t threads] [-n tokens] [--mode fast|balanced|exact]
  bundle   [--out-dir <dist/lila-asi-v2.6-portable>]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, List

ASI_DIR = Path(__file__).resolve().parent
ENGINE_DIR = ASI_DIR.parent
if str(ASI_DIR) not in sys.path:
    sys.path.insert(0, str(ASI_DIR))

import asi_v2  # noqa: E402


def _cmd_keygen(args: argparse.Namespace) -> int:
    priv_path, pub_hex_path, pub_hex = asi_v2.save_ed25519_keypair(Path(args.out_dir), name=args.name)
    print(f"Generated Ed25519 keypair:")
    print(f"  Private key : {priv_path}")
    print(f"  Public PEM  : {priv_path.with_name(args.name + '.pub.pem')}")
    print(f"  Public hex  : {pub_hex_path}")
    print(f"  Pubkey hex  : {pub_hex}")
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    converter = ASI_DIR / "gguf_to_asi_v2.py"
    if not converter.exists():
        raise FileNotFoundError(f"Converter not found at {converter}")
    cmd = [sys.executable, str(converter), args.gguf, args.out]
    if args.max_ctx is not None:
        cmd.extend(["--max-ctx", str(args.max_ctx)])
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        return proc.returncode
    if args.sign_key:
        priv_raw, pub_raw = asi_v2.load_ed25519_private_key(args.sign_key)
        asi_v2.sign_asi_v2(Path(args.out), private_key_bytes=priv_raw, publisher=args.publisher)
        print(f"Signed {args.out} (publisher={args.publisher}, pubkey={pub_raw.hex()})")
    return 0


def _cmd_sign(args: argparse.Namespace) -> int:
    priv_raw, pub_raw = asi_v2.load_ed25519_private_key(args.key)
    out_path = Path(args.out) if args.out else Path(args.input)
    written, _ = asi_v2.sign_asi_v2(
        Path(args.input),
        out_path,
        private_key_bytes=priv_raw,
        publisher=args.publisher,
    )
    print(f"Signed {written} (publisher={args.publisher}, pubkey={pub_raw.hex()})")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    pk = asi_v2.load_ed25519_public_key(args.pubkey) if args.pubkey else None
    report = asi_v2.verify_asi_v2(Path(args.asi_path), trusted_pubkey=pk, use_c=not args.no_c)
    print(
        f"VERIFIED: {args.asi_path} | publisher={report['publisher']} "
        f"| c_verified={report['c_verified']} | sections={report['sections']} "
        f"| pubkey={report['public_key_hex']}"
    )
    return 0


def _cli_binary() -> Path:
    if sys.platform.startswith("win"):
        for name in ("lila-asi-cli.exe", "lila-asi-cli-portable.exe"):
            p = ENGINE_DIR / name
            if p.exists():
                return p
    else:
        for name in ("lila-asi-cli", "lila-asi-cli-portable"):
            p = ENGINE_DIR / name
            if p.exists():
                return p
    raise FileNotFoundError(f"CLI binary not found in {ENGINE_DIR}")


def _cmd_info(args: argparse.Namespace) -> int:
    cli = _cli_binary()
    return subprocess.run([str(cli), args.asi_path, "--info"], check=False).returncode


def _cmd_bench(args: argparse.Namespace) -> int:
    cli = _cli_binary()
    cmd = [
        str(cli),
        args.asi_path,
        "--bench",
        "-t",
        str(args.threads),
        "-n",
        str(args.tokens),
        "--mode",
        args.mode,
    ]
    return subprocess.run(cmd, check=False).returncode


_BUNDLE_SELF_TEST = '''#!/usr/bin/env python3
"""Self-contained verification script shipped inside the portable ASI v2.6 bundle."""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))
import asi_v2  # noqa: E402


def verify_manifest() -> int:
    manifest = ROOT / "MANIFEST.sha256"
    lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        expected_hex, rel = ln.split("  ", 1)
        target = ROOT / rel
        if not target.is_file():
            raise RuntimeError(f"Missing bundle file: {rel}")
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_hex != expected_hex:
            raise RuntimeError(f"SHA-256 mismatch for {rel}: {actual_hex} != {expected_hex}")
    return len(lines)


def main() -> int:
    n_files = verify_manifest()
    print(f"[bundle self_test] MANIFEST.sha256 OK ({n_files} files)")

    cli = ROOT / "bin" / ("lila-asi-cli.exe" if sys.platform.startswith("win") else "lila-asi-cli-portable")
    if not cli.exists() and not sys.platform.startswith("win"):
        cli = ROOT / "bin" / "lila-asi-cli"

    # 1. Zero-dependency verification against bundled signed sample (works on vanilla Python + Windows)
    sample_asi = ROOT / "examples" / "sample_signed.asi"
    sample_pub = ROOT / "examples" / "sample_signed.pub.hex"
    if sample_asi.is_file() and sample_pub.is_file():
        pub_raw = asi_v2.load_ed25519_public_key(sample_pub)
        rep = asi_v2.verify_asi_v2(sample_asi, trusted_pubkey=pub_raw, use_c=True)
        if not rep.get("c_verified"):
            raise RuntimeError("C library verifier did not run in bundle self_test")
        print(f"[bundle self_test] Bundled sample C Ed25519 verify OK (publisher={rep['publisher']})")
        proc = subprocess.run([str(cli), str(sample_asi), "--verify", "--pubkey", pub_raw.hex()], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"CLI verify failed on bundled sample: {proc.stdout}\\n{proc.stderr}")
        with tempfile.TemporaryDirectory() as td:
            tampered = Path(td) / "tampered.asi"
            raw = bytearray(sample_asi.read_bytes())
            raw[8] ^= 0x01
            tampered.write_bytes(raw)
            t_proc = subprocess.run([str(cli), str(tampered), "--verify", "--pubkey", pub_raw.hex()], capture_output=True, text=True)
            if t_proc.returncode == 0:
                raise RuntimeError("CLI verify unexpectedly accepted tampered cartridge!")
        print("[bundle self_test] Tampered sample properly rejected by CLI")

    # 2. If `cryptography` is installed, also run live keygen + sign + verify round-trip
    try:
        priv_raw, pub_raw = asi_v2.generate_ed25519_keypair()
        has_keygen = True
    except ImportError:
        has_keygen = False

    if has_keygen:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            asi_path = tmp / "sample.asi"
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
            )
            weights = asi_v2.pack_weights_section(
                [("token_embd.weight", 0, asi_v2.TENSOR_LAYOUT_ROW_MAJOR, (256, 64), b"\\x00" * (256 * 64 * 4))]
            )
            tok = json.dumps({"tokens": ["<|endoftext|>"] * 64}).encode("utf-8")
            asi_v2.write_asi_v2(
                asi_path,
                arch_id=asi_v2.ARCH_IDS["hybrid_qwen35"],
                flags=0,
                sections=[(asi_v2.SEC_MODEL_CONFIG, 0, cfg), (asi_v2.SEC_WEIGHTS, 0, weights), (asi_v2.SEC_TOKENIZER, 0, tok)],
            )
            asi_v2.sign_asi_v2(asi_path, private_key_bytes=priv_raw, publisher="bundle-check")
            rep = asi_v2.verify_asi_v2(asi_path, trusted_pubkey=pub_raw, use_c=True)
            print(f"[bundle self_test] Live keygen+sign+verify OK (c_verified={rep['c_verified']})")
            proc = subprocess.run([str(cli), str(asi_path), "--verify", "--pubkey", pub_raw.hex()], capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"CLI verify failed: {proc.stdout}\\n{proc.stderr}")

    print("[bundle self_test] ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _cmd_bundle(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    copied: List[str] = []

    lib_candidates = [
        ASI_DIR / "libasi_v2.so",
        ASI_DIR / "liblila_asi.so",
        ASI_DIR / "liblila_asi_portable_scalar.so",
        ASI_DIR / "liblila_asi_portable_avx2.so",
        ASI_DIR / "libasi_v2_arm64.so",
        ASI_DIR / "liblila_asi_arm64_neon.so",
        ASI_DIR / "liblila_asi_arm64_dotprod.so",
        ASI_DIR / "libasi_v2.dll",
        ASI_DIR / "lila_asi_scalar.dll",
        ASI_DIR / "lila_asi_avx2.dll",
        ASI_DIR / "lila_asi.dll",
    ]
    for src in lib_candidates:
        if _copy_if_exists(src, out_dir / "lib" / src.name):
            copied.append(f"lib/{src.name}")

    # Ship libasi_v2.* in python/ too so asi_v2._load_c_lib() finds it out of the box
    for v2name in ("libasi_v2.so", "liblila_asi.so", "libasi_v2.dll", "lila_asi.dll"):
        if _copy_if_exists(ASI_DIR / v2name, out_dir / "python" / v2name):
            copied.append(f"python/{v2name}")

    cli_candidates = [
        ENGINE_DIR / "lila-asi-cli",
        ENGINE_DIR / "lila-asi-cli-portable",
        ENGINE_DIR / "lila-asi-cli-arm64",
        ENGINE_DIR / "lila-asi-cli.exe",
        ENGINE_DIR / "lila-asi-cli-portable.exe",
        ENGINE_DIR / "asi-convert",
        ENGINE_DIR / "asi-convert.exe",
        ENGINE_DIR / "asi-convert-arm64",
    ]
    for src in cli_candidates:
        if _copy_if_exists(src, out_dir / "bin" / src.name):
            copied.append(f"bin/{src.name}")

    for fname in (
        "asi_v2.py",
        "gguf_to_asi_v2.py",
        "gguf_to_asiv.py",
        "gguf_reader.py",
        "toolchain.py",
        "asi_vision_sdk.py",
        "asi_pairing_registry.py",
        "asi_pairing_seal.py",
        "asi_pairing_trainer.py",
        "asi_sieve_seal.py",
        "asi_requant.py",
        "cli.py",
    ):
        if _copy_if_exists(ASI_DIR / fname, out_dir / "python" / fname):
            copied.append(f"python/{fname}")

    for hname in (
        "asi_v2.h",
        "lila_asi.h",
        "asi_tokenizer.h",
        "asi_platform.h",
        "asi_cpu.h",
        "asi_ed25519.h",
        "asi_grammar_sparse.h",
        "asi_state_centric.h",
        "asi_vision.h",
        "asi_kernels.h",
        "asi_graph.h",
        "asi_pairing.h",
        "asi_mcu.h",
    ):
        if _copy_if_exists(ASI_DIR / hname, out_dir / "include" / hname):
            copied.append(f"include/{hname}")

    mcu_candidates = [
        (ASI_DIR / "asi_mcu.h", "mcu/asi_mcu.h"),
        (ASI_DIR / "asi_mcu.c", "mcu/asi_mcu.c"),
        (ASI_DIR / "asi_mcu_riscv32.o", "mcu/asi_mcu_riscv32.o"),
        (ASI_DIR / "asi_mcu_cortexm4f.o", "mcu/asi_mcu_cortexm4f.o"),
        (ENGINE_DIR / "tests" / "test_asi_mcu.c", "mcu/test_asi_mcu.c"),
    ]
    for src, rel in mcu_candidates:
        if _copy_if_exists(src, out_dir / rel):
            copied.append(rel)

    # Generate a pre-signed lightweight verification sample cartridge for zero-dep bundle self-tests
    try:
        priv_raw, pub_raw = asi_v2.generate_ed25519_keypair()
        import json as _json
        ex_dir = out_dir / "examples"
        ex_dir.mkdir(parents=True, exist_ok=True)
        sample_path = ex_dir / "sample_signed.asi"
        sample_pub = ex_dir / "sample_signed.pub.hex"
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
        )
        w = asi_v2.pack_weights_section(
            [("token_embd.weight", 0, asi_v2.TENSOR_LAYOUT_ROW_MAJOR, (256, 64), b"\x00" * (256 * 64 * 4))]
        )
        tok = _json.dumps({"tokens": ["<|endoftext|>"] * 64}).encode("utf-8")
        asi_v2.write_asi_v2(
            sample_path,
            arch_id=asi_v2.ARCH_IDS["hybrid_qwen35"],
            flags=0,
            sections=[(asi_v2.SEC_MODEL_CONFIG, 0, cfg), (asi_v2.SEC_WEIGHTS, 0, w), (asi_v2.SEC_TOKENIZER, 0, tok)],
        )
        asi_v2.sign_asi_v2(sample_path, private_key_bytes=priv_raw, publisher="lila-portable")
        sample_pub.write_text(pub_raw.hex() + "\n", encoding="utf-8")
        copied.append("examples/sample_signed.asi")
        copied.append("examples/sample_signed.pub.hex")
    except ImportError:
        pass

    readme = (
        "# Lila ASI v2.6 Portable Cross-Device Distribution\n\n"
        "Contents:\n"
        "- `bin/`     : Standalone C11 CLIs (`lila-asi-cli*`) and C++17 streaming packer (`asi-convert`: GGUF/Safetensors/Raw -> `.asi` v2) for Linux x86_64, ARM64, and Windows\n"
        "- `lib/`     : Shared libraries for Linux x86_64 (`liblila_asi*.so`), ARM64 NEON/DotProd (`lib*_arm64*.so`), and Windows (`lila_asi*.dll`, `libasi_v2.dll`)\n"
        "- `mcu/`     : Bare-metal freestanding C11 static-arena profile (`asi_mcu.h`, `asi_mcu.c`, `test_asi_mcu.c`, and prebuilt RISC-V32 / Cortex-M4F `.o` objects)\n"
        "- `python/`  : Python cartridge writer, GGUF converter, Vision SDK, Ed25519 signing toolchain (`toolchain.py`)\n"
        "- `include/` : C11 ABI headers (`asi_v2.h`, `lila_asi.h`, `asi_vision.h`, `asi_graph.h`, `asi_mcu.h`, etc.)\n\n"
        "Quick Verify:\n"
        "  python3 self_test.py\n"
        "  python3 python/toolchain.py verify <signed_model.asi>\n"
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    copied.append("README.md")

    self_test_path = out_dir / "self_test.py"
    self_test_path.write_text(_BUNDLE_SELF_TEST, encoding="utf-8")
    try:
        os.chmod(self_test_path, 0o755)
    except OSError:
        pass
    copied.append("self_test.py")

    manifest_lines = []
    for rel in sorted(copied):
        digest = hashlib.sha256((out_dir / rel).read_bytes()).hexdigest()
        manifest_lines.append(f"{digest}  {rel}")
    (out_dir / "MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    # Package portable .tar.gz and .zip archives alongside the directory
    tgz_path = Path(str(out_dir) + ".tar.gz")
    zip_path = Path(str(out_dir) + ".zip")
    with tarfile.open(tgz_path, "w:gz") as tf:
        tf.add(out_dir, arcname=out_dir.name)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(out_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=str(Path(out_dir.name) / file_path.relative_to(out_dir)))

    print(f"Bundled {len(copied) + 1} files into {out_dir}")
    print(f"  Archive (tar.gz) : {tgz_path}")
    print(f"  Archive (zip)    : {zip_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Lila ASI v2.6 Portable Packaging & Signing Toolchain")
    sub = p.add_subparsers(dest="cmd", required=True)

    pk = sub.add_parser("keygen", help="Generate Ed25519 signing keypair")
    pk.add_argument("--out-dir", required=True)
    pk.add_argument("--name", default="lila")
    pk.set_defaults(func=_cmd_keygen)

    pp = sub.add_parser("pack", help="Pack GGUF to ASI v2 and optionally sign")
    pp.add_argument("--gguf", required=True)
    pp.add_argument("--out", required=True)
    pp.add_argument("--max-ctx", type=int, default=None)
    pp.add_argument("--sign-key", default=None)
    pp.add_argument("--publisher", default="lila")
    pp.set_defaults(func=_cmd_pack)

    ps = sub.add_parser("sign", help="Sign an existing ASI v2 cartridge with Ed25519")
    ps.add_argument("--in", dest="input", required=True)
    ps.add_argument("--out", default=None)
    ps.add_argument("--key", required=True)
    ps.add_argument("--publisher", default="lila")
    ps.set_defaults(func=_cmd_sign)

    pv = sub.add_parser("verify", help="Verify ASI v2 CRC-64 + Ed25519 signature")
    pv.add_argument("asi_path")
    pv.add_argument("--pubkey", default=None)
    pv.add_argument("--no-c", action="store_true")
    pv.set_defaults(func=_cmd_verify)

    pi = sub.add_parser("info", help="Inspect ASI v2 cartridge via native CLI")
    pi.add_argument("asi_path")
    pi.set_defaults(func=_cmd_info)

    pb = sub.add_parser("bench", help="Benchmark ASI v2 cartridge via native CLI")
    pb.add_argument("asi_path")
    pb.add_argument("-t", "--threads", type=int, default=2)
    pb.add_argument("-n", "--tokens", type=int, default=32)
    pb.add_argument("--mode", default="fast", choices=["fast", "balanced", "exact"])
    pb.set_defaults(func=_cmd_bench)

    pd = sub.add_parser("bundle", help="Build portable standalone ASI v2.6 distribution")
    pd.add_argument("--out-dir", default=str(ENGINE_DIR / "dist" / "lila-asi-v2.6-portable"))
    pd.set_defaults(func=_cmd_bundle)

    return p


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
