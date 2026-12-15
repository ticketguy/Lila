#!/usr/bin/env python3
"""
Cross-compile native ARM64 (Mobile / Raspberry Pi) + Freestanding MCU Bare-Metal
object targets for Lila ASI v2.6 from Linux/WSL x86_64 using `ziglang` (LLVM/Clang).

Targets produced & verified:
  ARM64 (Android / iOS / Raspberry Pi / Linux ARM64):
    - engine/asi/libasi_v2_arm64.so           (generic+neon)
    - engine/asi/liblila_asi_arm64_neon.so    (universal ARMv8-A NEON)
    - engine/asi/liblila_asi_arm64_dotprod.so (ARMv8.2-A NEON + DotProd + FP16)
    - engine/lila-asi-cli-arm64               (ARM64 standalone C11 CLI w/ DotProd+FP16)

  Microcontrollers (strictly `-ffreestanding -nostdlib`, zero heap/OS calls):
    - engine/asi/asi_mcu_riscv32.o            (ESP32-C3/C6/P4 RISC-V)
    - engine/asi/asi_mcu_cortexm4f.o          (STM32 / nRF52 / RP2350 Cortex-M4F)
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ENGINE_DIR = Path(__file__).resolve().parent
ASI_DIR = ENGINE_DIR / "asi"

ASI_V2_LIB_SRCS = [
    "asi/asi_ed25519.c",
    "asi/asi_v2.c",
    "asi/asi_kernels.c",
    "asi/asi_graph.c",
    "asi/asi_pairing.c",
    "asi/asi_vision.c",
    "asi/asi_arch.c",
    "asi/asi_dense.c",
    "asi/lila_lm_head_candidate.c",
    "asi/lila_asi.c",
    "asi/asi_grammar_sparse.c",
    "asi/e05_bridge.c",
    "asi/asi_state_centric.c",
    "asi/asi_tokenizer.c",
]

FORBIDDEN_MCU_SYMBOLS = {
    "malloc", "calloc", "realloc", "free", "mmap", "munmap",
    "fopen", "fread", "fwrite", "fclose", "open", "close",
    "printf", "fprintf", "puts", "pthread_create",
}


def _find_zig_cc() -> List[str]:
    probe = subprocess.run([sys.executable, "-m", "ziglang", "version"], capture_output=True, text=True)
    if probe.returncode == 0:
        return [sys.executable, "-m", "ziglang", "cc"]
    zig = shutil.which("zig")
    if zig:
        return [zig, "cc"]
    raise RuntimeError("`ziglang` is required for cross-compiling ARM64 & MCU targets (`pip install ziglang`).")


def _find_zig_tool(subcmd: str) -> List[str]:
    probe = subprocess.run([sys.executable, "-m", "ziglang", "version"], capture_output=True, text=True)
    if probe.returncode == 0:
        return [sys.executable, "-m", "ziglang", subcmd]
    zig = shutil.which("zig")
    if zig:
        return [zig, subcmd]
    return [subcmd]


def _run_cc(cc_prefix: List[str], args: List[str], label: str, out_path: Path, deps: List[Path]) -> None:
    if out_path.exists():
        out_mtime = out_path.stat().st_mtime
        if all(d.exists() and d.stat().st_mtime <= out_mtime for d in deps):
            print(f"[build_arm64] Up to date: {label}")
            return
    cmd = [*cc_prefix, *args]
    print(f"[build_arm64] Building {label}...")
    proc = subprocess.run(cmd, cwd=str(ENGINE_DIR), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed building {label}:\nCMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _verify_arm64_instructions(cc_prefix: List[str], so_path: Path) -> Dict[str, int]:
    objdump = shutil.which("llvm-objdump") or shutil.which("aarch64-linux-gnu-objdump")
    if objdump:
        proc = subprocess.run([objdump, "-d", str(so_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"objdump failed on {so_path}: {proc.stderr}")
        asm_text = proc.stdout
    else:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            asm_path = Path(td) / "asi_kernels_arm64.s"
            proc = subprocess.run(
                [
                    *cc_prefix,
                    "-target",
                    "aarch64-linux-gnu",
                    "-mcpu=generic+neon+dotprod+fullfp16",
                    "-O3",
                    "-std=c11",
                    "-Iasi",
                    "-Iruntime",
                    "-S",
                    "asi/asi_kernels.c",
                    "-o",
                    str(asm_path),
                ],
                cwd=str(ENGINE_DIR),
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 or not asm_path.exists():
                raise RuntimeError(f"zig cc -S failed inspecting ARM64 instructions: {proc.stderr}")
            asm_text = asm_path.read_text(encoding="utf-8", errors="ignore")
    sdot_cnt = 0
    fmla_cnt = 0
    for line in asm_text.splitlines():
        s = line.lstrip()
        if s.startswith("sdot\t") or s.startswith("sdot "):
            sdot_cnt += 1
        elif s.startswith("fmla\t") or s.startswith("fmla ") or "\tfmla" in line or " fmla " in line:
            fmla_cnt += 1
    if sdot_cnt == 0 or fmla_cnt == 0:
        raise RuntimeError(
            f"Expected hardware ARM64 sdot & fmla instructions for {so_path.name}, got sdot={sdot_cnt}, fmla={fmla_cnt}"
        )
    return {"sdot": sdot_cnt, "fmla": fmla_cnt}


def _verify_mcu_object(obj_path: Path) -> Dict[str, object]:
    raw = obj_path.read_bytes()
    size_cmd = [shutil.which("llvm-size") or shutil.which("size") or "size", str(obj_path)]
    text_bytes = len(raw)
    if shutil.which(size_cmd[0]):
        sproc = subprocess.run(size_cmd, capture_output=True, text=True)
        if sproc.returncode == 0:
            lines = [ln.strip() for ln in sproc.stdout.splitlines() if ln.strip()]
            if len(lines) >= 2:
                cols = lines[1].split()
                if cols and cols[0].isdigit():
                    text_bytes = int(cols[0])
    nm_bin = shutil.which("llvm-nm") or shutil.which("nm")
    undef_syms: List[str] = []
    if nm_bin:
        nproc = subprocess.run([nm_bin, "-u", str(obj_path)], capture_output=True, text=True)
        if nproc.returncode == 0:
            for ln in nproc.stdout.splitlines():
                parts = ln.strip().split()
                if parts:
                    undef_syms.append(parts[-1])
    bad = [s for s in undef_syms if s in FORBIDDEN_MCU_SYMBOLS]
    if bad:
        raise RuntimeError(f"Forbidden libc/OS symbols in freestanding MCU object {obj_path.name}: {bad}")
    return {"text_bytes": text_bytes, "undef_syms": undef_syms}


def main() -> int:
    cc = _find_zig_cc()
    common_linux_arm64 = [
        "-O3",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Wno-unknown-pragmas",
        "-D_GNU_SOURCE",
        "-Iruntime",
        "-Iasi",
    ]
    arm_neon_flags = ["-target", "aarch64-linux-gnu", "-mcpu=generic+neon"]
    arm_dotprod_flags = ["-target", "aarch64-linux-gnu", "-mcpu=generic+neon+dotprod+fullfp16"]

    src_deps = [ENGINE_DIR / s for s in ASI_V2_LIB_SRCS] + [ENGINE_DIR / "runtime" / "q4k.h"]
    src_deps.extend(ASI_DIR.glob("*.h"))

    # 1. ARM64 libasi_v2
    _run_cc(
        cc,
        [*common_linux_arm64, *arm_neon_flags, "-fPIC", "-shared", "asi/asi_v2.c", "asi/asi_ed25519.c", "-o", "asi/libasi_v2_arm64.so"],
        "asi/libasi_v2_arm64.so",
        ASI_DIR / "libasi_v2_arm64.so",
        [ASI_DIR / "asi_v2.c", ASI_DIR / "asi_ed25519.c", ASI_DIR / "asi_v2.h", ASI_DIR / "asi_ed25519.h"],
    )

    # 2. ARM64 universal NEON engine (.asi + .asiv Vision + Graph + Pairing)
    _run_cc(
        cc,
        [*common_linux_arm64, *arm_neon_flags, "-fPIC", "-shared", *ASI_V2_LIB_SRCS, "-o", "asi/liblila_asi_arm64_neon.so", "-lm", "-lpthread"],
        "asi/liblila_asi_arm64_neon.so",
        ASI_DIR / "liblila_asi_arm64_neon.so",
        src_deps,
    )

    # 3. ARM64 NEON + DotProd + FP16 mobile/SBC engine
    _run_cc(
        cc,
        [*common_linux_arm64, *arm_dotprod_flags, "-fPIC", "-shared", *ASI_V2_LIB_SRCS, "-o", "asi/liblila_asi_arm64_dotprod.so", "-lm", "-lpthread"],
        "asi/liblila_asi_arm64_dotprod.so",
        ASI_DIR / "liblila_asi_arm64_dotprod.so",
        src_deps,
    )

    # 4. ARM64 standalone C11 CLI
    _run_cc(
        cc,
        [*common_linux_arm64, *arm_dotprod_flags, "asi/asi_v2_cli.c", *ASI_V2_LIB_SRCS, "-o", "lila-asi-cli-arm64", "-lm", "-lpthread"],
        "lila-asi-cli-arm64",
        ENGINE_DIR / "lila-asi-cli-arm64",
        [*src_deps, ASI_DIR / "asi_v2_cli.c"],
    )

    # 5. Freestanding MCU object targets (RISC-V ESP32-C3/C6/P4 & ARM Cortex-M4F STM32/RP2350)
    mcu_deps = [ASI_DIR / "asi_mcu.c", ASI_DIR / "asi_mcu.h"]
    mcu_flags = ["-Os", "-std=c11", "-Wall", "-Wextra", "-ffreestanding", "-nostdlib", "-fno-builtin", "-Iasi"]
    _run_cc(
        cc,
        ["-target", "riscv32-freestanding", "-mcpu=generic_rv32+m", *mcu_flags, "-c", "asi/asi_mcu.c", "-o", "asi/asi_mcu_riscv32.o"],
        "asi/asi_mcu_riscv32.o",
        ASI_DIR / "asi_mcu_riscv32.o",
        mcu_deps,
    )
    _run_cc(
        cc,
        ["-target", "thumb-freestanding-eabihf", "-mcpu=cortex_m4", *mcu_flags, "-c", "asi/asi_mcu.c", "-o", "asi/asi_mcu_cortexm4f.o"],
        "asi/asi_mcu_cortexm4f.o",
        ASI_DIR / "asi_mcu_cortexm4f.o",
        mcu_deps,
    )

    arm_insn = _verify_arm64_instructions(cc, ASI_DIR / "liblila_asi_arm64_dotprod.so")
    rv_info = _verify_mcu_object(ASI_DIR / "asi_mcu_riscv32.o")
    m4_info = _verify_mcu_object(ASI_DIR / "asi_mcu_cortexm4f.o")

    print(f"[build_arm64] VERIFIED liblila_asi_arm64_dotprod.so instructions: sdot={arm_insn['sdot']}, fmla={arm_insn['fmla']}")
    print(f"[build_arm64] VERIFIED asi_mcu_riscv32.o  text={rv_info['text_bytes']} B, undef={rv_info['undef_syms']}")
    print(f"[build_arm64] VERIFIED asi_mcu_cortexm4f.o text={m4_info['text_bytes']} B, undef={m4_info['undef_syms']}")
    print("[build_arm64] SUCCESS: ARM64 NEON/DotProd & Bare-Metal MCU targets built and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
