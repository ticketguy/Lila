#!/usr/bin/env python3
"""
Strict, apples-to-apples benchmark harness: Lila ASI (liblila_asi.so C ABI)
vs upstream llama.cpp C++ on identical token IDs. Python only orchestrates
trials and statistics; both engines execute all timed loops in a native worker.

Requirements enforced:
1. Identical integer token IDs tokenized once and fed to both engines.
2. Verified KV/prefix reuse on Turn 2 (only new Turn-2 tokens evaluated).
3. Matched settings: n_ctx=2048, n_threads=2, n_threads_batch=2, n_batch=512,
   use_mmap=True, llama flash_attn=off by default, greedy (temperature=0.0 / argmax).
4. Page-cache warmup (1 discarded trial per engine) + N interleaved pairs
   with alternating engine order and recorded build/run provenance.
5. Fair load measurement by default: load_open_s (open/map) + populate_s
   (MADV_WILLNEED + touch 1 byte per 4 KiB page right after open) -> load_s
   (pass --no-prepopulate for lazy load only).
6. Primary metrics: t1_ttft, t1_dec, t2_ttft, t2_dec, long_prefill_tps.
   Memory metric: rss_mb. Secondary metrics: vm_hwm_mb, load_s, load_open_s.
7. Pure-stdlib stats: median, [min..max], p5, p95, max, 95% bootstrap CI,
   Mann-Whitney U two-sided p-value, G1 Verdict & Claim Engine
   (STRONG WIN, WIN, PARITY, LOSS -> STRICTLY_BEATS / BEATS /
   PARTIAL_ADVANTAGE / DOES_NOT_BEAT), and backward-compatible strict bar.
8. Per-trial OS/hypervisor telemetry: /proc/stat CPU jiffies deltas
   (steal, iowait, user, system, total) and native getrusage(RUSAGE_SELF)
   (ru_minflt, ru_majflt, ru_nvcsw, ru_nivcsw).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_ASI_PATH = "/tmp/qwen35_0.8b.asi"
DEFAULT_GGUF_PATH = "/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf"
DEFAULT_LIB_PATH = str(Path(__file__).resolve().parent.parent / "asi" / "liblila_asi.so")
DEFAULT_NATIVE_WORKER = str(
    Path(__file__).resolve().parent.parent / "bench" / "build" / "bin" / "lila-bench-worker"
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

N_CTX = 2048
N_THREADS = 2
N_BATCH = 512
N_GEN = 32

T1_PROMPT = (
    "<|im_start|>system\n"
    "You are Lila, a concise local AI assistant. Answer clearly and thoroughly."
    "<|im_end|>\n"
    "<|im_start|>user\n"
    "Explain in detail how CPU L1, L2, and L3 caches affect local LLM token generation speed."
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
)

T2_DELTA = (
    "<|im_end|>\n"
    "<|im_start|>user\n"
    "Now explain in detail why memory bandwidth is usually the main bottleneck during autoregressive decoding."
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
)

# ~860-token prompt matching LilaCore system + tools length
_TOOL_SPEC = (
    '{"type":"function","function":{"name":"read_file","description":"Read file contents from workspace.",'
    '"parameters":{"type":"object","properties":{"path":{"type":"string"},"start_line":{"type":"integer"},'
    '"end_line":{"type":"integer"}},"required":["path"]}}}\n'
    '{"type":"function","function":{"name":"write_file","description":"Write or overwrite a file in workspace.",'
    '"parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},'
    '"required":["path","content"]}}}\n'
    '{"type":"function","function":{"name":"run_command","description":"Execute a shell command in workspace.",'
    '"parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout_s":{"type":"integer"}},'
    '"required":["command"]}}}\n'
    '{"type":"function","function":{"name":"search_code","description":"Search codebase with ripgrep.",'
    '"parameters":{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"}},'
    '"required":["pattern"]}}}\n'
)

LONG_PROMPT = (
    "<|im_start|>system\n"
    "You are LilaCore, a local-first AI agent running on the user's workstation. "
    "Follow instructions carefully, verify file paths before editing, and prefer concise, accurate answers.\n\n"
    "## Available Tools\n"
    + (_TOOL_SPEC * 4)
    + "\n## Memory & Context Rules\n"
    "1. Always cite exact file paths and symbol names observed in tool output.\n"
    "2. Never fabricate command results or test outcomes.\n"
    "3. Keep responses structured and avoid unnecessary verbosity.\n"
    "4. Respect workspace boundaries and never modify files outside the active repository.\n"
    "<|im_end|>\n"
    "<|im_start|>user\n"
    "Summarize the available tools and confirm you are ready to assist.<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def _read_proc_stat_cpu() -> Optional[Dict[str, int]]:
    """Read aggregate CPU jiffies from /proc/stat (user, system, iowait, steal, total)."""
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("cpu "):
                    parts = [int(x) for x in line.split()[1:]]
                    # Linux /proc/stat: user nice system idle iowait irq softirq steal [guest guest_nice]
                    # guest/guest_nice are already included in user/nice.
                    core = parts[:8] if len(parts) >= 8 else parts
                    return {
                        "user": parts[0] if len(parts) > 0 else 0,
                        "system": parts[2] if len(parts) > 2 else 0,
                        "iowait": parts[4] if len(parts) > 4 else 0,
                        "steal": parts[7] if len(parts) > 7 else 0,
                        "total": sum(core),
                    }
    except OSError:
        return None
    return None


def _collect_lila_asi_env() -> Dict[str, str]:
    """Capture all active LILA_ASI_* environment variables."""
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith("LILA_ASI_")}


def _collect_hardware_passport(n_threads: int) -> Dict[str, Any]:
    """Collect CPU model, core topology, ISA tier, SIMD flags, and RAM info."""
    arch = platform.machine() or "unknown"
    cpu_model = platform.processor() or "unknown"
    vendor_id = "unknown"
    flags: set[str] = set()
    phys_cores: set[Tuple[str, str]] = set()
    cpu_cores_fallback: Optional[int] = None

    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            cpuinfo = f.read()
        m_model = re.search(r"^(?:model name|Model|Processor|Hardware)\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
        if m_model:
            cpu_model = m_model.group(1).strip()
        m_vendor = re.search(r"^(?:vendor_id|CPU implementer)\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
        if m_vendor:
            vendor_id = m_vendor.group(1).strip()
        m_flags = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
        if m_flags:
            flags = set(m_flags.group(1).split())
        m_cc = re.search(r"^cpu cores\s*:\s*(\d+)$", cpuinfo, re.MULTILINE)
        if m_cc:
            cpu_cores_fallback = int(m_cc.group(1))
        cur_pkg = "0"
        for line in cpuinfo.splitlines():
            if line.startswith("physical id"):
                cur_pkg = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                cur_core = line.split(":", 1)[1].strip()
                phys_cores.add((cur_pkg, cur_core))

    if cpu_model in ("", "unknown", arch):
        try:
            out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=2, check=False)
            if out.returncode == 0:
                m_lscpu = re.search(r"^Model name:\s*(.+)$", out.stdout, re.MULTILINE)
                if m_lscpu:
                    cpu_model = m_lscpu.group(1).strip()
        except OSError:
            pass

    logical_cpus = os.cpu_count() or 1
    core_count = len(phys_cores) if phys_cores else (cpu_cores_fallback or logical_cpus)
    ram_total_gib, ram_avail_gib = 0.0, 0.0
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
            meminfo = f.read()
        mt = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
        ma = re.search(r"^MemAvailable:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
        if mt:
            ram_total_gib = int(mt.group(1)) / (1024.0 * 1024.0)
        if ma:
            ram_avail_gib = int(ma.group(1)) / (1024.0 * 1024.0)

    simd_keys = [
        "avx2", "fma", "f16c", "avx_vnni",
        "avx512f", "avx512bw", "avx512vl", "avx512_vnni",
        "asimd", "neon", "dotprod", "asimddp", "fp16", "i8mm",
    ]
    simd_present = [k for k in simd_keys if k in flags]
    if "avx512f" in flags and "avx512_vnni" in flags:
        isa_tier = "AVX-512 + VNNI"
    elif "avx512f" in flags:
        isa_tier = "AVX-512"
    elif "avx2" in flags:
        isa_tier = "AVX2 + FMA" if "fma" in flags else "AVX2"
    elif "asimd" in flags or "neon" in flags or arch.lower() in ("aarch64", "arm64"):
        isa_tier = "ARM64 NEON + DotProd" if ("dotprod" in flags or "asimddp" in flags) else "ARM64 NEON"
    else:
        isa_tier = arch

    return {
        "arch": arch,
        "os": platform.system() or "unknown",
        "release": platform.release() or "unknown",
        "hostname": platform.node() or "unknown",
        "vendor_id": vendor_id,
        "cpu_model": cpu_model,
        "physical_cores": core_count,
        "logical_cpus": logical_cpus,
        "bench_threads": n_threads,
        "isa_tier": isa_tier,
        "simd_flags": simd_present,
        "hypervisor": "hypervisor" in flags,
        "ram_total_gib": round(ram_total_gib, 3),
        "ram_avail_gib": round(ram_avail_gib, 3),
    }


def _print_hardware_passport(passport: Dict[str, Any], lila_asi_env: Dict[str, str]) -> None:
    """Print the Hardware Passport and active LILA_ASI_* env vars."""
    simd_str = ", ".join(passport.get("simd_flags", [])) or "none"
    env_str = ", ".join(f"{k}={v}" for k, v in lila_asi_env.items()) if lila_asi_env else "none"
    print("=== Hardware Passport ===")
    print(f"Arch / Vendor : {passport['arch']} ({passport['vendor_id']}) | OS={passport['os']} {passport['release']}")
    print(f"CPU Model     : {passport['cpu_model']}")
    print(
        f"Cores/Threads : {passport['physical_cores']} physical / {passport['logical_cpus']} logical "
        f"(bench_threads={passport['bench_threads']}, hypervisor={passport['hypervisor']})"
    )
    print(f"ISA Tier      : {passport['isa_tier']} | SIMD: {simd_str}")
    print(f"System RAM    : {passport['ram_total_gib']:.2f} GiB total ({passport['ram_avail_gib']:.2f} GiB available)")
    print(f"LILA_ASI_* env: {env_str}")


def _native_worker_path(native_worker: Optional[str] = None) -> Path:
    """Resolve an explicitly built native worker; never fall back to Python."""
    path = Path(
        native_worker or os.environ.get("LILA_NATIVE_BENCH_WORKER") or DEFAULT_NATIVE_WORKER
    ).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Native C++ benchmark worker not found: {path}. "
            "Build the worker under engine/bench or pass --native-worker PATH."
        )
    if not os.access(path, os.X_OK):
        raise PermissionError(f"Native C++ benchmark worker is not executable: {path}")
    return path


def _native_request(
    request: Dict[str, Any], native_worker: Optional[str] = None
) -> Dict[str, Any]:
    """Execute one native operation, using stdin to preserve exact JSON/tokens."""
    worker = _native_worker_path(native_worker)
    try:
        proc = subprocess.run(
            [str(worker)],
            input=json.dumps(request, ensure_ascii=False) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"Unable to start native benchmark worker {worker}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "no diagnostic output").strip()[-4000:]
        raise RuntimeError(
            f"Native benchmark {request.get('op', 'operation')} failed "
            f"(exit {proc.returncode}): {detail}"
        )
    try:
        result = json.loads(proc.stdout)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(
            "Native benchmark worker must return exactly one JSON object on stdout; "
            f"stderr: {proc.stderr.strip()[-2000:]}"
        ) from exc
    if not isinstance(result, dict):
        raise RuntimeError("Native benchmark worker returned a JSON value instead of an object")
    if request.get("op") in ("trial", "diagnose") and proc.stderr:
        result["native_stderr"] = proc.stderr[-20000:]
        result["native_stderr_truncated"] = len(proc.stderr) > 20000
    return result


def _validate_tokens(tokens: Dict[str, Any]) -> Dict[str, List[int]]:
    """Reject malformed input before timing or allowing either engine to run."""
    if not isinstance(tokens, dict):
        raise ValueError("Token input must contain t1, t2 and long arrays")
    validated = {}
    for name in ("t1", "t2", "long"):
        ids = tokens.get(name)
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{name} must be a nonempty token array")
        if any(type(token) is not int or token < 0 or token > 2147483647 for token in ids):
            raise ValueError(f"{name} must contain nonnegative int32 token IDs")
        validated[name] = list(ids)
    return validated


def _validate_trial_result(
    result: Dict[str, Any], engine: str, tokens: Dict[str, List[int]], n_gen: int
) -> None:
    if result.get("engine") != engine or result.get("native") is not True:
        raise RuntimeError(f"Worker returned an invalid native {engine} trial identity")
    if result.get("validation_only"):
        raise RuntimeError("Diagnostic/teacher-forced results cannot enter performance statistics")
    for name in (
        "load_s", "load_open_s", "populate_s", "t1_ttft", "t1_dec", "t2_ttft",
        "t2_dec", "long_prefill_tps", "rss_mb", "vm_hwm_mb",
    ):
        value = result.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise RuntimeError(f"Native {engine} trial has invalid metric {name}: {value!r}")
        if name in ("t1_dec", "t2_dec", "long_prefill_tps") and value == 0:
            raise RuntimeError(f"Native {engine} trial has zero throughput for {name}")
    for name in ("ru_minflt", "ru_majflt", "ru_nvcsw", "ru_nivcsw"):
        if type(result.get(name)) is not int or result[name] < 0:
            raise RuntimeError(f"Native {engine} trial has invalid counter {name}")
    if type(result.get("t2_eval_tokens")) is not int or result["t2_eval_tokens"] != len(tokens["t2"]):
        raise RuntimeError(f"Native {engine} did not evaluate exactly the Turn-2 suffix")
    if type(result.get("t2_pos_before")) is not int or result["t2_pos_before"] != len(tokens["t1"]) + n_gen:
        raise RuntimeError(f"Native {engine} did not preserve the Turn-1 state for Turn 2")
    for turn in ("t1", "t2"):
        ids = result.get(f"{turn}_generated_ids")
        if (
            not isinstance(ids, list) or len(ids) != n_gen + 1
            or any(type(token) is not int or token < 0 or token > 2147483647 for token in ids)
            or type(result.get(f"{turn}_first_tok")) is not int
            or result[f"{turn}_first_tok"] != ids[0]
        ):
            raise RuntimeError(f"Native {engine} has invalid generated token IDs for {turn}")


def run_asi_trial(
    asi_path: str,
    lib_path: str,
    t1_ids: List[int],
    t2_ids: List[int],
    long_ids: List[int],
    n_ctx: int,
    n_threads: int,
    n_batch: int,
    n_gen: int,
    prepopulate: bool = True,
    *,
    native_worker: Optional[str] = None,
    gguf_path: str = DEFAULT_GGUF_PATH,
    llama_flash_attn: str = "off",
) -> Dict:
    """Run ASI's unchanged C ABI inside the native benchmark process."""
    return _run_worker_subprocess(
        "asi", asi_path, gguf_path, lib_path,
        json.dumps({"t1": t1_ids, "t2": t2_ids, "long": long_ids}),
        n_ctx, n_threads, n_batch, n_gen, prepopulate,
        native_worker=native_worker, llama_flash_attn=llama_flash_attn,
    )


def run_llama_trial(
    gguf_path: str,
    t1_ids: List[int],
    t2_ids: List[int],
    long_ids: List[int],
    n_ctx: int,
    n_threads: int,
    n_batch: int,
    n_gen: int,
    prepopulate: bool = True,
    *,
    native_worker: Optional[str] = None,
    asi_path: str = DEFAULT_ASI_PATH,
    asi_lib_path: str = DEFAULT_LIB_PATH,
    llama_flash_attn: str = "off",
    llama_options: Optional[Dict[str, Any]] = None,
) -> Dict:
    """Run upstream llama.cpp directly, with no Python inference binding."""
    return _run_worker_subprocess(
        "llama", asi_path, gguf_path, asi_lib_path,
        json.dumps({"t1": t1_ids, "t2": t2_ids, "long": long_ids}),
        n_ctx, n_threads, n_batch, n_gen, prepopulate,
        native_worker=native_worker, llama_flash_attn=llama_flash_attn, llama_options=llama_options,
    )


def _bootstrap_median_ci(xs: Sequence[float], n_boot: int = 10000, seed: int = 42) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(xs)
    if n == 1:
        return (xs[0], xs[0])
    medians = sorted(statistics.median(rng.choices(xs, k=n)) for _ in range(n_boot))
    lo = medians[int(0.025 * n_boot)]
    hi = medians[min(n_boot - 1, int(0.975 * n_boot))]
    return (lo, hi)


def _mann_whitney_u_p(x: Sequence[float], y: Sequence[float]) -> float:
    """Two-sided Mann-Whitney U p-value in pure Python stdlib."""
    n1, n2 = len(x), len(y)
    combined = [(v, 0) for v in x] + [(v, 1) for v in y]
    combined.sort(key=lambda t: t[0])

    n_tot = n1 + n2
    ranks2 = [0] * n_tot  # doubled ranks (integers) to handle ties exactly
    tie_groups: List[int] = []
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and combined[j][0] == combined[i][0]:
            j += 1
        # 1-based average rank is (i+1 + j)/2, so doubled rank is (i + 1 + j)
        avg_r2 = i + 1 + j
        for k in range(i, j):
            ranks2[k] = avg_r2
        if j - i > 1:
            tie_groups.append(j - i)
        i = j

    r1_2 = sum(ranks2[k] for k in range(n_tot) if combined[k][1] == 0)
    u1 = r1_2 / 2.0 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u_obs = min(u1, u2)

    # Exact DP over doubled rank sums when n_tot <= 20
    if n_tot <= 20:
        dp: Dict[Tuple[int, int], int] = {(0, 0): 1}
        for r2 in ranks2:
            new_dp = dict(dp)
            for (cnt, s), ways in dp.items():
                if cnt < n1:
                    key = (cnt + 1, s + r2)
                    new_dp[key] = new_dp.get(key, 0) + ways
            dp = new_dp

        total_ways = math.comb(n_tot, n1)
        target_max = min(u1, u2)
        extreme = 0
        for (cnt, s), ways in dp.items():
            if cnt == n1:
                cur_u1 = s / 2.0 - n1 * (n1 + 1) / 2.0
                cur_u = min(cur_u1, n1 * n2 - cur_u1)
                if cur_u <= target_max + 1e-9:
                    extreme += ways
        return min(1.0, extreme / total_ways)

    # Normal approximation with tie correction + continuity correction
    mean_u = n1 * n2 / 2.0
    tie_term = sum(t**3 - t for t in tie_groups) / (n_tot * (n_tot - 1)) if n_tot > 1 else 0.0
    var_u = (n1 * n2 / 12.0) * ((n_tot + 1) - tie_term)
    if var_u <= 0.0:
        return 1.0
    z = (abs(u_obs - mean_u) - 0.5) / math.sqrt(var_u)
    z = max(0.0, z)
    return min(1.0, math.erfc(z / math.sqrt(2.0)))


def _percentile(xs: Sequence[float], q: float) -> float:
    """Return the q-th percentile (0..100) using linear interpolation (type 7)."""
    if not xs:
        raise ValueError("Cannot compute percentile of an empty sequence")
    s = sorted(xs)
    if len(s) == 1:
        return float(s[0])
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


PRIMARY_METRICS: Tuple[str, ...] = (
    "t1_ttft",
    "t1_dec",
    "t2_ttft",
    "t2_dec",
    "long_prefill_tps",
)
MEMORY_METRIC = "rss_mb"
SECONDARY_METRICS: Tuple[str, ...] = ("vm_hwm_mb", "load_s", "load_open_s")


def _engine_stats(xs: Sequence[float]) -> Dict[str, float]:
    """Compute pure-stdlib summary statistics for one engine's metric samples."""
    ci_lo, ci_hi = _bootstrap_median_ci(xs)
    return {
        "median": statistics.median(xs),
        "min": min(xs),
        "max": max(xs),
        "p5": _percentile(xs, 5.0),
        "p95": _percentile(xs, 95.0),
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
    }


def _evaluate_verdict(
    ax: Sequence[float],
    lx: Sequence[float],
    a_stats: Dict[str, float],
    l_stats: Dict[str, float],
    direction: str,
) -> Tuple[float, str, bool]:
    """Return (mwu_p, legacy_bar_verdict_label, strict_passed) without overclaiming ties."""
    pval = _mann_whitney_u_p(ax, lx)
    if pval >= 0.05:
        return pval, f"PARITY (p={pval:.4g})", False

    sign = 1.0 if direction == "higher" else -1.0
    non_overlap_asi = (
        a_stats["min"] > l_stats["max"]
        if direction == "higher"
        else a_stats["max"] < l_stats["min"]
    )
    a_med_s, l_med_s = sign * a_stats["median"], sign * l_stats["median"]
    if a_med_s != l_med_s:
        asi_in_favor = a_med_s > l_med_s
    else:
        wins = sum(1 for a in ax for b in lx if sign * a > sign * b)
        losses = sum(1 for a in ax for b in lx if sign * a < sign * b)
        asi_in_favor = wins > losses

    if non_overlap_asi:
        return pval, "PASS", True
    if asi_in_favor:
        return pval, "ADVANTAGE (overlap)", False
    return pval, "FAIL", False


def _evaluate_g1_verdict(
    ax: Sequence[float],
    lx: Sequence[float],
    a_stats: Dict[str, float],
    l_stats: Dict[str, float],
    direction: str,
    pval: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate G1 statistical + magnitude + worst-5% tail verdict for one metric."""
    if pval is None:
        pval = _mann_whitney_u_p(ax, lx)

    a_med = a_stats["median"]
    l_med = l_stats["median"]
    rel_diff_pct = ((a_med - l_med) / l_med * 100.0) if l_med != 0.0 else 0.0
    asi_vs_llama_ratio = (a_med / l_med) if l_med != 0.0 else 1.0
    p95_ratio = (a_stats["p95"] / l_stats["p95"]) if l_stats["p95"] != 0.0 else 1.0

    if direction == "higher":
        gain = ((a_med - l_med) / l_med) if l_med != 0.0 else 0.0
        tail_ratio = (a_stats["p5"] / l_stats["p5"]) if l_stats["p5"] != 0.0 else 1.0
        tail_ok = a_stats["p5"] >= 0.90 * l_stats["p5"]
        tail_degradation_pct = (
            ((l_stats["p5"] - a_stats["p5"]) / l_stats["p5"] * 100.0)
            if l_stats["p5"] != 0.0
            else 0.0
        )
        non_overlap_asi = a_stats["min"] > l_stats["max"]
    else:
        gain = ((l_med - a_med) / l_med) if l_med != 0.0 else 0.0
        tail_ratio = p95_ratio
        tail_ok = a_stats["p95"] <= 1.10 * l_stats["p95"]
        tail_degradation_pct = (
            ((a_stats["p95"] - l_stats["p95"]) / l_stats["p95"] * 100.0)
            if l_stats["p95"] != 0.0
            else 0.0
        )
        non_overlap_asi = a_stats["max"] < l_stats["min"]

    improvement_pct = 100.0 * gain
    sign = 1.0 if direction == "higher" else -1.0
    if gain == 0.0:
        wins = sum(1 for a in ax for b in lx if sign * a > sign * b)
        losses = sum(1 for a in ax for b in lx if sign * a < sign * b)
        llama_in_favor = losses > wins
    else:
        llama_in_favor = gain < 0.0

    if gain >= 0.03 and pval < 0.01:
        if tail_ok:
            g1_verdict = "STRONG WIN" if non_overlap_asi else "WIN"
        else:
            g1_verdict = "PARITY (tail>10%)"
    elif gain < -0.03 or (pval < 0.01 and llama_in_favor):
        g1_verdict = "LOSS"
    else:
        g1_verdict = "PARITY"

    return {
        "mwu_p": pval,
        "rel_diff_pct": rel_diff_pct,
        "improvement_pct": improvement_pct,
        "asi_vs_llama_ratio": asi_vs_llama_ratio,
        "tail_ratio": tail_ratio,
        "p95_ratio": p95_ratio,
        "tail_degradation_pct": tail_degradation_pct,
        "tail_ok": tail_ok,
        "non_overlap_asi": non_overlap_asi,
        "g1_verdict": g1_verdict,
    }


def _evaluate_claim_verdict(
    summary_export: Dict[str, Dict[str, Any]],
    n_pairs: int,
    cpu_label: str = "unknown CPU",
    n_threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute the G1 Claim Engine verdict from per-metric summary verdicts."""
    primary_verdicts = {k: str(summary_export[k]["g1_verdict"]) for k in PRIMARY_METRICS}
    rss_verdict = str(summary_export[MEMORY_METRIC]["g1_verdict"])

    n_strong_win = sum(1 for v in primary_verdicts.values() if v == "STRONG WIN")
    n_win_or_strong = sum(1 for v in primary_verdicts.values() if v in ("WIN", "STRONG WIN"))
    n_parity = sum(1 for v in primary_verdicts.values() if v.startswith("PARITY"))
    n_loss = sum(1 for v in primary_verdicts.values() if v == "LOSS")
    rss_win = rss_verdict in ("WIN", "STRONG WIN")
    rss_loss = rss_verdict == "LOSS"
    dec_ok = primary_verdicts["t1_dec"] != "LOSS" and primary_verdicts["t2_dec"] != "LOSS"

    if n_strong_win == len(PRIMARY_METRICS) and rss_win:
        status = "STRICTLY_BEATS"
    elif n_loss == 0 and dec_ok and n_win_or_strong >= 3 and rss_win:
        status = "BEATS"
    elif not rss_loss and (n_win_or_strong + int(rss_win)) >= 1 and n_loss < max(1, n_win_or_strong):
        status = "PARTIAL_ADVANTAGE"
    else:
        status = "DOES_NOT_BEAT"

    reasons: List[str] = []
    if n_pairs < 15:
        reasons.append(f"N={n_pairs} < 15 required for G1")
    for k in (*PRIMARY_METRICS, MEMORY_METRIC):
        v = str(summary_export[k]["g1_verdict"])
        if v == "LOSS":
            reasons.append(f"{k}=LOSS ({summary_export[k]['improvement_pct']:+.1f}%)")
        elif "tail>10%" in v:
            reasons.append(f"{k}={v} (tail_ratio={summary_export[k]['tail_ratio']:.3f})")
    if not rss_win and rss_verdict != "LOSS":
        reasons.append(f"rss_mb={rss_verdict}")
    if status in ("PARTIAL_ADVANTAGE", "DOES_NOT_BEAT"):
        if n_win_or_strong < 3:
            reasons.append(f"only {n_win_or_strong}/5 primary WIN/STRONG WIN")

    t_suffix = f" ({n_threads} threads)" if n_threads is not None else ""
    if n_pairs < 15:
        allowed_claim = f"Does not beat llama.cpp on {cpu_label}{t_suffix} ({'; '.join(reasons)})"
    elif status == "STRICTLY_BEATS":
        allowed_claim = f"Strictly beats llama.cpp on {cpu_label}{t_suffix}"
    elif status == "BEATS":
        allowed_claim = f"Beats llama.cpp on {cpu_label}{t_suffix}"
    else:
        detail = "; ".join(reasons) if reasons else status
        allowed_claim = f"Does not beat llama.cpp on {cpu_label}{t_suffix} ({detail})"

    all_verdicts = {k: str(v["g1_verdict"]) for k, v in summary_export.items()}
    return {
        "status": status,
        "allowed_claim": allowed_claim,
        "n_pairs": n_pairs,
        "g1_sample_size_met": n_pairs >= 15,
        "primary_metrics": list(PRIMARY_METRICS),
        "memory_metric": MEMORY_METRIC,
        "primary_strong_wins": n_strong_win,
        "primary_wins_or_strong": n_win_or_strong,
        "primary_parities": n_parity,
        "primary_losses": n_loss,
        "rss_verdict": rss_verdict,
        "decode_not_loss": dec_ok,
        "verdicts": all_verdicts,
        "reasons": reasons,
    }


def _summarize_telemetry(asi_runs: Sequence[Dict], llama_runs: Sequence[Dict]) -> Dict[str, Dict[str, Any]]:
    """Summarize OS/hypervisor telemetry across all trials without dropping outliers."""
    out: Dict[str, Dict[str, Any]] = {}
    for label, runs in (("asi", asi_runs), ("llama", llama_runs)):
        steals = [int(r.get("steal_jiffies", 0)) for r in runs]
        iowaits = [int(r.get("iowait_jiffies", 0)) for r in runs]
        majflts = [int(r.get("ru_majflt", 0)) for r in runs]
        nivcsws = [int(r.get("ru_nivcsw", 0)) for r in runs]
        out[label] = {
            "steal_jiffies_total": sum(steals),
            "steal_jiffies_max": max(steals, default=0),
            "steal_trials": sum(1 for s in steals if s > 0),
            "iowait_jiffies_total": sum(iowaits),
            "iowait_jiffies_max": max(iowaits, default=0),
            "ru_majflt_total": sum(majflts),
            "ru_majflt_max": max(majflts, default=0),
            "ru_nivcsw_median": statistics.median(nivcsws) if nivcsws else 0,
            "ru_nivcsw_max": max(nivcsws, default=0),
        }
    return out


def _format_engine_summary(stats: Dict[str, float]) -> Tuple[str, str]:
    """Format median [min..max] (95% CI) and tail (p5 / p95 / max) strings."""
    med_ci = (
        f"{stats['median']:.3f} [{stats['min']:.3f}..{stats['max']:.3f}] "
        f"({stats['ci95_lo']:.3f}..{stats['ci95_hi']:.3f})"
    )
    tail = f"{stats['p5']:.3f}/{stats['p95']:.3f}/{stats['max']:.3f}"
    return med_ci, tail


def _summarize_and_print(
    asi_runs: Sequence[Dict],
    llama_runs: Sequence[Dict],
    metrics: Sequence[Tuple[str, str, str, bool]],
    cpu_label: str = "unknown CPU",
    n_threads: Optional[int] = None,
) -> Tuple[Dict[str, Dict], str, Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Compute stats, G1 verdicts, claim verdict, and print summary tables."""
    rows = []
    all_primary_pass = True
    summary_export: Dict[str, Dict] = {}

    for key, unit, direction, is_primary in metrics:
        ax = [r[key] for r in asi_runs]
        lx = [r[key] for r in llama_runs]
        a_stats = _engine_stats(ax)
        l_stats = _engine_stats(lx)
        pval, bar_verdict, passed = _evaluate_verdict(ax, lx, a_stats, l_stats, direction)
        g1_info = _evaluate_g1_verdict(ax, lx, a_stats, l_stats, direction, pval=pval)

        if is_primary and not passed:
            all_primary_pass = False

        role = (
            "primary"
            if key in PRIMARY_METRICS
            else ("memory" if key == MEMORY_METRIC else "secondary")
        )
        bar_str = bar_verdict + ("" if is_primary else " (sec)")
        g1_str = str(g1_info["g1_verdict"]) + ("" if role != "secondary" else " (sec)")
        a_str, a_tail = _format_engine_summary(a_stats)
        l_str, l_tail = _format_engine_summary(l_stats)
        rows.append((
            key,
            unit,
            direction,
            a_str,
            a_tail,
            l_str,
            l_tail,
            f"{g1_info['improvement_pct']:+.1f}%",
            f"{g1_info['tail_ratio']:.3f}",
            f"{pval:.4g}",
            g1_str,
            bar_str,
        ))

        summary_export[key] = {
            "unit": unit,
            "direction": direction,
            "primary": is_primary,
            "role": role,
            "asi": a_stats,
            "llama": l_stats,
            "mwu_p": pval,
            "rel_diff_pct": g1_info["rel_diff_pct"],
            "improvement_pct": g1_info["improvement_pct"],
            "asi_vs_llama_ratio": g1_info["asi_vs_llama_ratio"],
            "tail_ratio": g1_info["tail_ratio"],
            "p95_ratio": g1_info["p95_ratio"],
            "tail_degradation_pct": g1_info["tail_degradation_pct"],
            "tail_ok": g1_info["tail_ok"],
            "non_overlap_asi": g1_info["non_overlap_asi"],
            "g1_verdict": g1_info["g1_verdict"],
            "bar_verdict": bar_verdict,
        }

    headers = (
        "Metric",
        "Unit",
        "Dir",
        "ASI med [min..max] (95% CI)",
        "ASI p5/p95/max",
        "llama med [min..max] (95% CI)",
        "llama p5/p95/max",
        "Gain%",
        "TailR",
        "MWU p",
        "G1",
        "Bar",
    )
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    print("\n=== Statistical Summary, G1 Claim Engine & Strict Bar Verdict ===")
    header_line = " ".join(f"{h:<{w}}" for h, w in zip(headers, widths))
    print(header_line)
    print("-" * len(header_line))
    for row in rows:
        print(" ".join(f"{val:<{w}}" for val, w in zip(row, widths)))

    telemetry = _summarize_telemetry(asi_runs, llama_runs)
    print("\n=== OS & Hypervisor Trial Telemetry (no outliers dropped) ===")
    for eng in ("asi", "llama"):
        t = telemetry[eng]
        print(
            f"  {eng:<5s}: steal_jiffies total={t['steal_jiffies_total']} max={t['steal_jiffies_max']} "
            f"(trials={t['steal_trials']}/{len(asi_runs)}), "
            f"iowait_total={t['iowait_jiffies_total']} max={t['iowait_jiffies_max']}, "
            f"majflt_total={t['ru_majflt_total']} max={t['ru_majflt_max']}, "
            f"nivcsw med={t['ru_nivcsw_median']:.0f} max={t['ru_nivcsw_max']}"
        )

    overall_verdict = "PASS" if all_primary_pass else "FAIL"
    claim_verdict = _evaluate_claim_verdict(
        summary_export, len(asi_runs), cpu_label=cpu_label, n_threads=n_threads
    )
    print(f"\nOVERALL PRIMARY BAR: {overall_verdict}")
    print(
        f"G1 CLAIM VERDICT   : {claim_verdict['status']} "
        f"(primary_win={claim_verdict['primary_wins_or_strong']}/5, "
        f"strong={claim_verdict['primary_strong_wins']}/5, "
        f"loss={claim_verdict['primary_losses']}, rss={claim_verdict['rss_verdict']})"
    )
    print(f"ALLOWED CLAIM      : {claim_verdict['allowed_claim']}")
    return summary_export, overall_verdict, claim_verdict, telemetry


def _tokenize_once(
    gguf_path: str, native_worker: Optional[str] = None
) -> Dict[str, List[int]]:
    """Use upstream C++ tokenization once; send identical IDs to both engines."""
    result = _native_request(
        {
            "op": "tokenize",
            "model_path": gguf_path,
            "prompts": {"t1": T1_PROMPT, "t2": T2_DELTA, "long": LONG_PROMPT},
        },
        native_worker,
    )
    return _validate_tokens(result)


def _run_worker_subprocess(
    engine: str,
    asi_path: str,
    gguf_path: str,
    lib_path: str,
    tokens_json: str,
    n_ctx: int,
    n_threads: int,
    n_batch: int,
    n_gen: int,
    prepopulate: bool = True,
    *,
    native_worker: Optional[str] = None,
    llama_flash_attn: str = "off",
    llama_options: Optional[Dict[str, Any]] = None,
) -> Dict:
    if engine not in ("asi", "llama"):
        raise ValueError(f"Unknown benchmark engine: {engine}")
    if llama_flash_attn not in ("off", "on", "auto"):
        raise ValueError(f"Invalid llama.cpp flash-attention mode: {llama_flash_attn}")
    for name, value in (("n_ctx", n_ctx), ("n_threads", n_threads), ("n_batch", n_batch), ("n_gen", n_gen)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    tokens = _validate_tokens(json.loads(tokens_json))
    required_context = max(
        len(tokens["t1"]) + len(tokens["t2"]) + 2 * n_gen, len(tokens["long"])
    )
    if required_context > n_ctx:
        raise ValueError(f"n_ctx={n_ctx} is smaller than required context {required_context}")
    request = {
        "op": "trial",
        "engine": engine,
        "asi_path": asi_path,
        "gguf_path": gguf_path,
        "asi_lib_path": str(Path(lib_path).expanduser().resolve()),
        "n_ctx": n_ctx,
        "n_threads": n_threads,
        "n_batch": n_batch,
        "n_gen": n_gen,
        "prepopulate": prepopulate,
        "flash_attn": llama_flash_attn,
        "tokens": tokens,
    }
    if engine == "llama" and llama_options:
        request.update(_validate_llama_options(llama_options))
    cpu_before = _read_proc_stat_cpu()
    result = _native_request(request, native_worker)
    cpu_after = _read_proc_stat_cpu()
    _validate_trial_result(result, engine, tokens, n_gen)
    for name in ("steal", "iowait", "user", "system", "total"):
        result[f"{name}_jiffies"] = (
            max(0, cpu_after[name] - cpu_before[name])
            if cpu_before is not None and cpu_after is not None else 0
        )
    return result


def _validate_llama_options(options: Dict[str, Any]) -> Dict[str, Any]:
    """Allow tuning native CPU settings without overriding models or workloads."""
    permitted = {"n_threads", "n_threads_batch", "n_batch", "n_ubatch", "flash_attn", "backend_sampling", "cpu_repack", "llama_lookup", "cpu_poll", "cpu_ids"}
    if not isinstance(options, dict) or set(options) - permitted:
        raise ValueError("Invalid native llama.cpp configuration fields")
    for name in ("n_threads", "n_threads_batch", "n_batch", "n_ubatch"):
        if name in options and (type(options[name]) is not int or options[name] < 1):
            raise ValueError(name + " must be a positive integer")
    if "flash_attn" in options and options["flash_attn"] not in ("off", "on", "auto"):
        raise ValueError("Invalid native flash-attention mode")
    if "backend_sampling" in options and type(options["backend_sampling"]) is not bool:
        raise ValueError("backend_sampling must be boolean")
    if "cpu_repack" in options and type(options["cpu_repack"]) is not bool:
        raise ValueError("cpu_repack must be boolean")
    if "cpu_poll" in options and (type(options["cpu_poll"]) is not int or not 0 <= options["cpu_poll"] <= 100):
        raise ValueError("cpu_poll must be 0..100")
    if "cpu_ids" in options:
        value = options["cpu_ids"]
        if not isinstance(value, list) or not value or any(type(id) is not int or id < 0 or id >= 512 for id in value):
            raise ValueError("cpu_ids must contain nonnegative CPU indices below 512")
    if "llama_lookup" in options:
        value = options["llama_lookup"]
        if not isinstance(value, dict) or set(value) - {"type", "n_max", "ngram_n", "ngram_mod_n", "min_hits", "n_min", "rollback"}:
            raise ValueError("Invalid native lookup configuration fields")
        type_value = value.get("type", "none")
        kinds = type_value.split(",") if isinstance(type_value, str) else []
        if not kinds or len(kinds) != len(set(kinds)) or (len(kinds) > 1 and "none" in kinds) or any(
            kind not in ("none", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache") for kind in kinds):
            raise ValueError("Invalid native lookup mode")
        for name in ("n_max", "ngram_n", "ngram_mod_n", "min_hits", "n_min"):
            if name in value and (type(value[name]) is not int or value[name] < 1):
                raise ValueError("Invalid lookup " + name)
        if value.get("rollback", "snapshots") not in ("snapshots", "checkpoint"):
            raise ValueError("Invalid lookup rollback policy")
    return dict(options)


def _load_llama_config(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(value, dict) and "options" in value:
        value = value["options"]
    return _validate_llama_options(value)


def _source_provenance() -> Dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
            text=True, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain=v1"], cwd=root, capture_output=True,
            text=True, check=True,
        ).stdout
        return {"commit": commit, "dirty": bool(status.strip()), "status": status.splitlines()}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "status": None}


def _collect_run_provenance(args: argparse.Namespace) -> Dict[str, Any]:
    worker = _native_worker_path(args.native_worker)
    native_build = _native_request({"op": "info"}, str(worker))
    library_paths = native_build.get("library_paths", [])
    if not isinstance(library_paths, list):
        raise RuntimeError("Native worker info has invalid library_paths")
    native_libraries = []
    for entry in library_paths:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("component"), str) or not entry["component"]
            or not isinstance(entry.get("path"), str) or not entry["path"]
            or not Path(entry["path"]).is_absolute()
        ):
            raise RuntimeError(f"Native worker reported an invalid library path: {entry!r}")
        try:
            digest = _sha256_file(entry["path"])
        except OSError as exc:
            raise RuntimeError(
                f"Unable to fingerprint loaded native library {entry['component']}: {entry['path']}"
            ) from exc
        native_libraries.append({**entry, "sha256": digest})
    provenance = {
        "baseline_kind": "llama.cpp-cpp",
        "native_worker": str(worker),
        "native_worker_sha256": _sha256_file(str(worker)),
        "asi_runtime_path": str(Path(args.lib).expanduser().resolve()),
        "asi_runtime_sha256": _sha256_file(str(Path(args.lib).expanduser().resolve())),
        "native_build": native_build,
        "native_libraries": native_libraries,
        "upstream_manifest_verified": False,
        "source_git": _source_provenance(),
        "runner": "native-cpp-both-engines",
        "tokenizer": "llama.cpp-cpp:add_bos=false,special=true",
        "cpu_execution_env": {
            name: os.environ[name]
            for name in (
                "OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES",
                "GOMP_CPU_AFFINITY", "LD_LIBRARY_PATH",
            )
            if name in os.environ
        },
    }
    manifest = worker.parent.parent / "native_build_manifest.json"
    if manifest.exists():
        try:
            manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
            manifest_digest = _sha256_file(str(manifest))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Unable to fingerprint native build manifest: {manifest}") from exc
        if (
            not isinstance(manifest_data, dict)
            or not isinstance(manifest_data.get("llama_cpp"), dict)
            or manifest_data["llama_cpp"].get("clean") is not True
            or manifest_data["llama_cpp"].get("revision") != native_build.get("upstream_commit")
            or not isinstance(manifest_data.get("artifacts"), list)
        ):
            raise RuntimeError("Native build manifest does not match the reported clean upstream revision")
        expected_hashes = {}
        for entry in manifest_data["artifacts"]:
            if (
                not isinstance(entry, dict) or not isinstance(entry.get("relative_path"), str)
                or not isinstance(entry.get("sha256"), str)
            ):
                raise RuntimeError("Native build manifest has an invalid artifact")
            artifact_path = (manifest.parent / entry["relative_path"]).resolve()
            expected_hashes[str(artifact_path)] = entry["sha256"]
        required_components = {"native_bench", "llama", "ggml_base", "ggml_backend", "ggml_cpu"}
        if native_build.get("ggml_blas"):
            required_components.update({"ggml_blas", "blas_vendor"})
        if not required_components.issubset({entry["component"] for entry in native_libraries}):
            raise RuntimeError("Native worker did not identify all libraries required to verify the upstream build")
        actual_artifacts = [{"path": str(worker), "sha256": provenance["native_worker_sha256"]}, *native_libraries]
        for entry in actual_artifacts:
            if expected_hashes.get(str(Path(entry["path"]).resolve())) != entry["sha256"]:
                raise RuntimeError(
                    f"Loaded native artifact does not match the build manifest: {entry['path']}; "
                    "rebuild the native benchmark and check LD_LIBRARY_PATH"
                )
        provenance["native_build_manifest"] = {
            "path": str(manifest), "sha256": manifest_digest, "data": manifest_data,
        }
        provenance["upstream_manifest_verified"] = True
    return provenance


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_threads_list(threads_list_arg: Optional[str], default_threads: int) -> List[int]:
    """Parse comma-separated --threads-list or fall back to [default_threads]."""
    if not threads_list_arg:
        if default_threads < 1:
            raise ValueError(f"--n-threads must be >= 1, got {default_threads}")
        return [default_threads]
    out: List[int] = []
    for raw in threads_list_arg.split(","):
        s = raw.strip()
        if not s:
            continue
        t = int(s)
        if t < 1:
            raise ValueError(f"Invalid thread count in --threads-list: {t}")
        if t not in out:
            out.append(t)
    if not out:
        raise ValueError("--threads-list cannot be empty")
    return out


def _format_steal_tag(run: Dict[str, Any]) -> str:
    steal = int(run.get("steal_jiffies", 0))
    if steal > 0:
        return f" [steal={steal}, nivcsw={int(run.get('ru_nivcsw', 0))}]"
    return ""


def _run_benchmark_for_threads(
    args: argparse.Namespace,
    n_threads: int,
    toks: Dict[str, List[int]],
    tokens_json: str,
    asi_sha256: str,
    gguf_sha256: str,
) -> Dict[str, Any]:
    """Run warmup + N interleaved trials for a single thread count and return export payload."""
    started_at_utc = _utc_now()
    passport = _collect_hardware_passport(n_threads)
    lila_asi_env = _collect_lila_asi_env()
    print("\n=== Strict Apples-to-Apples Benchmark: Native ASI vs llama.cpp C++ ===")
    _print_hardware_passport(passport, lila_asi_env)
    print(f"ASI model   : {args.asi}")
    print(f"ASI sha256  : {asi_sha256}")
    print(f"GGUF model  : {args.gguf}")
    print(f"GGUF sha256 : {gguf_sha256}")
    print(
        f"Settings    : n_ctx={args.n_ctx}, n_threads={n_threads}, "
        f"n_threads_batch={n_threads}, n_batch={args.n_batch}, "
        f"use_mmap=True, llama_flash_attn={args.llama_flash_attn}, temp=0.0 (greedy), n_gen={args.n_gen}, "
        f"N={args.n}, prepopulate={args.prepopulate}"
    )
    print(
        f"Token counts: T1={len(toks['t1'])} toks, T2_delta={len(toks['t2'])} toks, "
        f"Long={len(toks['long'])} toks (identical int IDs fed to both)"
    )

    # 1 warmup trial per engine (discarded) to page-cache weights
    print("\n[Warmup] Running 1 discarded warmup trial per engine...")
    w_asi = _run_worker_subprocess(
        "asi", args.asi, args.gguf, args.lib, tokens_json,
        args.n_ctx, n_threads, args.n_batch, args.n_gen,
        prepopulate=args.prepopulate,
        native_worker=args.native_worker, llama_flash_attn=args.llama_flash_attn,
    )
    w_llama = _run_worker_subprocess(
        "llama", args.asi, args.gguf, args.lib, tokens_json,
        args.n_ctx, n_threads, args.n_batch, args.n_gen,
        prepopulate=args.prepopulate,
        native_worker=args.native_worker, llama_flash_attn=args.llama_flash_attn,
        llama_options=getattr(args, "llama_options", None),
    )
    print(
        f"[KV/Prefix Reuse Verified] "
        f"ASI T2 evaluated={w_asi['t2_eval_tokens']} toks (pos_before={w_asi['t2_pos_before']}), "
        f"llama.cpp T2 evaluated={w_llama['t2_eval_tokens']} toks (n_tokens_before={w_llama['t2_pos_before']})"
    )

    asi_runs: List[Dict] = []
    llama_runs: List[Dict] = []
    pair_orders: List[List[str]] = []
    print(f"\n[Trials] Running {args.n} interleaved pairs with alternating engine order (n_threads={n_threads})...")
    for idx in range(1, args.n + 1):
        order = ["asi", "llama"] if idx % 2 else ["llama", "asi"]
        pair_orders.append(order)
        pair = {}
        for engine in order:
            pair[engine] = _run_worker_subprocess(
                engine, args.asi, args.gguf, args.lib, tokens_json,
                args.n_ctx, n_threads, args.n_batch, args.n_gen,
                prepopulate=args.prepopulate,
                native_worker=args.native_worker, llama_flash_attn=args.llama_flash_attn,
                llama_options=getattr(args, "llama_options", None),
            )
        r_asi, r_llama = pair["asi"], pair["llama"]
        asi_runs.append(r_asi)
        llama_runs.append(r_llama)
        asi_steal = _format_steal_tag(r_asi)
        llama_steal = _format_steal_tag(r_llama)
        print(
            f"  pair {idx:2d}/{args.n}: "
            f"ASI(load={r_asi['load_s']:.3f}s[open={r_asi['load_open_s']:.3f}s], "
            f"t1_ttft={r_asi['t1_ttft']:.3f}s, t1_dec={r_asi['t1_dec']:.2f}, "
            f"t2_ttft={r_asi['t2_ttft']:.3f}s, t2_dec={r_asi['t2_dec']:.2f}, "
            f"long={r_asi['long_prefill_tps']:.2f}, rss={r_asi['rss_mb']:.1f}MB, "
            f"hwm={r_asi['vm_hwm_mb']:.1f}MB){asi_steal} | "
            f"llama(load={r_llama['load_s']:.3f}s[open={r_llama['load_open_s']:.3f}s], "
            f"t1_ttft={r_llama['t1_ttft']:.3f}s, t1_dec={r_llama['t1_dec']:.2f}, "
            f"t2_ttft={r_llama['t2_ttft']:.3f}s, t2_dec={r_llama['t2_dec']:.2f}, "
            f"long={r_llama['long_prefill_tps']:.2f}, rss={r_llama['rss_mb']:.1f}MB, "
            f"hwm={r_llama['vm_hwm_mb']:.1f}MB){llama_steal}"
        )

    metrics = [
        ("t1_ttft", "s", "lower", True),
        ("t1_dec", "tok/s", "higher", True),
        ("t2_ttft", "s", "lower", True),
        ("t2_dec", "tok/s", "higher", True),
        ("long_prefill_tps", "tok/s", "higher", True),
        ("rss_mb", "MiB", "lower", True),
        ("vm_hwm_mb", "MiB", "lower", False),
        ("load_s", "s", "lower", False),
        ("load_open_s", "s", "lower", False),
    ]

    summary_export, overall_verdict, claim_verdict, telemetry = _summarize_and_print(
        asi_runs,
        llama_runs,
        metrics,
        cpu_label=str(passport.get("cpu_model", "unknown CPU")),
        n_threads=n_threads,
    )

    return {
        "config": {
            "asi_path": args.asi,
            "asi_sha256": asi_sha256,
            "gguf_path": args.gguf,
            "gguf_sha256": gguf_sha256,
            "lib_path": args.lib,
            "n_ctx": args.n_ctx,
            "n_threads": n_threads,
            "n_threads_batch": n_threads,
            "n_batch": args.n_batch,
            "n_gen": args.n_gen,
            "n_pairs": args.n,
            "prepopulate": args.prepopulate,
            "llama_flash_attn": args.llama_flash_attn,
            "llama_native_options": getattr(args, "llama_options", None),
            "use_mmap": True,
            "n_gpu_layers": 0,
            "sampling": "greedy",
            "decode_steps_per_turn": args.n_gen,
            "generated_tokens_per_turn": args.n_gen + 1,
            "trial_order": "alternating:asi,llama;llama,asi",
            "started_at_utc": started_at_utc,
            "completed_at_utc": _utc_now(),
            "tokens_sha256": hashlib.sha256(tokens_json.encode("utf-8")).hexdigest(),
            "token_counts": {
                "t1": len(toks["t1"]),
                "t2": len(toks["t2"]),
                "long": len(toks["long"]),
            },
            "hardware_passport": passport,
            "lila_asi_env": lila_asi_env,
            **args.run_provenance,
        },
        "pairs": [
            {"pair": i + 1, "order": pair_orders[i], "asi": a, "llama": l}
            for i, (a, l) in enumerate(zip(asi_runs, llama_runs))
        ],
        "telemetry": telemetry,
        "summary": summary_export,
        "claim_verdict": claim_verdict,
        "overall_primary_bar": overall_verdict,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Strict apples-to-apples ASI vs llama.cpp benchmark")
    parser.add_argument("--n", type=int, default=15, help="Number of interleaved trial pairs (default: 15)")
    parser.add_argument("--asi", default=DEFAULT_ASI_PATH)
    parser.add_argument("--gguf", default=DEFAULT_GGUF_PATH)
    parser.add_argument("--lib", default=DEFAULT_LIB_PATH)
    parser.add_argument(
        "--native-worker",
        default=None,
        help="Path to the native C++ benchmark worker (no Python inference fallback)",
    )
    parser.add_argument(
        "--llama-flash-attn", choices=("off", "on", "auto"), default="off",
        help="Upstream llama.cpp flash attention; recorded separately from ASI settings (default: off)",
    )
    parser.add_argument("--llama-config", help="JSON with tuned native C++ CPU/lookup options; models and workloads cannot be overridden")
    parser.add_argument("--n-ctx", type=int, default=N_CTX)
    parser.add_argument("--n-threads", type=int, default=N_THREADS)
    parser.add_argument(
        "--threads-list",
        default=None,
        help="Optional comma-separated thread counts to sweep (e.g. '1,2'); overrides --n-threads",
    )
    parser.add_argument("--n-batch", type=int, default=N_BATCH)
    parser.add_argument("--n-gen", type=int, default=N_GEN)
    parser.add_argument(
        "--prepopulate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Advise MADV_WILLNEED and touch model file pages right after open so load_s includes weight residency (default: True; pass --no-prepopulate for lazy load only)",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Export raw per-pair numbers and summary statistics to JSON at PATH",
    )
    parser.add_argument("--worker", choices=["asi", "llama"], default=None, help=argparse.SUPPRESS)
    parser.add_argument("--tokens-json", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.llama_options = _load_llama_config(args.llama_config)
    selected_cpp = json.loads(Path(args.llama_config).read_text()) if args.llama_config else {}
    args.native_worker = args.native_worker or os.environ.get("LILA_NATIVE_BENCH_WORKER") or selected_cpp.get("native_worker") or DEFAULT_NATIVE_WORKER
    if args.llama_options:
        args.llama_flash_attn = args.llama_options.get("flash_attn", args.llama_flash_attn)

    for option in ("n", "n_ctx", "n_batch", "n_gen"):
        if getattr(args, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be >= 1")
    threads_list = _parse_threads_list(args.threads_list, args.n_threads)
    if selected_cpp.get("exact_reference_ids") is False:
        print("C++ output identity FAILED; timings do not establish matched quality", file=sys.stderr)
    if selected_cpp.get("native_worker_sha256") and _sha256_file(args.native_worker) != selected_cpp["native_worker_sha256"]:
        raise RuntimeError("Selected C++ worker changed after tuning")
    if selected_cpp.get("native_build_manifest_sha256"):
        manifest = Path(args.native_worker).resolve().parent.parent / "native_build_manifest.json"
        if not manifest.is_file() or _sha256_file(str(manifest)) != selected_cpp["native_build_manifest_sha256"]:
            raise RuntimeError("Selected C++ build changed after tuning")
    if selected_cpp.get("gguf_sha256") and _sha256_file(args.gguf) != selected_cpp["gguf_sha256"]:
        raise RuntimeError("Selected C++ control was tuned on different weights")
    cpu_environment = selected_cpp.get("environment", {})
    if not isinstance(cpu_environment, dict) or any(not isinstance(key, str) or not isinstance(value, str)
                                                   for key, value in cpu_environment.items()):
        raise ValueError("Native CPU environment must map strings to strings")
    permitted_environment = {"OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "OMP_WAIT_POLICY", "GOMP_CPU_AFFINITY",
                             "GOMP_SPINCOUNT", "OPENBLAS_NUM_THREADS", "OPENBLAS_MAIN_FREE", "LD_LIBRARY_PATH"}
    if set(cpu_environment) - permitted_environment:
        raise ValueError("Selected C++ environment contains fields unrelated to native CPU execution")
    os.environ.update(cpu_environment)
    if args.worker is not None:
        if args.tokens_json is None:
            parser.error("--worker requires --tokens-json")
        res = _run_worker_subprocess(
            args.worker, args.asi, args.gguf, args.lib, args.tokens_json,
            args.n_ctx, args.n_threads, args.n_batch, args.n_gen,
            prepopulate=args.prepopulate,
            native_worker=args.native_worker, llama_flash_attn=args.llama_flash_attn,
            llama_options=args.llama_options,
        )
        print(json.dumps(res))
        return 0

    args.run_provenance = _collect_run_provenance(args)
    if args.llama_config:
        args.run_provenance["llama_config_file"] = {
            "path": str(Path(args.llama_config).resolve()), "sha256": _sha256_file(args.llama_config),
            "data": selected_cpp,
        }
    asi_sha256 = _sha256_file(args.asi)
    gguf_sha256 = _sha256_file(args.gguf)
    toks = _tokenize_once(args.gguf, args.native_worker)
    tokens_json = json.dumps(toks)

    runs_by_threads: Dict[str, Dict[str, Any]] = {}
    for t in threads_list:
        payload = _run_benchmark_for_threads(args, t, toks, tokens_json, asi_sha256, gguf_sha256)
        runs_by_threads[str(t)] = payload

        if args.json_out and len(threads_list) > 1:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            suffix = out_path.suffix or ".json"
            per_t_path = out_path.with_name(f"{out_path.stem}_t{t}{suffix}")
            per_t_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"Exported thread={t} JSON results to: {per_t_path}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if len(threads_list) == 1:
            single_payload = runs_by_threads[str(threads_list[0])]
            out_path.write_text(json.dumps(single_payload, indent=2) + "\n", encoding="utf-8")
            print(f"Exported JSON results to: {out_path}")
        else:
            agg_payload = {
                "config": {
                    "asi_path": args.asi,
                    "asi_sha256": asi_sha256,
                    "gguf_path": args.gguf,
                    "gguf_sha256": gguf_sha256,
                    "lib_path": args.lib,
                    "n_ctx": args.n_ctx,
                    "threads_list": threads_list,
                    "n_batch": args.n_batch,
                    "n_gen": args.n_gen,
                    "n_pairs": args.n,
                    "prepopulate": args.prepopulate,
                    "llama_flash_attn": args.llama_flash_attn,
                    "trial_order": "alternating:asi,llama;llama,asi",
                    "started_at_utc": runs_by_threads[str(threads_list[0])]["config"]["started_at_utc"],
                    "completed_at_utc": runs_by_threads[str(threads_list[-1])]["config"]["completed_at_utc"],
                    "tokens_sha256": hashlib.sha256(tokens_json.encode("utf-8")).hexdigest(),
                    "hardware_passport": runs_by_threads[str(threads_list[0])]["config"]["hardware_passport"],
                    "lila_asi_env": runs_by_threads[str(threads_list[0])]["config"]["lila_asi_env"],
                    **args.run_provenance,
                },
                "runs": runs_by_threads,
            }
            out_path.write_text(json.dumps(agg_payload, indent=2) + "\n", encoding="utf-8")
            print(f"Exported combined multi-thread JSON results to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
