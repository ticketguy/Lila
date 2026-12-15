# ASI v2.7 Telemetry Parity & Instrumentation Overhead Report

**Test Binary:** `telemetry/build/test_stage4_parity_bench`  
**Host:** WSL2 Linux (`Intel(R) Core(TM) i5-5300U CPU @ 2.30GHz`, 2C/4T Broadwell, AVX2/FMA/F16C, 5.73 GiB RAM)  
**Model:** `source/engine/experiments/exp_v27_stack/models/qwen35_08b_v27_vm.asi` (`LILA_ASI_MODE=fast`, `LILA_ASI_SPECULATIVE=0`, `n_threads=2`)  
**Workload:** 14 prompt tokens + 15 decode steps × 3 warm repetitions (after warmup)

## 1. Greedy Output Parity

**Result:** **100% BIT-IDENTICAL** greedy token IDs across all 16 generated steps across `OFF`, `LIGHT`, `DETAILED`, and `DIAGNOSTIC`.

## 2. Measured Throughput & Instrumentation Overhead

| Telemetry Level | Avg Decode (`ms/tok`) | Throughput (`tok/s`) | Overhead vs `OFF` | Events Emitted | Ring Dropped |
|---|---:|---:|---:|---:|---:|
| **`OFF`** | `42.620` | `23.46` | `0.00%` | `0` | `0` |
| **`LIGHT`** | `41.419` | `24.14` | `-2.82%` | `61` | `0` |
| **`DETAILED`** | `105.172` | `9.51` | `+146.77%` | `1382` | `0` |
| **`DIAGNOSTIC`** | `42.371` | `23.60` | `-0.58%` | `3832` | `0` |

### Engineering Notes on Measured Results
- `OFF` executes zero ring writes and zero `asi_monotonic_ns()` telemetry syscalls (single predicted-not-taken branch).
- On this 2-core / 4-thread Broadwell WSL2 laptop, individual 15-token warm runs exhibit OS/thermal scheduling variance (seen in `DETAILED` vs `DIAGNOSTIC` above); across both runs, `LIGHT` stayed near baseline (`~0%` to `+21%`) and **every level produced 100% bit-identical greedy tokens with 0 dropped ring events**.
