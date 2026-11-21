# Native C++ starting baseline

Captured on 2026-11-16 from the unchanged ASI runtime at
`bf85dbec492d59bb2a80c4a53e5116b358d566bb`. The native upstream source is pinned to
`d998c676ff463b1b8ad94ad7c0b905e281422fad`, with CPU-native optimization and CPU
repacking enabled. Both engines' timed evaluation and greedy sampling loops run
in C++; Python orchestrates processes and calculates statistics.

The [raw N=15 capture](broadwell_native_cpp_default_n15_2026-11-16.json) used a
Broadwell i5-5300U under WSL, two threads, context 2048, batch 512, flash attention
off, page population, and 32 additional decode steps after each turn's first
token. Each engine had one discarded warmup. Engine order alternated between
pairs. The prompt token counts were 53, 27 and 939, shared between engines.

| Metric | ASI median | Native llama.cpp median | Existing G1 policy |
| --- | ---: | ---: | --- |
| Turn 1 start | 1.103 s | 1.315 s | PARITY |
| Turn 1 decode | 10.602 tok/s | 11.624 tok/s | LOSS |
| Turn 2 start | 0.593 s | 0.697 s | WIN |
| Turn 2 decode | 10.336 tok/s | 11.203 tok/s | LOSS |
| Long prefill | 42.403 tok/s | 44.283 tok/s | LOSS |
| RSS | 606.371 MiB | 881.484 MiB | STRONG WIN |
| Load including page population | 0.061 s | 1.070 s | STRONG WIN (secondary) |

The overall strict primary bar is **FAIL**, and the existing G1 verdict is
**DOES_NOT_BEAT**. ASI used 31.2% less RSS and had a 15.0% lower median Turn 2
start time. The throughput policy losses do not establish statistically slower
decode or prefill: their two-sided Mann–Whitney p-values were 0.836, 0.135 and
0.159 respectively. The timing ranges were broad, and no samples were removed.
Reported steal and major faults were zero; that does not rule out host activity
or frequency changes. This is one capture, not an independent-day reproduction.

The [audit](native_baseline_audit_2026-11-16.json) verifies that the ASI library,
ASI architecture code, Q4/Q6 kernel header, models and loaded native libraries
remained unchanged through the capture. The native libraries match the build
manifest. Each engine's generated token arrays were identical across all 15
fresh workers at this thread count. This is not a fresh full G0 quality gate.

## Integration checks and clock diagnostic

The 39 focused infrastructure tests passed. The
[small real-model validation](native_model_validation_2026-11-16.json) compared
six generated ASI token IDs with direct calls to the existing ASI C ABI, retained
Turn 2 state in both engines, and imported no Python llama binding. The
[N=1 full-workload smoke](native_integration_smoke_2026-11-16.json) is integration
evidence only.

The [original llama-bench smoke](original_llama_bench_smoke_2026-11-16.json)
completed, but its throughput values are excluded from performance claims.
Its timer uses `std::chrono::high_resolution_clock`, which is the non-monotonic
system clock on this GCC/libstdc++ build; see
[the pinned source](https://github.com/ggml-org/llama.cpp/blob/d998c676ff463b1b8ad94ad7c0b905e281422fad/tools/llama-bench/llama-bench.cpp#L40).
The [clock diagnostic rerun](original_llama_bench_clock_audit_2026-11-16.json)
observed a 1.831-second backward wall-clock adjustment while the tool ran,
inflating one of its rates. The strict native worker uses
`std::chrono::steady_clock`, so its durations do not use that wall clock.

## Reproduce and compare candidates

From the repository root, build and run:

```bash
python3 engine/bench/build_native.py --fetch --jobs 2
python3 -u engine/tests/bench_strict_bar.py \
  --asi /path/to/model.asi --gguf /path/to/the/same/model.gguf \
  --lib engine/asi/liblila_asi.so \
  --n 15 --n-gen 32 --n-threads 2 \
  --json-out /tmp/asi_native_cpp_baseline.json
```

Select an isolated candidate ASI library with `--lib`, retain the baseline's
library and model fingerprints, and save each capture under a new name. A new
algorithm needs comparison with the working ASI configuration as well as the
native upstream control before adoption.

This capture leaves upstream lookup decoding disabled. It does not establish
speculation's effectiveness or novelty, or performance against upstream's best
lookup configuration. Flash-attention tuning, a default-versus-nospec ablation,
sampling quality, other models/chips and independent reproduction remain open.
Earlier Python-wrapper captures remain historical evidence and are not inputs
to this native starting baseline.
