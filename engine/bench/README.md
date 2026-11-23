# Native C++ benchmark

The strict performance harness compares the working ASI C runtime with upstream
llama.cpp directly. Tokenization, model evaluation and greedy generation run in
C++; Python's standard library schedules isolated workers and computes statistics.
The performance path has no `llama-cpp-python` dependency or fallback.

The worker currently targets Linux: memory telemetry uses `/proc`, and the ASI
library loader uses `dlopen`. The build supports x86_64 and ARM64 Linux; only
x86_64 has been built and executed in this workspace. ARM64 hardware validation
remains pending.

The llama.cpp source revision is fixed in [llama_cpp.lock.json](llama_cpp.lock.json).
It was selected from upstream HEAD on 2026-11-16. Updating the pin creates a new
baseline and requires new measurements; previous JSON results remain historical.
The build refuses modified or mismatched upstream checkouts.

## Build

On a Linux CPU machine with Git, CMake, a C/C++ compiler and OpenMP available:

```bash
python3 engine/bench/build_native.py --fetch --jobs 2
```

To use an already downloaded, clean checkout at the pinned revision:

```bash
python3 engine/bench/build_native.py --source /path/to/llama.cpp --jobs 2
```

The helper never resets supplied source checkouts. With `--fetch`, it fetches the
exact commit into a new directory under `engine/bench/build/source/llama.cpp`.
Fetches use temporary staging; only a complete, verified checkout is published,
so a failed download can be retried. When `--source` is omitted, an existing
checkout recorded in `CMakeCache.txt` is reused and revalidated. This allows
`make -C engine bench-strict` to run offline after a build using `--source`.
Source and build outputs are ignored by Git. All builds use Release optimization,
native CPU instructions and upstream CPU repacking. GPU backends are off;
an optional workspace-local OpenBLAS build supports prefill tuning.

Produced files:

- `engine/bench/build/bin/lila-bench-worker`: native tokenizer and trial runner.
- `engine/bench/build/lib/liblila_native_bench.so`: reusable native benchmark library.
- `engine/bench/build/bin/llama-bench`: upstream's original benchmark executable.
- `engine/bench/build/bin/lila-upstream-speculative-simple`: the original upstream
  speculative example, compiled without edits for independent behavior checks.
- `engine/bench/build/lib/`: upstream llama/ggml shared libraries.
- `engine/bench/build/native_build_manifest.json`: source revision, compiler,
  build options and hashes of binaries, libraries and benchmark sources.

The ASI library is loaded from the existing `--lib` path. Building this worker
does not rebuild or replace ASI. On a fresh checkout, first build ASI with
`make -C engine liblila-asi` and provide a converted `.asi` cartridge.

Equivalent Makefile entry points:

```bash
make -C engine native-bench
make -C engine native-bench NATIVE_BENCH_ARGS="--source /path/to/llama.cpp --jobs 2"
```

## Run

For a short integration check:

```bash
python3 engine/tests/bench_strict_bar.py --n 1 --n-gen 4 --json-out /tmp/asi_cpp_smoke.json
```

For a baseline capture:

```bash
python3 engine/tests/bench_strict_bar.py \
  --asi /path/to/model.asi --gguf /path/to/model.gguf \
  --lib engine/asi/liblila_asi.so \
  --n 15 --n-gen 32 --threads-list 1,2 \
  --json-out /tmp/asi_cpp_baseline.json
```

Both engines receive the same integer token IDs from upstream's tokenizer.
The timed native loops preserve Turn-1 prefill, Turn-2 state reuse and the long
prefill workload. Each turn measures the first token separately, then `n_gen`
additional decode evaluations; generated ID arrays therefore contain `n_gen + 1`
tokens. This is the existing harness's metric convention.

The default `--llama-flash-attn off` matches the current ASI comparison settings.
Runs with `on` or `auto` must be reported separately; the setting is captured in
JSON. The worker uses upstream's greedy sampler in a sampler chain that reuses
its candidate buffer. Lookup speculation is configurable with `--llama-config`.
`llama-bench` is also built for independent upstream measurements;
its prompt/generation metrics are distinct from the strict harness's Turn-1 and
Turn-2 measurements.

To relocate the build, pass `--build-dir PATH` to the helper and
`--native-worker PATH/bin/lila-bench-worker` to the harness, or set
`LILA_NATIVE_BENCH_WORKER`. Missing workers fail with a build instruction instead
of selecting a Python baseline.

## Protocol and provenance

The worker reads one JSON request from standard input and writes one JSON object
to standard output. Diagnostics go to standard error. Supported operations are:

- `info`: upstream revision, compiler/build settings and CPU backend information.
- `tokenize`: GGUF vocabulary-only tokenization, without BOS insertion and with
  special tokens enabled.
- `trial`: native ASI or llama.cpp evaluation of identical supplied token arrays.
- `diagnose`: full-logit and optional intermediate-tensor tracing on teacher-forced
  native C++ prefixes. Results are explicitly excluded from performance statistics.

The shared library exports the C ABI declared in [native_bench.h](native_bench.h):

- `lila_bench_abi_version()` returns the current ABI version, `1`.
- `lila_bench_execute(request_json, &response_json, error, error_capacity)`
  accepts a null-terminated UTF-8 JSON request. It returns `0` on success and
  allocates a null-terminated response owned by the library. On failure it
  returns `-1`, sets the response pointer to `NULL`, and writes a bounded
  diagnostic when an error buffer is supplied. C++ exceptions never cross the ABI.
- `lila_bench_free_string(response_json)` releases a successful response; callers
  must use this function rather than their own allocator. Passing `NULL` is safe.

Requests need remain valid only for the duration of the call. Each trial owns
and closes its model/context. Callers must serialize measurements to avoid CPU
contention and overlapping backend initialization.

The exported benchmark JSON keeps the existing `pairs`, `summary` and telemetry
layout, while identifying the baseline as `llama.cpp-cpp` and recording worker,
ASI runtime and model hashes, source state, settings and UTC run timestamps.
The loaded llama/ggml libraries and worker must match the build manifest before
the upstream revision is marked verified. Loader overrides or changed binaries
fail before timing starts. Custom workers without a manifest record the loaded
hashes but leave `upstream_manifest_verified` false. ASI library paths are resolved
before loading so the recorded hash identifies the file actually requested.
Legacy JSON without that provenance does not become native C++ evidence merely
because the harness was upgraded.

The Colab notebook builds this worker before performance measurements and does
not use its former Python performance fallback. The separate legacy G0
correctness-reference script still requires `llama-cpp-python`; that dependency
does not participate in timed native benchmark workers.

## Prior art checked in the pinned source

The pinned upstream already declares Qwen3.5 recurrent rollback support in
[llama-arch.cpp](https://github.com/ggml-org/llama.cpp/blob/d998c676ff463b1b8ad94ad7c0b905e281422fad/src/llama-arch.cpp#L1440).
Its recurrent memory stores rollback snapshots in tensors with
`mem_size * (1 + n_rs_seq)` rows and selects a saved position for a partial rewind;
see [llama-memory-recurrent.cpp](https://github.com/ggml-org/llama.cpp/blob/d998c676ff463b1b8ad94ad7c0b905e281422fad/src/llama-memory-recurrent.cpp#L102).
It also supplies several training-free n-gram draft modes, documented in
[speculative.md](https://github.com/ggml-org/llama.cpp/blob/d998c676ff463b1b8ad94ad7c0b905e281422fad/docs/speculative.md#L177).

ASI's deferred recurrent-state commits may retain different data and incur
different costs. That is a comparison to measure, not an established novelty
claim. The current worker sets upstream `n_rs_seq=0` and leaves upstream lookup
decoding disabled by default. The historical starting baseline therefore cannot
establish a speculative speedup over upstream's tuned lookup configuration.
Lookup-enabled controls use the upstream common speculative APIs and either
recurrent snapshots (`n_rs_seq=n_max`) or partial checkpoint/replay rollback.

## Select the native C++ controls

Build the optional BLAS variant with the official OpenBLAS v0.3.34 source archive:

```bash
python3 engine/bench/build_openblas.py --archive /path/to/openblas-v0.3.34.tar.gz
python3 engine/bench/build_native.py --source /path/to/llama.cpp \
  --build-dir engine/bench/build/blas --openblas-prefix engine/bench/build/deps/openblas
```

The dependency installs inside the workspace. Its archive and library hashes
are recorded; the harness also verifies the BLAS backend and vendor library
actually loaded by the worker. The Haswell AVX2 target suits this Broadwell
machine; use `--target` for other CPUs.

Validate native lookup/rollback output before tuning:

```bash
python3 -u engine/bench/validate_lookup.py --quick \
  --json-out engine/bench/build/lookup_validation_quick.json
python3 -u engine/bench/validate_lookup.py \
  --json-out engine/bench/build/lookup_validation.json
```

The worker supports upstream `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`,
`ngram-mod`, `ngram-cache`, and ordered combinations. It records drafted,
accepted and rolled-back tokens and backend-sampling calls. These validation
captures check greedy output and state reuse; they do not make speed claims.

Run the staged search serially on an otherwise idle machine:

```bash
python3 -u engine/bench/tune_native.py \
  --native-worker engine/bench/build/bin/lila-bench-worker \
  --native-worker engine/bench/build/blas/bin/lila-bench-worker \
  --json-out engine/bench/build/tuning/search.json \
  --selection-dir engine/bench/build/tuning/selected
```

The search screens CPU thread counts, batch threads, flash attention, backend
greedy sampling, repacking, OpenBLAS threads, polling, placement and batch sizes. It then tests all five
lookup modes, combinations and refinements of the leading modes. Finalists get
a separate warmup and repeated confirmation. Output identity against each
finalist's own nonspeculative target is checked and reported separately. A
failure stays a failure; it is not relabeled a quality pass. Faster upstream
settings remain speed controls so numerical differences cannot handicap the
baseline. These timings do not establish a matched-quality win. All measurements and failed
configurations remain recorded. `--resume` verifies unchanged builds, weights
and workloads before continuing an interrupted search.

`best_decode.json`, `best_lookup.json`, `best_prefill.json` and `best_total.json`
fix separate speed controls; `best_exact_decode.json` also preserves the fastest
finalist with exact generated IDs when one exists. "Best" means fastest confirmed measurement in this finite
search on this hardware/workload. It does not assert a global optimum or include
an external trained draft model. The current 320-tensor Qwen3.5 GGUF has no MTP
metadata or draft-head tensors. A trained-draft comparison would require a
compatible draft and additional measurements.

Small-N tuning is exploratory. Use the selected configuration for a **fresh**
N>=15 interleaved capture; do not select settings using the final test results:

```bash
python3 -u engine/tests/bench_strict_bar.py \
  --llama-config engine/bench/build/tuning/selected/best_decode.json \
  --n 15 --n-gen 32 --json-out /tmp/asi_best_cpp_n15.json
```

Selected files also identify their native worker and CPU environment. Context,
target weights, F16 cache types and token IDs remain fixed. Tuned thread counts
and implementation settings are recorded per engine and may differ from ASI's
working defaults. For a multi-control candidate comparison, use
[compare_native.py](../experiments/compare_native.py) and include the strongest
lookup-enabled/prefill controls when they differ from the decode winner.

The first [native starting capture](../../paper/baselines/README.md) records the
new comparison and a clock diagnostic. The pinned original `llama-bench` uses
`high_resolution_clock`, which aliases the non-monotonic system clock on this
GCC build. A backward wall-clock adjustment inflated a rate in a diagnostic
rerun, so those original-tool rates are excluded from claims. The strict native
worker uses `steady_clock` for elapsed time.
