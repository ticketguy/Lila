# ASI research journal

## Running summary — 2026-11-17

The active experiment is **exact early cancellation of wasted speculative
vocabulary calculations**. It targets generation speed, supports the model's
whole vocabulary and needs no training. Its correctness checks against frozen
working ASI have passed on the tested paths. Its speed benefit and novelty have
not been established. Production ASI remains unchanged.

The current stage is selecting a strong native upstream llama.cpp control,
including training-free lookup decoding, before a fresh N≥15 interleaved
comparison. Persistent prompt state and loading tool schemas on demand remain
separate roadmap items. See [the live checkpoint summary](ASI_RESEARCH_STATUS.md)
and [the full roadmap](ROADMAP.md).

The journal records decisions and explanations. Native trial JSON is saved
atomically after each measurement. Milestone snapshots under `research/` retain
raw evidence and hashes outside ignored build directories. Failed and unfinished
runs are evidence; they are not silently replaced with successful claims.

## Research rules

1. Start from measured working ASI and preserve its library/source fingerprints.
2. Explore the bottleneck and relevant code, then check possible prior art.
3. Build isolated candidates and any necessary reusable libraries.
4. Verify outputs and state behavior before interpreting performance.
5. Fix the strongest measured C++ controls before final N≥15 interleaving.
6. Keep working ASI when a candidate regresses or lacks evidence of improvement.
7. Record the problem, inspiration, code discovery, implementation, tests,
   measurements, limitations and next decision at each stage and unexpected
   failure. Update the short summary alongside the journal.

The host wall clock has moved backward during trials. Performance durations use
native `std::chrono::steady_clock`; wall-minus-monotonic drift is retained.
Host UTC timestamps identify checkpoints but do not establish an independent
second-day reproduction.

## Checkpoint 1 — preserved starting state

**Problem and inspiration.** The user's goal is substantially faster generation
without reducing language coverage or allowing a new system to perform worse
than working ASI. Earlier speculative prototypes spent too much work verifying
guesses that were rejected. The review also showed that comparisons with small
sample counts or the Python llama.cpp wrapper did not establish a strong win.

**Starting measurement.** The previous native C++ default N=15 capture is retained
at [the historical baseline](baselines/broadwell_native_cpp_default_n15_2026-11-16.json).
It reported median T1 decode 10.602/11.624 tok/s and T2 decode 10.336/11.203
for ASI/C++. Lookup and flash attention were disabled. Its G1 result was
`DOES_NOT_BEAT`; it is a historical starting point, not the requested best control.
The interrupted four-way capture remains in the experimental build directory
and is explicitly superseded rather than treated as a completed N=15 run.

**Preservation.** Branch `test`, source HEAD
`bf85dbec492d59bb2a80c4a53e5116b358d566bb`, with existing unrelated worktree edits.
The following fingerprints were rechecked on 2026-11-17:

| Working file | SHA-256 |
| --- | --- |
| `engine/asi/liblila_asi.so` | `c3a468f080cbf6c594e46fa46edef09dc6578f900753ed70b2a627eb4e7e0c3d` |
| `engine/asi/asi_arch.c` | `995717e12932f968d35e9c80bb8091bf0408fa1aac301d6287f98a4b254eb728` |
| `engine/runtime/q4k.h` | `b077c81c4337472eb7c1a7dd4e83aedf9389ec29d8a2f1ea1c88146b990f4578` |

The frozen comparison library is
`engine/experiments/spec_verify/build/liblila_asi_working.so`. No candidate has
been installed over production ASI.

## Checkpoint 2 — experiment E01: stop useless future head calculations

**Code discovery.** Working ASI's speculative path evaluates several guessed
positions together. `matmul_batch_q8k_split_pool` streams the large vocabulary
head while `qwen35_forward_speculative` later accepts only the matching prefix.
Once the target proves a guess at position j wrong, positions after j cannot
contribute to the committed answer. Computing their remaining vocabulary rows
is unnecessary.

**Hypothesis.** Detect that contradiction while vocabulary rows are being scored,
and cancel only later positions. This may reduce speculative arithmetic without
changing the target vocabulary, weights, sampling logits or accepted answer.
It does not remove model-body work or the mandatory full head read for the live
anchor position. It is a smaller step toward the decode goal, not evidence for
150 tok/s.

**Implementation.** The isolated builder writes a patched architecture copy and
links it against a new reusable C verifier library. Source and build details:

- [Public verifier API](../engine/experiments/spec_verify/include/lila_spec_verify.h)
- [Exact streaming verifier](../engine/experiments/spec_verify/src/q6_head_verify_internal.h)
- [Atomic cancellation rule](../engine/experiments/spec_verify/src/spec_verify_internal.h)
- [Isolated builder](../engine/experiments/spec_verify/build_candidate.py)
- [Experiment design and commands](../engine/experiments/spec_verify/README.md)

The verifier first scores each proposed token with the same Q6_K/Q8_K arithmetic
used by the full head. A higher-scoring vocabulary row proves a mismatch; an
equal score with a lower token ID also proves a mismatch under ASI's argmax tie
rule. The shared atomic frontier can only shrink. Every position up to and
including the contradiction remains fully scored. Allocation failure,
nonfinite certificate scores or unsupported SIMD retain the original full path.

Built artifacts include `liblila_spec_verify.a`, `liblila_spec_verify.so` and
`liblila_asi_candidate.so`. The candidate library SHA-256 is
`170ad85b59d44c6561988ed9f96bd21d9a17922fbe10231e57a0e50156f106d3`.
The manifest records compiler commands, source hashes and working fingerprints.

**Validation evidence.** The retained `model_parity.json` records 398,801,920
logits compared bit-exactly with frozen ASI, across 1 and 2 threads. Cases cover
English, French, Spanish, Yoruba, Arabic, Chinese, code, both strict prompts,
a temperature-0.7 trajectory, forced cache divergence and prefix restoration.
Both runs have `passed=true`; all cases have `bit_exact=true` and restored-prefix
parity. This establishes parity on those tested paths, not FP16 dataset quality,
novelty or speed.

The compiled C test defines 756 Q6/Q8 streaming cases plus frontier, tie,
nonfinite and concurrency checks. The handoff reported sanitizer success; the
manifest confirms sanitizer compilation. A fresh execution log will be archived
when it can run without overlapping performance measurements. The existing
`stack_qx may be used uninitialized` build warning is documented, not hidden.

**Prior-art check.** Prompt lookup, multi-position verification and vocabulary
optimization are established. FR-Spec restricts the draft vocabulary while
keeping full target verification; claiming it inherently corrupts target output
would be incorrect. EVICT profiles/prunes draft trees before target verification.
This candidate instead cancels later target-head work after an exact target
contradiction, after the model body has run. That distinction is a hypothesis
for further prior-art review, not a novelty verdict. See the
[scoped source review and its limits](../engine/experiments/spec_verify/PRIOR_ART.md).

**Decision.** Retain E01 as an isolated candidate. Do not promote it without the
fresh performance comparison and the user's nonregression bar.

## Checkpoint 3 — engineering the stronger C++ control

**Why this work is necessary.** The user explicitly requires llama.cpp's best
native C++ configuration, including its own speculation. A weak control could
make E01 appear successful without improving working ASI.

**Build and libraries.** Upstream source is pinned to
`d998c676ff463b1b8ad94ad7c0b905e281422fad`, selected from upstream HEAD on
2026-11-16, and verified clean. Release builds retain native CPU instructions
and repacking. A second build enables OpenBLAS 0.3.34, built locally from the
official source archive with its checksum recorded. The runtime backend and
actual vendor-library hashes are checked, not merely the CMake flags.

[The native benchmark library](../engine/bench/native_bench.cpp) performs
tokenization, generation, timing and state reuse in C++ for both engines.
Python schedules separate workers and computes statistics; timed inference
does not use `llama-cpp-python`. The native protocol records real settings,
generated IDs, checkpoint/snapshot rollback counters, backend sampling usage,
memory and binary/model provenance.

Lookup uses upstream `common_speculative_*` APIs: `ngram-simple`, `ngram-map-k`,
`ngram-map-k4v`, `ngram-mod`, `ngram-cache` and ordered combinations. The search
also measures threads, batch threads, physical batch sizes, flash attention,
backend greedy sampling, repacking, OpenBLAS threads, polling and CPU placement.
Lookup gets its own thread-layout refinement. Separate controls are retained for
decode, lookup, prefill, total duration and exact-output decode when available.

**Scope limits.** The target GGUF contains 320 tensors and no MTP/draft-head
metadata or tensors. No compatible external trained draft has been supplied.
“Best” means fastest confirmed setting in this finite CPU-only search on this
target and workload; it does not establish a global optimum.

## Checkpoint 4 — investigate failed native lookup identity

**Failure.** A short native lookup check changed a near-tied token at output
index 15: sequential ID 82 versus lookup ID 9372. Teacher-forced full-logit
diagnosis found differences larger than the declared debug limits of max
absolute 0.005 and relative L2 0.0001. Snapshot and checkpoint policies failed
those limits. These are failed checks, not a quality pass.

**Initial suspicion and falsification.** Upstream repacking switches from GEMV
to GEMM above three activation rows, so shorter verification was tested. The
discrepancy remained with at most two drafts. It also remained with repacking
disabled. A first packing probe used the wrong bsums layout and was marked
`invalid_probe`; the corrected probe found zero bsums failures in 100 cases.
No upstream packing defect is claimed from that invalid probe.

**Discovery.** Intermediate tracing shows the first three recurrent layers agree
exactly at the first affected position. The first difference is in layer-3
attention accumulation, about 2.3841858e-7. At layer 18, FFN inputs differ by at
most 7.1525574e-7; invoking upstream Q8_K quantization on those captured vectors
changes one integer activation from 10 to 9. The following FFN projection
differs by about 9.31e-5, then later layers amplify it into the observed logit
difference. This explains that first position; it does not certify every later
state transition or sampling configuration.

**Engineering correction.** Our checkpoint bridge initially replayed accepted
inputs without logits and committed the old correction. Reading upstream's
speculative example and server showed that they restore and reverify the
accepted prefix plus correction before committing outputs. The bridge now
follows that policy. Replayed work is timed and counted; uncommitted diagnostic
sample rows are overwritten. The native diagnostic still fails identity/debug
limits after the correction; the correction is not presented as fixing all
numerical differences.

The original upstream speculative example is also compiled without edits for
independent behavior checks. Its output/stderr are retained; its timings are not
substituted for the monotonic worker. Source links and detailed local evidence
are in [the lookup diagnosis record](../engine/bench/LOOKUP_VALIDATION.md).

**Decision.** Keep fast upstream settings in the speed search, with failed output
identity visible. Do not handicap C++ by excluding a faster normal upstream
path, and do not relabel it equal quality. Matching weights and timing alone
cannot establish a matched-quality speed win. ASI candidate/working parity is
a separate mandatory check. The latest native infrastructure suite passed
50 focused tests.

## Checkpoint 5 — final measurement remains pending

The core-layout screening stage has completed; feature/lookup screening and
confirmation are running. Small-N screening is exploratory. No new N≥15 best-C++
comparison has finished, no speed win is claimed and no ASI default has changed.

The planned final comparison rotates working ASI, E01, working ASI with
speculation disabled and the selected upstream controls. It uses N=15,
32 additional greedy decode evaluations per turn, identical token IDs and
context, with separate warmups and no removal of slow samples. It records all
raw blocks and checks candidate/working generated IDs. A failure or an
inconclusive gain retains working ASI.

Further quality curves, ordinary-text/multilingual performance breadth,
additional models/chips, outside reproduction, prompt ordering and lazy tool
loading remain open. These are not implied complete by a benchmark-library
build or a correctness check.

## Subsequent interval checkpoints

Entries below are appended with evidence snapshots as stages finish or important
failures occur. The companion summary is refreshed at each checkpoint.

### 2026-11-17T00:39:45.177873+00:00 — initial_research_record

Recorded the chosen experiment, its inspiration and implementation, preserved baseline hashes, completed model parity, disproved numerical-debug hypotheses and corrected checkpoint policy. C++ core screening is complete; feature and lookup tuning continue before the final comparison.

- tuning: `{"completed_stages": ["cores"], "confirmation_measurements": 0, "failed_configurations": 0, "output_identity_failures": 0, "screened_configurations": 25, "status": "running"}`

[Evidence snapshot and SHA-256 records](research/2026-11-17/checkpoint_001_initial_research_record/metadata.json).
