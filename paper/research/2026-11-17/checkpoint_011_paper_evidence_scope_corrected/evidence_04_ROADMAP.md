# ASI Roadmap: Fix List and the 8/10 Goal

Initial notes: 2026-11-16. The items below come from two outside reviews pasted by the user. Their quoted numbers were initially unverified; completed work is recorded separately below.

Progress: the strict performance harness now uses native C++ loops for both ASI and upstream llama.cpp, with a pinned clean upstream build and checked library fingerprints. The unchanged working ASI was captured in a fresh N=15 comparison; its current native-baseline verdict is DOES_NOT_BEAT. See [the capture, validation and limits](baselines/README.md). The original llama-bench diagnostic also exposed a backward wall-clock adjustment; its affected rates are excluded from claims. This establishes the starting baseline, not a new ASI algorithm or a completed novelty claim.

## Part A: Fix list from the v2.3 review

### A1. Claims to correct or tighten
- [ ] Speculation results are N=3. Minimum Mann-Whitney p is about 0.1, so the +27% to +40% figures are anecdotes. Re-run at N>=15 before any speculation claim goes in the paper.
- [ ] `v2.3_nospec` tied or beat `v2.3_spec` on t2_dec, rag_edit and tool_json. Default-on speculation is not justified yet. Decide the default after the N>=15 run.
- [ ] Speculation was judged on repetition-heavy prompts (RAG quoting, tool JSON, multilingual). Add non-repetitive general text.
- [ ] Compare against llama.cpp with its own lookup decoding.
- [ ] Greedy verification is exact only at temperature 0. Define and test the sampling case if Lila samples.
- [ ] Do not claim "+33% decode" from the roofline (10.38 to 13.77 tok/s). The N=15 strict run was already about 13.8 tok/s before v2.3. Find out why the roofline "before" differed.
- [ ] Trial 11 "beating llama.cpp across the board" was too strong (small N). Only the memory and load claims held with confidence. Reword in the paper.
- [ ] Check which input `claim_check` consumed for "BEATS". It read `results_broadwell_n15.json`, which predates v2.3. Re-run on a fresh v2.3 N>=15 interleaved capture.
- [ ] Stamp commit hash and timestamp into `correctness_broadwell_n64.json` so identical numbers (0.047385, 316/320) are provably from a fresh run.

### A2. Prompt order in Lila (prefix cache)
- [ ] Lila builds the system prompt as personality, rules, memory excerpt, tool schemas. A memory change invalidates the cached tool-schema prefix. Reorder to static first (personality, rules, tools), then dynamic (memory, time).
- [ ] Test that a stale snapshot can never load.
- [ ] Measure the cache-miss path (reported at about 18 s).

Code review found another requirement: the ASI adapter currently compares and
keys the whole first system message. Moving memory below the tools alone still
changes that key. The cache must separately save an actual unchanged token
prefix, with its recurrent state captured at that prefix. See the
[recorded review and experiment outline](../engine/experiments/tool_prefix/REVIEW.md).

### A3. Still open from the review
- [ ] Second-machine rerun on the v2.3 build.
- [ ] AVX-512, VNNI and NEON hardware checks.
- [ ] The slow-mode dips on Colab.
- [ ] N=15 interleaved: v2.3 default, v2.3 nospec and native C++ llama.cpp, with original `llama-bench` measurements reported separately. The default ASI/native-C++ starting capture is complete; nospec and tuned/lookup controls remain open. New performance work uses C++ as requested; Python-wrapper captures remain historical.

### A4. Earlier statement to revalidate against native C++
"ASI v2.3 shows a faster median Turn 2 start, faster prefill, decode at parity to slightly ahead, roughly 36% less memory, and a daemon cold start of about 1.4 s with the prefix cache, on a 2-core Broadwell."

This statement predates the native migration. The new capture supports lower RSS and a faster median Turn 2 start, but does not support an overall BEATS claim or a prefill/decode lead against the new C++ control. The daemon result was not rerun in this benchmark-infrastructure task.

## Part B: Goal, 8/10 in AI

### B1. Generality (largest gap)
- [ ] Models: pass the same strict bar on 3 architectures and sizes: the hybrid DeltaNet model, a dense model (Llama or Qwen3), and one 3-8B model. The dense handlers in `asi_arch.c` are still NULL.
- [ ] Hardware: AVX2, AVX-512/VNNI, ARM64 NEON/DotProd, ideally Apple Silicon.
- [ ] Baseline: latest llama.cpp C++ at best settings, including its repacking and lookup decoding, not the Python wrapper.

### B2. A technique others would adopt
Candidates (none has an established novelty claim):
- [ ] Zero-rewind speculation for recurrent-state models (avoids copying the 19 MB DeltaNet state on a miss).
- [ ] L2-resident DeltaNet prefill (heads outside, tokens inside) plus one-time weight unpack tiling.
- [ ] Prefix snapshots for recurrent state with safe cache keys.
For each: prior-art search, ablations at N>=15, a gain that holds across models and chips.

Initial source checks find existing recurrent rollback in llama.cpp, modular
prompt caching and several adaptive verification methods. The active experiment
stops later dictionary calculations after a real score proves an earlier guess
wrong. That narrower difference still needs a stronger novelty check and
measured benefit. See the [plain-English journal](ASI_RESEARCH_JOURNAL.md) and
[prior-work review](../engine/experiments/spec_verify/PRIOR_ART.md).

### B3. Break the decode wall
- [ ] Target: at least 1.5x faster decode on ordinary non-repetitive text, at matched quality, against llama.cpp's best configuration.
- [ ] Levers: fewer bytes per token (cheaper lm_head, sub-4-bit weights), or speculation that is accepted on general text. Decode is already near the bandwidth limit (about 7.2 GB/s used vs 7.4-7.6 GB/s kernel ceiling), so more kernel work will give little.

### B4. Quality evidence
- [ ] Perplexity and KL divergence against FP16 on standard datasets.
- [ ] A few task benchmarks.
- [ ] A speed-versus-quality curve where ASI wins at equal quality.

The existing `FP32-Ref` audit uses the same compressed ASI weights with FP32
activation arithmetic. It does not load the original FP16 model. It helps check
runtime arithmetic; the original-model quality comparison above remains open.

The old 1.4-second `/chat` timer starts after Lila boots and warms its prefix.
That supports a ready-service reply time, rather than a cold-start time with no
saved state. Fresh measurements must include boot and cache-miss evaluation.

### B5. Independent validation
- [ ] Someone outside the project reproduces the numbers with one command.
- [ ] Upstream contribution to llama.cpp, or an arXiv report with open code and data.
- [ ] Weeks of real Lila use on the ASI backend.

### Milestones
- About 5/10: strict bar passes on 3+ hardware tiers, honest quality metrics, C++ baseline.
- About 6-7/10: add one technique with ablations that holds across two models.
- About 8/10: all of the above, plus decode beyond the bandwidth wall on general text, plus independent reproduction or upstream adoption.
