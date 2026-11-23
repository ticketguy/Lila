# Native lookup validation on the Broadwell target

The sequential-output identity check failed. It remains a failed identity check;
the numerical-debug thresholds have not been widened. Faster upstream settings
are retained as performance controls, with output identity reported separately.
Timing a control does not establish equal quality or an exact speculative result.

## Target and evidence

The target is the existing Qwen3.5-0.8B-heretic Q4_K_M GGUF, with upstream
llama.cpp pinned at `d998c676ff463b1b8ad94ad7c0b905e281422fad`. Upstream sources
are unmodified. Diagnosis uses full-vocabulary FP32 logits from this quantized
target; it is not an FP16 perplexity or task-quality evaluation.

Ignored local evidence under `engine/bench/build/` includes:

- `lookup_roundoff_diagnosis.json`: teacher-forced sequential versus lookup
  traces, with both recurrent snapshots and checkpoint restoration.
- `lookup_max2_diagnosis.json`: shortening verification did not remove the
  discrepancy, so a four-row repacked GEMM alone did not explain it.
- `lookup_no_repack_diagnosis.json`: disabling repacking still produced logit
  differences. It did not prove a repacking defect.
- `lookup_full_tensor_diagnosis.json` and
  `lookup_full_tensor_comparison.json`: intermediate operation traces at input
  position 67, with matching teacher-forced prefixes. Duplicate tensor names
  are paired by occurrence; masked future KV columns are excluded.
- `lookup_quantization_amplification.json`: an independent invocation of the
  upstream `quantize_row_q8_K` on the captured layer-18 FFN inputs.
- `lookup_checkpoint_reverify_diagnosis.json`: the diagnosis repeated after
  correcting the bridge's checkpoint acceptance policy.

The first 15 output distributions in the initial short trace are bit-exact.
At output index 15, the sequential target's top tokens have a margin of only
0.011234. Lookup changes its top token from ID 82 to ID 9372, while the largest
logit difference at that position is 0.389537. This is larger than the declared
debug limits: max absolute difference 0.005 and relative L2 0.0001.

## Localization

The first three recurrent layers agree exactly at the first affected input
position. The first traced difference is in layer-3 attention accumulation
(`kqv-3`): max absolute difference 2.3841858e-7. Later attention reductions also
differ slightly. At layer 18, FFN inputs differ by at most 7.1525574e-7, but the
upstream Q8_K quantizer rounds one integer activation differently, from 10 to 9.
The layer-18 FFN projection then differs by about 9.31e-5. Differences grow
through subsequent projections to the observed logit discrepancy.

This provides a concrete numerical-amplification explanation for the first
affected position. It does not prove that every lookup configuration, later
state restoration, model, language or sampling policy is correct. The original
incorrect-layout Q8 packing probe is retained as `status=invalid_probe`; only
the corrected probe can be interpreted, and it found no bsums failures in its
100 randomized cases. No upstream packing bug is claimed.

## Checkpoint policy correction

The bridge originally restored recurrent state on a miss, replayed accepted
inputs without logits and committed the previously sampled correction. The
upstream speculative example and server instead restore the checkpoint and
reverify accepted tokens plus the correction before committing outputs. The
bridge now follows that policy. Diagnostic traces overwrite uncommitted sample
rows during replay; replay work remains included in performance timings and
counters.

The original upstream example is built as
`build/bin/lila-upstream-speculative-simple` without source edits. Its captured
output and stderr are independent behavior evidence. Its timings are not
substituted for the worker's monotonic-clock measurements.

Relevant pinned source:

- [Server checkpoint acceptance](https://github.com/ggml-org/llama.cpp/blob/d998c676ff463b1b8ad94ad7c0b905e281422fad/tools/server/server-context.cpp#L4880)
- [Original speculative example](https://github.com/ggml-org/llama.cpp/blob/d998c676ff463b1b8ad94ad7c0b905e281422fad/examples/speculative-simple/speculative-simple.cpp)
- [CPU recurrent operation](https://github.com/ggml-org/llama.cpp/blob/d998c676ff463b1b8ad94ad7c0b905e281422fad/ggml/src/ggml-cpu/ops.cpp#L11050)
- [Q8_K block layout](https://github.com/ggml-org/llama.cpp/blob/d998c676ff463b1b8ad94ad7c0b905e281422fad/ggml/src/ggml-common.h#L370)

Production ASI sources and its working shared library remain unchanged. ASI
candidate parity, upstream output identity, performance significance and novelty
are distinct checks. Passing one cannot be used as evidence that the others pass.
