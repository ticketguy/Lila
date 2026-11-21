# E02: check rival tokens before the big dictionary scan

This is a prepared second experiment. It has not yet been built, run or adopted.
The current C++ tuning and E01 comparison must finish before CPU-heavy checks.

E01 stops later dictionary calculations when a real score proves an earlier
guess wrong. This variant tries to find that proof earlier. It checks whether
one guessed token scores above another guessed token at the same position.
These are exact target-model scores. A rival that outranks a guess is a valid
reason to discard later positions, even if that rival is not the final winner.

All live positions still scan the whole dictionary to choose the real answer.
The rival tokens come from the draft itself, rather than a language shortlist.
No trained head, changed weights or confidence threshold is introduced.

The prepared probes share each distinct guessed token's weight row across
the predicting vectors. Their diagonal scores also supply the original guess
scores, so those scores are not calculated twice. Repeated token IDs share one
row read. The diagnostic log distinguishes all pre-scores from the additional
cross-position scores, as well as the later streamed dictionary work.

The variant also uses a fixed one-position scoring path when a proof has
already left only the live answer. The stop boundary cannot move forward,
so that range needs no repeated checks of the shared stop boundary.

A single CPU worker can receive the whole dictionary as one large range.
The prepared refinement checks for the final one-position state every 128 rows
within that range, then uses the fixed path for its remaining rows. Several
workers retain the same rule. No worker can reactivate a discarded position.

While several positions remain, the prepared scan also stops checking the
already-proved rejection position again. Only an earlier contradiction can
reduce the remaining work further. The live output at that rejection position
still receives every vocabulary score for the real replacement token.

The extra probes cost work too. They may be unhelpful when guesses are correct
or when draft tokens are poor rivals. That cost must appear in measured times;
the diagnostic log counts the extra scores separately. Work saved is not a
speed result.

## Build and check when the performance machine is free

```bash
python3 engine/experiments/spec_verify_probes/build_candidate.py --sanitize
engine/experiments/spec_verify_probes/build/test_spec_verify
python3 -u engine/experiments/spec_verify/validate_model.py \
  --build-dir engine/experiments/spec_verify_probes/build --threads 1,2 --n-gen 64
```

The builder reuses E01's isolated architecture patch and verifier API. It
generates a separate architecture and test source, and extends the original
matrix/state checks with 511/512/513-row ranges to exercise the 128-row transition
and odd endpoints (1,080 matrix combinations). E01's files and production ASI
remain unchanged. Actual pass/fail evidence will be recorded after execution.

Nine additional prepared cases deliberately repeat candidate IDs, including
exact tied scores with lower-ID rivals. They compare retained outputs with the
original full head and exercise invalid candidate IDs and the full-head
fallback. These tests have not yet run.

Use the existing comparison runner for a fresh N>=15 capture against preserved
working ASI and the same fixed strongest C++ controls. Keep the previous working
system if this variant is slower or lacks reliable evidence.

## Inspiration and novelty limit

The clue is that E01 already knows the draft token IDs and their exact scores.
Those same rows can serve as cheap rejection witnesses at other positions.
The monotone stop rule also makes a fixed final path possible.

Early rejection, batched verification and eliminating dead work are established
principles. The proposed contribution is a specific way to use them inside the
quantized CPU vocabulary calculation. Its novelty and usefulness are unproved;
see [E01's prior-work review](../spec_verify/PRIOR_ART.md) and the newer primary
sources recorded in the [research journal](../../../paper/ASI_RESEARCH_JOURNAL.md).
