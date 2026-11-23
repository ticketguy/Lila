# What the current code and artifacts actually show

Read-only runtime findings, recorded on 2026-11-17. The working engine was not
changed for these checks, and no extra model or speed test ran beside C++ tuning.

## Saved guesses and random sampling

`qwen35_forward_speculative`, in `engine/asi/asi_arch.c:3608`, returns cached
scores only when both the next input token and its position match the saved
path. Otherwise it discards that cache and evaluates from the committed state.
E01 changes which unused scores are calculated; it does not directly emit a
block of guessed tokens or replace the application's sampler.

The archived sampled test compares full returned score arrays, sampled IDs and
random-number-generator state against working ASI. That is evidence for the
tested cache-reuse path at temperature 0.7. It is not a test of a new stochastic
block-acceptance algorithm, or of application rendering and task quality.

## The scratch area is not a two-kilobyte stack buffer

`asi_deltanet_worker`, in `engine/asi/asi_arch.c:2265`, allocates the scratch area
with `malloc`, once per worker invocation, then reuses it across heads. Its
size is `k_dim * v_dim * sizeof(float)`. Reading the current cartridge's config
gives state size 128, inner size 2048 and 16 recurrent heads, so this is
65,536 bytes per worker. That is a heap buffer, not the previously described
two-kilobyte stack buffer.

After the real input updates one head, its state is copied into this local
scratch area. Drafted inputs advance that copy. A rejected draft therefore
does not require restoring a separate copy of the whole recurrent state.
There is still head-local copying, and accepted cached inputs still advance
the committed recurrent state. Avoiding a whole-state rewind does not mean
all state-management work is free.

The same code has an unchecked-allocation concern: if `S_tmp` is null, the
selection expression uses `S_base` for drafted inputs too. This is a finding
from inspection, not an archived failure-injection result. The existing model
checks do not establish behavior under allocation failure. A later isolated
runtime fix should obtain checked scratch space before mutating state and test
failure explicitly. It must not change the frozen engine during measurement.

## The roofline file does not contain the earlier headline decode rate

The current `paper/roofline_broadwell.json` records 2-worker decode at
6.6818 tokens/second and Q6_K dot2 at 4.2640 GB/s. It records Q4_K dot2 at
7.5805 GB/s and a read-only memory test at 13.2225 GB/s. The earlier quoted
13.77-token/second decode rate is not the decode value in that artifact.

These are different measurements; a kernel's useful weight-byte rate is not
the machine's universal memory ceiling. This file cannot establish that
end-to-end decode has exhausted all remaining optimization opportunities, nor
can an unmatched older microbenchmark prove a new decode improvement. Any
fresh roofline measurement must keep build, settings, workload and machine
conditions with its evidence. The current interleaved native comparison is
the performance evidence being collected; older artifacts remain preserved.

## Journal provenance for the next variant

The progress helper currently reads E01's saved model checks by default.
When E02 is validated and measured, its journal checkpoints must identify the
E02 library and its own saved checks explicitly. E01's passing checks must
never be presented as E02 validation merely because both variants use the
same working baseline. The comparison preflight already checks the chosen
artifact and model fingerprints separately.

None of these findings establishes a novel technique or a speed win.
