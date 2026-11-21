# ASI and Lila: handoff to the next agent

Written on 2026-11-17. This note describes the work and the user's instructions.
It is a starting point; read the live evidence to check what has finished since
this note was written. The host calendar clock has moved during testing.

## What the user wants

Make Lila respond sooner and generate much faster on a small CPU, toward
150 tokens/second, while preserving answer quality and every language.
The user particularly wants novel experiments: a useful new technique, with
its novelty checked against real prior work and its benefit measured honestly.

The required working pattern is:

1. Capture the working system before changing it.
2. Understand the problem, examine the code and check existing research.
3. Build an isolated experiment, including new libraries when useful.
4. Check correctness, then compare working ASI, the experiment and the
   strongest tested original C++ llama.cpp configuration.
5. Keep working ASI if the experiment regresses or the evidence is inconclusive;
   record the failure and try another approach.
6. Keep an ongoing journal in plain English, with the engineering reasoning,
   inspiration, findings, raw evidence and decisions.

The user explicitly rejected a Python-wrapper baseline and a C++ baseline
with its own speculative/lookup decoding disabled. The benchmark must give
C++ its strong settings. Use N>=15 interleaved final runs, preserve every
sample, and separate exploratory results from final evidence. Do not promise
150 tokens/second from a small optimization. Do not call an idea novel merely
because it has been implemented here.

The work is authorized, including implementation and necessary libraries.
The earlier request to only review was followed by repeated instructions to
begin implementation. No new agent or remote publication has been requested
by this handoff question.

## Read these first

- [Research status](ASI_RESEARCH_STATUS.md): last written checkpoint.
- [Plain-English journal](ASI_RESEARCH_JOURNAL.md): what inspired the work,
  what was built and what the results do and do not mean.
- [Live continuation details](research/continuation_state.json): commands,
  current evidence paths and recovery details.
- [Roadmap](ROADMAP.md): the larger review fixes, models, hardware, quality
  and outside-reproduction goals.
- [Starting native baseline](baselines/README.md): the completed earlier
  N=15 run and its limits.

Then inspect the actual running capture:

`engine/experiments/spec_verify/build/selected_cpp_e01_n15_2026-11-17.json`

Its log is the same filename stem with `.run.log`. At the last inspection it
was **running, with 5 of 15 complete rounds**. This is a snapshot of progress,
not a completed result. The running job continues in the background.

## Current experiment: stop work on guesses already ruled out

ASI guesses several tokens, then the real model checks them. An early wrong
guess makes later guesses on that path unusable. The original code still
calculated all their dictionary scores.

E01 pre-scores the guesses using the real target model's arithmetic. While
checking the dictionary, an actual token scoring above a guess proves that
guess wrong. A tied score with a lower token ID can also prove rejection.
CPU workers then stop scoring later, discarded positions. Every output used
to decide the real answer still receives a full dictionary scan.

This keeps all languages and needs no training or changed weights. It saves
unused score calculations; the model's layers and at least one full dictionary
read still run. It is not a claim of 150 tokens/second.

The implementation is in `engine/experiments/spec_verify/`:

- `README.md`: build, validation and comparison procedure.
- `build_candidate.py`: creates separate candidate and frozen working libraries.
- `include/lila_spec_verify.h` and `src/`: reusable C rejection helper and
  the Q6_K/Q8_K scoring integration.
- `PRIOR_ART.md`: primary sources, overlap and unverified novelty.
- `RUNTIME_REVIEW.md`: checked explanations and remaining code concerns.

Completed E01 evidence:

- Saved model checks compared **398,801,920 returned scores** against working
  ASI, bit for bit, on the recorded language, sampling and state-restore cases,
  with one and two CPU workers.
- These cases avoided **23.37% of dictionary-score calculations inside guess
  batches**. That does **not** mean generation was 23.37% faster.
- A fresh execution of the saved sanitizer test and eight evidence-check
  tests passed before the final comparison started.
- Final speed and adoption results remain pending. Early rounds were mixed;
  C++ was faster in generation in the first complete round. Do not extrapolate
  a final win or loss from that round.

E02 is prepared in `engine/experiments/spec_verify_probes/`. It probes exact
scores for rival guessed tokens earlier, shares repeated rows, switches to
the fixed one-position calculation once only the live answer remains, and
stops repeatedly checking an already-proved rejection boundary. Tests include
1,080 matrix combinations and nine deliberate repeated-token/tie/fallback
cases. **E02 has not been built, executed, validated or timed.** Preserve E01
and working ASI while evaluating it. E02 journal evidence must refer to E02's
own saved model checks, not reuse E01's passing stamp.

## Native C++ comparison is implemented and the settings search is complete

`engine/tests/bench_strict_bar.py` now uses native C++ workers for both engines;
Python schedules runs and calculates statistics. Original upstream sources
remain unchanged. Build recipes and reusable native benchmark libraries are in
`engine/bench/`; the upstream revision is pinned in `llama_cpp.lock.json`.

The settings search tested **153 configurations**, then collected **36 repeat
measurements for 12 finalists**. It includes upstream lookup methods, weight
repacking, threads, attention, batches, affinity and an OpenBLAS build.

The fixed selections are in `engine/bench/build/tuning/selected/`:

- Best generation/lookup: the OpenBLAS build, two generation workers and four
  prompt workers, pinned cores, `ngram-mod`, maximum draft length 32 and
  checkpoint rollback.
- Best prompt-reading/total-time control: the standard build with four workers.
- `best_decode`, `best_lookup` and `best_exact_decode` select the same profile;
  `best_prefill` and `best_total` select the same second profile.

The selected controls passed their recorded short generated-token checks.
That is not full FP16/task-quality validation. Earlier failed lookup checks
remain recorded. The finite search establishes strongest tested settings on
this model and laptop, not a universal optimum or an external trained drafter.

The live 15-round comparison has five profiles: working ASI, E01, working ASI
with speculation off, the selected generation C++ control and the selected
prompt-reading C++ control. It rotates order and preserves slow samples.

**Do not start another tuning or timing run, a model test or a compiler build
alongside this active capture.** First check the live JSON/log. The local
shell sandbox may hide host processes, so an empty sandbox `ps` is not evidence
that the existing job stopped. Session ID 7776 belongs to the current task;
another task should rely on saved files and verify process state as needed.

The comparison driver is `engine/experiments/finish_spec_verify.py`, followed
by `compare_native.py`. It has already started; do not launch a duplicate.
Read the full `comparisons`, `claim_verdicts` and `adoption_gate` after completion.
Do not loosen the declared checks to make an experiment pass. A pass against
working ASI alone does not establish a win against the strongest C++ control.

Native timing uses `steady_clock`. The original `llama-bench` diagnostic exposed
host wall-clock adjustments; affected rates cannot support performance claims.

## Latest user request: show the answer as the model generates it

The user asked: "can't it stream the model's response, as it is coming;
doesn't have to wait for all to finish." Treat this as the requested next
application improvement. It is compatible with the ASI research work.

Investigation has begun; **no response-streaming implementation has been
written yet**. Existing unrelated voice/UI edits are already in the working
tree and must be preserved.

What the code shows:

- `src/core/lilacore.py`, `_generate_gguf` near line 814, already requests
  `stream=True`, but collects chunks and returns the joined complete answer.
  `think` then runs tool cycles, cleans/redacts text and logs the final result.
- `src/daemon/service.py`, `process_interaction` near line 356, serializes model
  use with `_interaction_lock`. `_chat_payload` near line 666 and `/chat` near
  line 1235 return a completed JSON response.
- The daemon already has `/events/stream` for activity/task events. That does
  not currently deliver incremental answer text.
- `windows/Lila.Desktop.Core/Api/LilaApiClient.cs`, `SendTextAsync`, reads a
  complete `ChatResult`. `HttpCompletionOption.ResponseHeadersRead` alone
  cannot make a completed-JSON endpoint stream the answer.
- `windows/Lila.Desktop/MainForm.cs`, `SendTextAsync` near line 2702, appends
  Lila's bubble after awaiting the result. `AppendConversation` near line 2871
  and `BubbleLayout` support the existing message layout.

Implement a backward-compatible text stream through core, daemon and desktop,
with a final authoritative result. Display answer text during generation;
preserve the completed JSON path and tool execution/approval checks. Keep
reasoning, tool-call and memory markup out of answer previews, including tags
split across chunks. Preserve existing credential redaction even when a
quoted sensitive value arrives in several chunks. Tool-result follow-up
generations need a clear preview reset/finalization rule.

Cancellation/disconnection, serialized model use, final tool evidence and
request authentication must still work. Do not execute a partial tool call.
Keep request streams separate so replies from different requests cannot mix.

All-language streaming also needs checking: `AsiBpeTokenizer.decode` currently
uses `errors="replace"`, and `_stream_tokens` decodes individual tokens. A
UTF-8 character can span token boundaries. Use an incremental byte decoder
and test split characters. These are code findings, not executed reproductions
yet. Relevant notes are in `engine/experiments/tool_prefix/APP_PATH_REVIEW.md`.

Prove real streaming with mock integration tests: receive a visible fragment
while the fake model is deliberately blocked before its final fragment.
Test split hidden tags, Unicode, error/cancellation and final-result behavior.
Do not run real model tests or Windows compiler builds beside the active
speed capture. Windows .NET 10 is installed under
`/mnt/c/Program Files/dotnet`; no Linux `dotnet` command was found.

Streaming reduces the wait to see text; it does not increase model tokens per
second. It is established engineering, not a novel algorithm claim.

## Other findings and open work

- Prompt order is only part of the cache fix: the adapter keys the whole first
  system message. Save the actual unchanging token prefix and its recurrent
  state separately. See `engine/experiments/tool_prefix/REVIEW.md`.
- The older 1.4-second `/chat` timing started after boot and prefix warmup;
  it is not a measured empty-cache cold startup.
- The old `FP32-Ref` retains compressed weights. It is not an original-FP16
  model-quality evaluation.
- The current roofline artifact does not contain the quoted 13.77-token/sec
  decode value. Do not infer an end-to-end gain from unmatched old measurements.
- The recurrent scratch area is a 65,536-byte heap buffer per worker, not the
  previously described two-kilobyte stack buffer. An unchecked-allocation
  concern needs an isolated failure test and fix after timing.
- Wider non-repetitive-text and sampled application benchmarks, original-FP16
  perplexity/KL/task metrics, more models/chips and independent reproduction
  remain open. The broad roadmap is not complete.

## Protect the existing workspace

Workspace: `/home/ticket/workspaces/lila/source`. Working source commit:
`bf85dbec492d59bb2a80c4a53e5116b358d566bb`, with many uncommitted changes.

The frozen engine fingerprints are recorded in the candidate manifest and
continuation evidence. `engine/asi/liblila_asi.so`, `engine/asi/asi_arch.c` and
`engine/runtime/q4k.h` still match the protected starting versions. Experiments
have not replaced the production library.

Much new research/harness code is untracked, and raw build evidence is ignored
by Git. A Git clone alone will not contain the whole current state. Preserve
unrelated documentation, voice, daemon and Windows changes. Do not reset the
working tree or claim a new push has occurred.
