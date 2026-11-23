# ASI research journal

## Where we are

We are trying to make ASI generate text faster while keeping the working
system's answers and support for different languages. The long-term target is
150 tokens per second. A token can be a word or part of a word.

The current experiment saves calculations spent on guesses that will be thrown
away. It has passed the completed checks against working ASI. We do not yet know
whether it is faster, or whether this exact idea is new enough to count as a
research contribution. Your working ASI is still preserved.

We are now finding llama.cpp's strongest C++ settings, including its own
guess-ahead feature. After that, we will compare three things fairly: working
ASI, our experiment and the strongest C++ control. We will also measure working
ASI with guessing switched off.

[The short progress summary](ASI_RESEARCH_STATUS.md) shows the latest stage.
[The roadmap](ROADMAP.md) keeps the wider goals. The more technical notes and
raw evidence are saved separately, so this journal can stay readable.

## How we will work

- Record how the working system performs before replacing anything.
- Understand the problem, read the code and check what other researchers have
  already tried.
- Build each experiment separately, with new libraries where useful.
- Check that its answers remain correct, then measure its speed.
- Compare against working ASI and properly tuned native C++ llama.cpp.
- Keep the working system if the experiment is slower or the evidence is weak.
- Write down the clues, changes, tests, failures and decisions at each stage.

The raw benchmark files save every completed measurement. This journal explains
what the measurements mean. We keep both good and bad results.

## Record 1 — the starting point

**What inspired the work.** You proposed generating several tokens together so
the CPU could reuse weights it had already read. The earlier prototype showed
that guessing ahead can waste time when the guesses are wrong. The review also
showed that we needed a much stronger C++ comparison before claiming a win.

**What the existing measurements showed.** An earlier 15-run native comparison
measured about 10.6 tokens per second for working ASI and 11.6 for C++ on Turn 1.
On Turn 2, it measured about 10.3 versus 11.2. That comparison did not show an ASI
win. It also had C++ guessing disabled, so it was not the strongest comparison
you requested. [The earlier raw result is preserved](baselines/broadwell_native_cpp_default_n15_2026-11-16.json).

**What we protected.** We saved the working ASI library and checked that the
production engine and its main math code still match their starting files.
The file fingerprints are in the evidence records. None of our experimental
libraries has replaced your working ASI.

**Decision.** Treat the earlier result as the starting point. Do not use it to
claim a win against llama.cpp's best settings.

## Record 2 — stop calculating scores for dead guesses

**The problem.** ASI can guess several tokens ahead. The real model then checks
them. If an earlier guess is wrong, later guesses on that same path are thrown
away. But the old path still spent time scoring those later guesses against the
whole dictionary.

**The clue in the code.** The engine checks the guesses in order, but its big
dictionary calculation was happening before that check finished. That meant
there was an opportunity to stop some useless work earlier.

**The experiment.** While checking a guess, look for an actual dictionary token
whose score proves the guess cannot win. Once that happens, stop calculating
the remaining dictionary scores for later guesses that will be discarded.

For example, suppose we guessed A, B and C. If the real model proves A wrong,
there is no reason to finish scoring the possible continuations after B and C.
We still finish all scores needed to choose the real replacement for A.

**How we built it.** We made a small C library that tells the CPU workers how
far ahead they still need to calculate. Once a guess is proved wrong, that limit
only moves backward. We also made a separate experimental ASI library, so we
can compare it without touching the working engine.

This uses real calculated scores, not a confidence guess. It keeps the whole
dictionary available, including every language. If the new helper cannot run
correctly, the engine uses the original calculation.

**What it can and cannot save.** It can save useless calculations for rejected
future guesses. The CPU still reads the main model weights and fully checks
the live answer. This experiment alone is not a promise of 150 tokens per
second.

**How we checked it.** The saved model tests compared about 399 million scoring
numbers with working ASI. They matched exactly on the tested cases, using one
and two CPU workers. The cases included English, French, Spanish, Yoruba,
Arabic, Chinese and code. We also checked a run with random sampling, a wrong
cached guess and restoring a saved prompt state.

Those tests show that this change kept working ASI's behavior on the tested
cases. They do not show a speed win or prove quality on every possible task.

The smaller C tests cover 756 combinations of the scoring calculation, plus
ties, invalid values and workers acting at the same time. The earlier handoff
reported successful memory checks. We still need to archive a fresh execution
log without running it alongside a performance test. An existing compiler
warning is recorded in the engineering notes.

**Is it new?** Guessing ahead, checking several tokens together and speeding up
dictionary work are already known ideas. Our narrower idea is to stop later
dictionary work after the real model has already proved an earlier guess wrong.
We have checked related work, but that does not yet prove nobody has done this
exact thing. [The prior-work record includes sources and open questions](../engine/experiments/spec_verify/PRIOR_ART.md).

**Decision.** Keep it as an experiment until the stronger speed comparison
finishes. The working engine stays in place.

## Record 3 — build a fair C++ opponent

**The problem.** An ASI experiment could look fast simply because we compared
it with poorly configured llama.cpp. You explicitly asked for its strongest
C++ configuration, including its own guessing feature.

**What we built.** We built the original upstream C++ engine with its CPU
optimizations. We also built a version with an extra math library that might
help it read long prompts faster. The original upstream source was kept
unchanged, and the exact source version and build files are recorded.

We made a reusable benchmark library that runs both engines directly in native
code. Python only organizes the runs and calculates the statistics. The timed
generation does not go through the Python llama.cpp wrapper.

**What we are testing.** We are varying the number of CPU workers, how prompts
are grouped, the attention calculation, weight layout, waiting behavior and
llama.cpp's different ways of guessing from earlier text. We are also checking
which physical CPU cores the workers use.

Some settings may read prompts faster but generate tokens slower. We will keep
the strongest measured controls for both jobs, rather than hide that tradeoff.

**Limits.** This is a search over a recorded list of settings on this laptop and
model. It cannot prove we found the best setting on every machine. The model
does not contain trained extra prediction heads, and we have not added another
trained draft model.

**Decision.** Choose the C++ settings first. Then start a fresh 15-run comparison
with those settings fixed. Do not choose the opponent afterward to flatter ASI.

## Record 4 — a C++ check changed a nearly tied token

**What went wrong.** One guess-ahead check chose a different token from ordinary
C++ generation. The two leading choices were very close. We then compared the
full scoring numbers and found differences larger than our declared debugging
limits. That check failed, and it remains recorded as a failure.

**Our first suspicion.** C++ uses a different multiplication path for larger
groups of tokens. We tried shorter groups. The difference remained. We also
switched off weight rearrangement; the difference remained there too. So those
tests did not support blaming only the larger multiplication path or weight
layout.

One early packing test also used the wrong data layout. We marked that test
invalid. After correcting it, we did not find the claimed sum error in its
100 cases. We are not using an incorrect test to claim an upstream bug.

**What tracing revealed.** The first three recurrent layers agreed exactly.
The first difference appeared in an attention calculation and was tiny:
roughly 0.0000002. Farther through the model, a tiny difference crossed a
rounding boundary. One stored internal number became 9 instead of 10. Later
calculations magnified that difference until a nearly tied token changed.

This explains the first affected position. It does not certify every later
guess, memory restore or sampling setting.

**A separate engineering fix.** We also found that our benchmark connection
was not handling rejected guesses exactly as the upstream C++ example does.
After restoring the saved state, upstream rechecks the accepted part and the
replacement token before committing the output. We corrected our connection
to follow that rule and count the extra work in its timings.

The numerical checks still showed differences after that correction. So we
are not presenting the engineering fix as solving every accuracy difference.
The original upstream example is also built unchanged, and its output is saved
as a separate behavior check. Fifty automated checks for our native benchmark
tools have passed; that is not a model-quality or speed verdict.

**Decision.** Keep faster normal C++ settings in the speed comparison, and
report changed outputs honestly. Do not weaken the opponent by hiding them.
Do not claim equal quality just because the model weights match. Working ASI
and our ASI experiment must still match each other on their required checks.

[The detailed evidence record is available separately](../engine/bench/LOOKUP_VALIDATION.md).

## Record 5 — the final speed result is still pending

The first stage of CPU-setting tests has finished. The other engine settings
and guess-ahead methods are being tested. These early runs help choose settings;
they are not enough to establish a speed win.

The final test will use 15 interleaved rounds, with warmups recorded separately.
Each engine receives the same token inputs and context size. We will keep slow
runs too. The results will show generation speed, prompt-reading speed, start
delay, memory use and whether the experimental answers match working ASI.

We will retain working ASI if the experiment is slower or its improvement is
not supported. We have not claimed a new speed win or changed ASI's defaults.

Other model sizes, other processors, broader quality tests, outside reproduction,
persistent prompt state and loading tools only when needed remain on the
roadmap. This current experiment does not complete those jobs.

## A timing problem we are keeping visible

The computer's calendar clock moved backward during some tests. We use a
separate stopwatch-style clock that keeps moving forward for the actual speed
measurements. The calendar-clock changes stay in the raw records. A timestamp
alone is not proof of an independent run on another day.

## Evidence and later updates

The first snapshot preserves the test results, build records, failed checks
and file fingerprints. [Open the evidence index](research/2026-11-17/checkpoint_001_initial_research_record/metadata.json).
The [initial engineering notes](research/2026-11-17/checkpoint_001_initial_research_record/engineering_notes_initial.md)
retain the more technical explanation.

Later updates below will explain each stage in plain English. The linked
evidence files keep the exact numbers and implementation details.

### 2026-11-17T00:43:54.044891+00:00 — Plain english journal

The journal now explains the problem, inspiration, code clues, experiment, checks and failed ideas in plain English. The original engineering explanation is preserved separately. We are still choosing the strongest C++ settings before the final speed comparison.

We have tested 31 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_002_plain_english_journal/metadata.json).

### 2026-11-17T00:53:06.720284+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 45 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_003_cpp_search_progress/metadata.json).

### 2026-11-17T00:56:29.062154+00:00 — Prefix cache code finding

We found that moving memory notes after tools is only part of the cache fix. ASI currently saves the whole system message, so changing memory still changes the cache key. A future experiment must save the unchanging beginning separately, then read the changing notes from that state. Splitting at the wrong token boundary or simply moving a state counter backward would be incorrect. This is a code finding, not a measured improvement; the working prompt and cache have not changed.

We have tested 50 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_004_prefix_cache_code_finding/metadata.json).

### 2026-11-17T00:59:11.942932+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 54 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_005_cpp_search_progress/metadata.json).

### 2026-11-17T01:06:33.498820+00:00 — Dictionary work cancellation observed

The saved answer checks show that the experiment skipped about 23 percent of dictionary calculations within guess batches, using one and two CPU workers. The returned scoring numbers matched working ASI on those tests. This does not mean generation is 23 percent faster: model-layer work and the full dictionary read for the live answer remain. Four more related papers have been retrieved for method review; novelty and the final speed result remain unproved.

We have tested 67 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_006_dictionary_work_cancellation_observed/metadata.json).

### 2026-11-17T01:07:59.636942+00:00 — Quality reference scope checked

We checked what the older high-precision reference actually loads. It uses the same compressed model weights and avoids one extra compression step in the calculations. That is useful for checking runtime math, but it does not establish quality against the original full-precision model. The stronger dataset and task-quality checks stay on the roadmap.

We have tested 69 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_007_quality_reference_scope_checked/metadata.json).

### 2026-11-17T01:08:34.506552+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 70 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_008_cpp_search_progress/metadata.json).

### 2026-11-17T01:16:26.505980+00:00 — Second variant prepared

We prepared a separate second variant that checks a few rival tokens before the big dictionary scan. If a rival has a real higher score, it can prove a guess wrong earlier and avoid later wasted calculations. The real answer still receives a full dictionary check, and every language remains available. These extra checks also cost time. This variant has not yet been built or tested; it will not run alongside the current performance job. The first experiment and working ASI remain preserved.

We have tested 84 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_009_second_variant_prepared/metadata.json).

### 2026-11-17T01:17:55.208303+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 87 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_010_cpp_search_progress/metadata.json).

### 2026-11-17T01:19:39.950336+00:00 — Paper evidence scope corrected

We corrected the paper to label its older speed tables as Python-binding comparisons. The newer C++ result and stronger-control search must stand on their own evidence. We also clarified that the high-precision math check retains compressed weights, and that the old 1.4-second chat timer starts after boot. The new source review records what four related papers already do; neither ASI variant is being claimed as new or faster yet.

We have tested 90 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_011_paper_evidence_scope_corrected/metadata.json).

### 2026-11-17T01:21:40.743347+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 94 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_012_cpp_search_progress/metadata.json).

### 2026-11-17T01:46:29.202402+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 108 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_013_cpp_search_progress/metadata.json).

### 2026-11-17T01:48:52.735225+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 112 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_014_cpp_search_progress/metadata.json).

### 2026-11-17T01:50:42.579524+00:00 — Continuation recovered

The C++ setting search is still running. We recovered its saved job and queued the final comparison behind it, so only one speed test runs at a time. Before measuring, the continuation will check that the saved answer tests and chosen C++ settings belong to the exact files being timed. Those added evidence checks have not yet run. The journal remains in plain English, and the exact restart details are saved separately.

We have tested 114 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_015_continuation_recovered/metadata.json).

### 2026-11-17T01:58:26.135772+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 125 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_016_cpp_search_progress/metadata.json).

### 2026-11-17T02:01:05.017631+00:00 — Three more method checks

We checked three more related papers. One improves how randomly chosen guesses are accepted, but its authors say the extra benefit disappears when always choosing the top token. Another skips parts of the model and discusses accuracy tradeoffs. A third learns a smaller dictionary to search and sometimes misses the original top choice. Those results do not prove our experiment is new or faster. They reinforce why we are keeping every language and using exact rejection evidence before skipping work.

We have tested 129 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_017_three_more_method_checks/metadata.json).

### 2026-11-17T02:03:41.530515+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 133 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_018_cpp_search_progress/metadata.json).

### 2026-11-17T02:12:00.381769+00:00 — Second variant refined and app wait reviewed

The second variant now shares repeated guessed-token rows across its checks and reuses their scores. It also stops repeatedly checking the cancellation signal once only the real answer remains, including with one CPU worker. The code is prepared, but it has not been built or timed. A separate app review found that Lila collects the full reply before returning it, so a fast first model token does not establish a fast first visible word. We also recorded a multilingual character-boundary check to perform later. These app findings are not novelty or speed-win claims.

We have tested 146 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_019_second_variant_refined_and_app_wait_reviewed/metadata.json).

### 2026-11-17T02:13:13.301038+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 148 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_020_cpp_search_progress/metadata.json).

### 2026-11-17T02:16:03.479479+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 153 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings, CPU settings for guessing. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_021_cpp_search_progress/metadata.json).

### 2026-11-17T02:25:33.019996+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 153 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings, CPU settings for guessing. We have collected 0 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_022_cpp_search_progress/metadata.json).

### 2026-11-17T02:35:11.275633+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 153 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings, CPU settings for guessing. We have collected 13 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_023_cpp_search_progress/metadata.json).

### 2026-11-17T02:44:39.115410+00:00 — E02 fallback checks prepared

We added nine deliberate checks for the second experiment: repeated guessed tokens, tied scores and returning to the original dictionary calculation when the helper cannot be used. These are prepared checks, not passing results yet. They will run when the timed comparison is finished. The first experiment and working ASI remain preserved.

We have tested 153 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings, CPU settings for guessing. We have collected 28 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_024_e02_fallback_checks_prepared/metadata.json).

### 2026-11-17T02:44:46.595833+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 153 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings, CPU settings for guessing. We have collected 28 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_025_cpp_search_progress/metadata.json).

### 2026-11-17T02:50:12.247732+00:00 — Runtime explanations checked

We checked earlier explanations against the code and saved files. The local recurrent scratch area is a 64-kilobyte heap buffer per worker, not a two-kilobyte stack buffer. The saved roofline file also does not contain the earlier headline decode speed. We are keeping those details separate from the fresh speed comparison. The code review records a scratch-allocation case that still needs a deliberate test; no new runtime failure or speed gain is claimed.

We have tested 153 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings, CPU settings for guessing. We have collected 35 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_026_runtime_explanations_checked/metadata.json).

### 2026-11-17T02:54:22.084681+00:00 — Cpp search progress

The original C++ engine is still being tested to find strong settings for this laptop and model, including its own guess-ahead methods. Each completed measurement is saved. The working ASI engine and its separate experiment have not been replaced.

We have tested 153 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings, CPU settings for guessing. We have collected 36 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_027_cpp_search_progress/metadata.json).

### 2026-11-17T02:57:42.005875+00:00 — Cpp settings selected

The C++ setting search has finished. Its fastest measured generation, guess-ahead and prompt-reading settings are saved separately. These small setting tests choose the controls; they do not establish an ASI speed win. The next step is the fresh 15-round comparison.

We have tested 153 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings, CPU settings for guessing, repeat checks. We have collected 36 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_028_cpp_settings_selected/metadata.json).

### 2026-11-17T02:57:50.877167+00:00 — Candidate memory check recorded

The saved candidate test completed its fresh memory-check run successfully. We also checked that the saved answer tests and selected C++ settings belong to the exact libraries and model files being timed. The full logs and file fingerprints are saved; the next step is the full speed comparison.

We have tested 153 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings, CPU settings for guessing, repeat checks. We have collected 36 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_029_candidate_memory_check_recorded/metadata.json).

### 2026-11-17T02:58:00.958016+00:00 — Final comparison started

The strongest measured C++ settings are fixed. The final comparison is starting with working ASI, the separate experiment and the selected C++ controls. Warmups are recorded separately; slow measurements will be kept.

The final comparison has 0 of 15 complete rounds.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_030_final_comparison_started/metadata.json).

### 2026-11-17T03:00:14.983394+00:00 — E02 redundant rejection checks removed

The second variant now avoids checking an already-failed guess repeatedly. Only finding an earlier wrong guess can cut the remaining work further, so it checks those earlier positions instead. The real replacement still gets every dictionary score. This refinement is prepared code and has not been built or timed. The first experiment has now started its fresh 15-round comparison against the fixed C++ controls.

We have tested 153 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings, CPU settings for guessing, repeat checks. We have collected 36 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

The final comparison has 0 of 15 complete rounds.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_031_e02_redundant_rejection_checks_removed/metadata.json).

### 2026-11-17T03:07:28.615970+00:00 — Findings after cpp selection

The saved model checks show that the first experiment avoided 23.37 percent of dictionary-score calculations inside guessed-token batches and kept all returned scores identical to working ASI on those tests. That is not a 23 percent generation-speed gain. The first complete round of the fresh comparison had the selected C++ engine ahead in generation; one round cannot settle the result. The full 15-round run remains active. We also recorded that the current prompt cache keys the whole system message, and the chat path collects the full answer before returning it. Those app findings have not yet been changed or timed.

We have tested 153 different C++ settings so far. 0 settings did not run successfully. Completed stages: CPU worker settings, engine settings, prompt group sizes, guessing methods, combined guessing methods, guess length settings, CPU settings for guessing, repeat checks. We have collected 36 repeat measurements. These setting tests help choose the opponent; they are not the final proof of a speed win.

The final comparison has 2 of 15 complete rounds.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_032_findings_after_cpp_selection/metadata.json).

### 2026-11-17T03:10:10.538284+00:00 — Comparison round 3

Completed 3 of 15 full comparison rounds. The experiment and working ASI produced the same tokens in these rounds. All speed and memory measurements are preserved. A speed verdict waits for the full test.

The final comparison has 3 of 15 complete rounds.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_033_comparison_round_3/metadata.json).

### 2026-11-17T03:19:05.020855+00:00 — Comparison round 6

Completed 6 of 15 full comparison rounds. The experiment and working ASI produced the same tokens in these rounds. All speed and memory measurements are preserved. A speed verdict waits for the full test.

The final comparison has 6 of 15 complete rounds.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_034_comparison_round_6/metadata.json).

### 2026-11-17T03:25:16.705771+00:00 — Agent handoff prepared

A handoff note and a portable source/evidence package are ready for the next agent. They include the user goal, novelty and no-regression rules, completed findings, libraries and pending work. The packaged benchmark snapshot has seven of fifteen rounds; the live run continues on this machine. Streaming has been investigated but not implemented. Model weights, credentials and external dependency checkouts are excluded from the package. The next agent should read the live state before starting another timing, compiler or model job.

The final comparison has 7 of 15 complete rounds.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_035_agent_handoff_prepared/metadata.json).

### 2026-11-17T03:28:09.249048+00:00 — Comparison round 9

Completed 9 of 15 full comparison rounds. The experiment and working ASI produced the same tokens in these rounds. All speed and memory measurements are preserved. A speed verdict waits for the full test.

The final comparison has 9 of 15 complete rounds.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_036_comparison_round_9/metadata.json).

### 2026-11-17T03:33:44.472028+00:00 — Comparison round 12

Completed 12 of 15 full comparison rounds. The experiment and working ASI produced the same tokens in these rounds. All speed and memory measurements are preserved. A speed verdict waits for the full test.

The final comparison has 12 of 15 complete rounds.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_037_comparison_round_12/metadata.json).

### 2026-11-17T03:39:25.817372+00:00 — Comparison round 15

Completed 15 of 15 full comparison rounds. The experiment and working ASI produced the same tokens in these rounds. All speed and memory measurements are preserved. A speed verdict waits for the full test.

The final comparison has 15 of 15 complete rounds.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_038_comparison_round_15/metadata.json).

### 2026-11-17T03:39:35.123645+00:00 — Final comparison complete

The full comparison has finished. All measured rounds and the calculated results are saved. The evidence does not justify replacing working ASI, so it remains in place.

The final comparison has 15 of 15 complete rounds.

The decision is to keep working ASI.

[Saved evidence and file fingerprints](research/2026-11-17/checkpoint_039_final_comparison_complete/metadata.json).

### 2026-11-19T00:28:00+00:00 — E02 validation, full-vocab 1-bit/2-bit lm_head filter prototype, live streaming, and frontier harness upgrades

We completed four parallel tracks while keeping the working ASI engine (`engine/asi/liblila_asi.so`, commit `bf85dbe`) byte-identical:

1. **Second speculative-verification variant (E02) validated and diagnosed**:
   - Built `engine/experiments/spec_verify_probes` in isolation. It passed all `1,080` streaming Q6_K/Q8_K test combinations and `9` repeated-ID/tie/fallback edge cases under AddressSanitizer and UndefinedBehaviorSanitizer (`0` errors), and matched working ASI bit-for-bit across `398,801,920` returned scores on 1 and 2 CPU workers (`engine/experiments/spec_verify_probes/build/model_parity.json`).
   - E02's cross-position rival probes caught an earlier rejection before the dictionary scan started in `14 of 142` speculative batches, avoiding `23.3767%` of streamed dictionary row-lanes (compared with `23.3737%` in E01).
   - Layer-by-layer timing (`engine/experiments/spec_verify_probes/build/e01_e02_validation_and_analysis.json`) explained why non-speculative ASI (`working_nospec`, `12.93 / 13.05 tok/s` median) beat speculative ASI (`working`, `11.95 / 10.24 tok/s`) and E01 (`11.18 / 11.07 tok/s`) on the non-repetitive T1/T2 prompts: outside the two `<think>\n\n</think>\n\n` headers (`6/6` accepted), n-gram guessing on ordinary prose drafted `15` tokens across `5` batches and accepted only `2` (`13.3%` hit rate). Even after E01/E02 cut the `B=4` dictionary cost on a miss from `~63 ms` back to `~32 ms`, the upstream 24-layer Transformer/DeltaNet trunk already spent `+56 ms` (`~102 ms` vs `~46 ms` for `B=1`) computing the rejected draft positions. Working ASI remains in place.

2. **Breaking the `208.59 MB` single-token dictionary (`lm_head`) bandwidth wall across all `248,320` vocabulary tokens (`engine/experiments/lm_head_filter`)**:
   - Tested coarse-to-fine full-vocabulary screening directly on the real `248,320 x 1024` `Q6_K` weights and `output_norm.weight` of `Qwen3.5-0.8B` (`engine/experiments/lm_head_filter/build/multilingual_recall_report.json`).
   - Proved mathematically and empirically why 64-dim (`16-element` sub-block mean) and 128-dim (`8-element` group mean) sketches fail (`6.33%` and `12.51%` variance retained; `42.86%` and `71.43%` top-1 recall at `K=2048`), why low-rank SVD (`32.13%` energy at rank 64) fails on the nearly isotropic 248,320-token matrix, and why Cauchy-Schwarz upper-bound pruning prunes `0.0%` of rows in 1024 dimensions.
   - Built an AVX2 two-stage full-dimensional 1-bit/2-bit sign/level filter (`1BIT_512` at `16.39 MB`, `1BIT_1024` at `32.28 MB`, and `2BIT_1024` at `64.07 MB`) that keeps all 512–1024 coordinates with an `output_norm`-weighted FP16 row scale and re-scores the top-`K` candidates in sorted ascending DRAM order with exact `Q6_K`. Across all 14 multilingual queries (English, Code, French, Spanish, Chinese, Arabic, Yoruba), `1BIT_512` (`11.52x` `lm_head` DRAM reduction: `208.59 MB -> 18.11 MB`), `1BIT_1024` (`6.13x` reduction: `34.00 MB`, median rank `0`), and `2BIT_1024` (`3.17x` reduction: `65.79 MB`, `100%` top-1 already at `K=256` and `99.11%` top-64 recall at `K=2048`) achieved `100.0%` top-1 agreement while keeping every language active.

3. **End-to-end live answer streaming and incremental UTF-8 token decoding (`src/core/asi_backend.py`, `src/core/lilacore.py`, `src/daemon/service.py`, `windows/`)**:
   - Replaced per-token `.decode("utf-8", errors="replace")` with `IncrementalBpeUtf8Decoder` so multi-byte UTF-8 characters split across BPE token boundaries never corrupt into `U+FFFD`.
   - Added `IncrementalVisibleStreamFilter`, per-request SSE streaming on `/chat` (`"stream": true`) and `/chat/stream`, and live progressive bubble updates in `LilaApiClient.cs` and `MainForm.cs` while keeping `<think>`, `<tool_call>`, `<|memory_start|>`, `<load_tools>`, and redacted credentials out of visible previews (`8/8` tests passed in `tests/test_response_streaming.py`).

4. **Static-before-dynamic prompt state caching, multi-round session continuation, and lazy tool loading (`src/core/personality.py`, `src/core/asi_backend.py`, `src/harness/`, `src/core/lilacore.py`)**:
   - Placed unchanging identity, rules, and static tool descriptions before dynamic memory notes and upgraded `AsiLlamaAdapter` (since renamed to `AsiRuntime`) to verify exact token-prefix boundaries (`prompt_ids[:k] == static_ids`), restore the saved static prefix state (`ASIPFX02`), and evaluate only the dynamic memory + user suffix tokens (`0.0` max absolute logit difference across all `248,320` logits; `4.36x` faster warm-turn prefill across changing memory notes in `engine/experiments/tool_prefix/eval_tool_prefix.py`).
   - Added multi-round recurrent session continuation (`_session_token_ids` delta evaluation on tool rounds 2+), opt-in lazy tool schema loading (`LILA_LAZY_TOOLS=1`, cutting static tool tokens by `58.4%` from `841` to `350`), bounded `<think>` token budget (`max_think_tokens`), resilient `<tool_call>` JSON auto-repair, adaptive tool rounds with duplicate-call stall detection, 65%/35% head+tail output truncation, automatic context compaction, and surgical search/replace file patching (`11/11` tests in `tests/test_static_prefix_and_lazy_tools.py` and `129/129` existing harness tests passed).

### 2026-11-19T01:25:00+00:00 — Renamed `AsiLlamaAdapter` to `AsiRuntime`, codified ASI codenames, and recorded live service backend audit

1. **Retired `AsiLlamaAdapter` -> `AsiRuntime`**:
   - Renamed the standalone C runtime host wrapper in `src/core/asi_backend.py` (and all live call sites, unit tests, qualification checks, benchmark scripts, and active technical papers) to `AsiRuntime`. ASI has zero runtime dependency on `llama.cpp`; the old class name only existed because it originally mirrored `llama_cpp.Llama.create_chat_completion()`.
2. **Established Abstract Codename Convention (`paper/ASI_VERSIONS.md` & `ASI_VERSION_CATALOG`)**:
   - Standardized distinct names across historical builds, runtime stances, and isolated engine experiments: **ASI (Genesis)** (`v2.0`), **ASI (Anvil)** (`v2.1`), **ASI (Voyager)** (`v2.2` / `v2.3` non-speculative stance `LILA_ASI_SPECULATIVE=0`), **ASI (Hydra)** (`v2.3` Trial 11 prototype, discarded), **ASI (Medusa)** (`v2.3` `bf85dbe` preserved production `.so`), **ASI (Troy Gate)** (`E01`, evaluated & kept isolated), **ASI (Argus)** (`E02`, validated & diagnosed), and **ASI (Prism)** (`E03`, two-stage full-vocab 1-bit/2-bit `lm_head` filter prototype).
3. **Live Daemon Audit (`PID 61755`)**:
   - Checked `/proc/61755/maps` and `/proc/61755/environ` on the active headless daemon (`lila.service`, port `8765`): it currently maps `llama_cpp/lib/libllama.so` + `Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf` because `LilaCore._boot_gguf()` only activates `AsiRuntime` when `LILA_BACKEND=asi` or a `.asi` model path is provided, and `/home/ticket/.config/systemd/user/lila.service` does not set `LILA_BACKEND=asi` yet.

### 2026-11-19T18:45:00+00:00 — Enforced earned-codename policy and launched Exp E03 (`lm_head_candidate`) + Exp E04 (`dense_transformer`)

1. **Earned-Codename Policy & Single-Binary Clarity (`paper/ASI_VERSIONS.md`, `src/core/asi_backend.py`)**:
   - Tightened naming so ordinary builds and modes use plain engineering IDs (`ASI v2.0`–`v2.3`, `Exp E01`–`E04`), and codenames remain unassigned (`0` awarded so far) until an architecture passes `N >= 15` native benchmarks, real quality parity, and prior-art novelty verification.
   - Clarified explicitly that `ASI v2.3` (`engine/asi/liblila_asi.so`, `bf85dbe`) is one binary with `LILA_ASI_SPECULATIVE=1` (`working`) and `LILA_ASI_SPECULATIVE=0` (`working_nospec`) runtime switches — not two separate engines.
2. **Started Isolated Tracks 1 & 2**:
   - **Exp E03 (`engine/experiments/lm_head_candidate/`)**: Wiring the full-vocab two-stage `1BIT_512`/`1BIT_1024`/`2BIT_1024` `lm_head` filter + confidence-gated speculation into a full ASI candidate for perplexity/KL quality audits and `N >= 15` native C++ comparison.
   - **Exp E04 (`engine/experiments/dense_transformer/`)**: Implementing `g_asi_arch_dense_transformer` (`Llama`, `Gemma`, `Qwen2`, `Qwen3`) in isolation with ASan/UBSan and FP32 reference verification.

### 2026-11-20T10:33:00+00:00 — Promoted `ASI v2.4 with Sieve` (working feature name) into main `engine/asi/` and launched Exp E05 & Exp E06

1. **Promotion into `source/engine/asi/` (`liblila_asi.so`, SHA-256 `f40fb330...`)**:
   - Integrated `Exp E03` (two-stage full-vocabulary `lm_head` screening — working feature name **`Sieve`** — + confidence-gated speculation) and `Exp E04` (`g_asi_arch_dense_transformer` for Llama/Gemma/Qwen2/Qwen3 with Sieve hook) into `source/engine/asi/` and `source/engine/Makefile`.
   - `Sieve` is explicitly documented as a **working name attached to the `lm_head` feature**, not an engine-wide claim until broader multi-machine validation holds up.
   - Passed `make clean && make liblila-asi test-v2` (0 failures) and `34/34` Python unit tests (`1.356s`). Live `lila.service` stays on `llama-cpp-python` untouched for ongoing live testing.
2. **Evidence That Cleared Promotion (`paper/audit_bundle_2026-11-20/`)**:
   - `N = 15` native C++ comparison: `20.57 / 19.80 tok/s` vs C++ `llama.cpp` `15.23 / 14.68 tok/s` (`+35.1%` / `+34.9%` ratio of medians; `+45.3%` / `+42.1%` paired median gain; formal **`BEATS`**), `644.9` vs `924.8 MiB` RAM.
   - `5,062`-position real-text multilingual audit: `5,060 / 5,062` (`99.9605%`) exact top-1 vs ASI-Exact (`0.0395%` miss rate, `100.0%` on English/Code/French/Yoruba/Chinese), exact tie vs `FP32-Ref` (`4,876 / 5,062`).
   - Full G0 gate: `320/320` (`100%`) batch-vs-token top-1, `316/320` (`98.75%`) vs `llama.cpp`, `5/5` fresh-load determinism at `1T` & `2T`.
   - Held-out 36 scripted tool tasks: full-schema (`20/36`) beat lazy `<load_tools>` (`15/36`, `0/36` `<load_tools>` invocations on `0.8B`), confirming full-schema cached in `.asip` stays default for `0.8B`.
3. **Launched Next Batch of Isolated C Experiments on Top of `ASI v2.4 with Sieve`**:
   - **Exp E05 (`engine/experiments/grammar_sparse_head/`)**: C DFA `<tool_call>` format guardrails + Grammar-Aware Sparse `lm_head` + forced-token fast-forward.
   - **Exp E06 (`engine/experiments/state_centric_c/`)**: C Forkable CoW State Tree (`ASITREE1`) + per-branch provenance + C Confidence API (`logprob`, `margin`, `entropy`) + Adaptive Gear-Shifter.

### 2026-11-20T11:00:00+00:00 — Exp E05 (Grammar-Aware Sparse `lm_head`) & Exp E06 (State-Centric C11 Tree + WAL + Confidence API + Gear-Shifter) passed on real `Qwen3.5-0.8B`

1. **Exp E05 (`engine/experiments/grammar_sparse_head/` — 0 ASan/UBSan/LSan errors)**:
   - Pure C11 `<tool_call>` JSON-Schema DFA (`560` states for 5 tools, zero external deps) wired to Sieve's sparse `Q6_K` Stage-2 runner + forced-token fast-forward (`engine/experiments/grammar_sparse_head/build/bench_qwen35_toolcall.json`).
   - Exact mathematical parity on legal rows (`max_abs_diff = 0.0`) and `50/50` (`100%`) adversarial schema validity.
   - On 10 real `Qwen3.5-0.8B` tool-call prompts: valid tool JSON jumped from `5/10 (50.0%)` to `10/10 (100.0%)`, `72.9%` (`234/321`) of tool tokens skipped `lm_head` via forced-token fast-forward, sparse exact `Q6_K` averaged `0.144 ms/call` (`46.3×` vs Sieve, `338×` vs full `Q6_K`), amortized `lm_head` dropped to `0.924 ms/tok`, and end-to-end 10-prompt tool-call time dropped `2.24×` (`25.57 s` → `11.42 s`, `35.6 ms/tok`).
2. **Exp E06 (`engine/experiments/state_centric_c/` — 6/6 real-model tests, 0 ASan/UBSan/LSan errors)**:
   - Pure C11 16-slot Copy-on-Write State Tree (`ASITREE1`, dual CRC-64) with per-branch provenance (`ACTIVE`/`COMMITTED`/`ABANDONED`), crash-recoverable Session WAL, `lila_asi_sample_ex`, and Adaptive Gear-Shifter (`engine/experiments/state_centric_c/build/e06_adaptive_and_telemetry.json`).
   - Verified zero cross-branch DeltaNet + KV pollution (`memcmp == 0`), rejected committing abandoned branches, recovered `6/6` bit-identical post-crash sampled tokens after injecting a corrupt trailing WAL record, matched FP64 Python confidence stats (`<= 1.12e-7` entropy diff), and recovered `8/8` real multilingual misses on `1bit512 K=1024` via `margin=1.50` fallback.





