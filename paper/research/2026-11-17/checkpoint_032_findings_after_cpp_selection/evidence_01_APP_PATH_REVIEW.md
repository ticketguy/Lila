# What engine speed does not tell us about the visible reply

Code findings recorded on 2026-11-17. These paths have not been changed by the
current ASI experiment. No live latency or text-rendering result is claimed here.

## The app collects the reply before returning it

`LilaCore._generate_gguf`, in `src/core/lilacore.py:813`, asks the model for a
stream but appends each piece to a list. It emits activity hints, then returns
the joined text when generation finishes. `think` invokes any tool cycles and
cleans the response afterward. The daemon's `/chat` handler calls that operation
and then sends its JSON response (`src/daemon/service.py:1238` onward).

The native benchmark's `t1_ttft`, in `engine/bench/native_bench.cpp:750`, stops
after the model's first token is sampled. It does not time the first visible
answer word in the application. The preserved strict-prompt ASI sequences begin
with token IDs `248068, 271, 248069, 271`, before the ordinary answer text. A
separate visible-output clock is needed rather than estimating it from average
decode rate.

The future app experiment should record: ready/empty cache, boot, instruction
evaluation or restore, first model token, first safe answer text, tool loading
and execution, and final answer. Tool markup and private reasoning need their
own presentation rules. Showing a partial tool request must not claim it has
executed or grant permission.

## A thinking-token budget can still be slow

The model currently samples in the application at temperature `0.6`
(`src/core/lilacore.py:821`), whereas the strict speed capture uses greedy
sampling. A budget of 200–350 thinking tokens can consume tens of seconds at
the observed 10–14 tokens/second. Hiding those tokens does not remove their
generation cost. Measure the real sampled application path before setting a
budget or claiming a responsive tool-selection phase.

## A separate multilingual rendering check is needed

`AsiBpeTokenizer.decode`, in `src/core/asi_backend.py:174`, decodes the bytes of
its supplied token list with `errors="replace"`. The adapter's stream loop
calls it separately for each token (`src/core/asi_backend.py:690`). Byte-level
tokens can end halfway through a multi-byte Unicode character; decoding each
piece independently can replace the partial bytes before the next piece
arrives.

This is a code-level concern, not yet an archived execution result with the
actual model vocabulary. A small reproduction should compare joined one-token
decodes, whole-sequence decoding and an incremental UTF-8 decoder, including
the saved multilingual generated IDs. The existing CLI/JSON UTF-8 tests start
with already formed text and do not establish this model-token boundary case.

The native ASI checks compare complete vocabulary score arrays and generated
IDs. They establish equality to working ASI on the recorded paths; they do not
by themselves verify that the host renders those IDs correctly in every
language.

The ASCII-oriented pretokenization expression and limited recognized special
tokens in the host tokenizer also merit comparison with the original C++
tokenizer on multilingual, numeric and special-token input. No input-encoding
failure is asserted from this inspection alone.

## Research scope

Streaming text, incremental UTF-8 decoding and distinguishing user-visible
latency from model latency are established engineering ideas. These findings
do not create a novelty claim. They are necessary checks for interpreting the
saved-state and deferred-tool experiments honestly. The current generation
experiment still comes first: exact dictionary-work cancellation, compared
against preserved working ASI and the selected strong C++ controls.
