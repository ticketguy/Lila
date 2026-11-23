# Saved instructions and tools loaded when needed

This is a code review and an experiment outline. It has not changed Lila's
production prompt, cache or tool execution. There is no measured speed or
novelty claim for this outline.

## What we found in the working code

Lila currently places changing memory notes before tool descriptions in
`src/core/personality.py:108`. That makes the beginning change when memory
changes.

There is a second issue. `AsiLlamaAdapter._stream_tokens`, in
`src/core/asi_backend.py:596`, saves and compares the token sequence of the
**entire first system message**. Its disk key also includes the whole text and
token sequence (`_compute_prefix_key_hash`, line 373). Consequently, moving
memory after the tools would not by itself preserve a cache hit. The adapter
would still be comparing a changed whole message.

`warm_prefix`, at line 576, has the same whole-message behavior. Booting with
one memory excerpt does not permanently warm every later version of that
excerpt.

These are findings from reading the code. A model run measuring cache misses
and reused static prefixes is still needed.

The old 1.4-second live `/chat` result is also a ready-service request measurement.
In `engine/tests/qualify_asi_backend.py`, `daemon.lila.boot()` runs at line 407
before the request timer starts at line 424. Boot calls `warm_prefix` in
`src/core/lilacore.py:251`. The request timing therefore excludes boot and its
instruction warmup. This order is also present in the committed v2.3 test.
It does not establish a 1.4-second startup with an empty prefix cache. Measure
boot, prefix restoration/evaluation and the request separately in the planned
experiment.

## What an isolated experiment needs to do

Save the model's state immediately after reading the unchanging instructions.
Then read changing memory, conversation and user input from that saved point.
Compare the resulting scoring numbers with evaluating the exact same complete
token sequence normally.

Two details matter for correctness:

- The split must be an actual unchanged token prefix. Splitting a string at an
  arbitrary character can change how the tokenizer joins pieces into tokens.
- A recurrent state must be captured at the split itself. Taking the state
  after reading the entire prompt and merely reducing its position counter
  cannot undo the memory notes already absorbed by the model.

Changing the instruction order can itself change answers. Keep the prompt-order
experiment separate from the state-reuse check so a cache speedup cannot hide
an answer-quality regression.

For loading tools only when needed, compare a short capability index with the
current full tool descriptions. Include ordinary conversation, tasks needing
one tool, tasks needing several tools, changing memory and changing tool
definitions, in several languages. Measure both cache hits and cache misses.

An extra tool-selection step also takes time. The full-tool prompt may already
be cheap on a cache hit, so deferred loading must earn its extra step on real
tasks. We have not assumed it will always be faster.

Loading a description must not authorize execution. The current harness's
fresh execution checks remain the authority even when an old prompt state
mentions a tool that has since been removed or restricted.

## Existing work to compare with

Persistent prompt state and deferred tool descriptions are established ideas.
The earlier source review saved these public references:

- [Prompt Cache: Modular Attention Reuse for Low-Latency Inference](https://arxiv.org/abs/2311.04934)
  studies reuse of prepared prompt modules. Its methods need comparison with
  ASI's recurrent state rather than assuming transformer cache composition
  transfers unchanged.
- [Anthropic's advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use)
  describes discovering tools and loading their definitions when needed.
- [ToolkenGPT](https://arxiv.org/abs/2305.11554)
  learns tool embeddings. A training-free ASI design should explain what it
  does differently and measure reliability; simply selecting tools is not new.
- The pinned [llama.cpp recurrent memory implementation](https://github.com/ggml-org/llama.cpp/blob/d998c676ff463b1b8ad94ad7c0b905e281422fad/src/llama-memory-recurrent.cpp)
  already implements recurrent state management. A comparison is required
  before claiming a unique recurrent-state mechanism.

The possible research question is narrower: can versioned, separately saved
instruction states and deferred tool descriptions reduce total time on a small
recurrent CPU model while keeping answers and tool calls reliable? That remains
a question to test, not an established contribution.

## Current decision

Keep this as a recorded next experiment. Finish the current generation-speed
comparison against the tuned C++ controls first. No production change has
been made for this outline.
