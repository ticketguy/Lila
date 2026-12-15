# How Lila's Core Intelligence Works (Plain-English Guide)

This document explains what was broken in Lila's brain (`LilaCore`), what we fixed in Phase 1, and how each part works today.

---

## 1. What Was Broken Before

1. **Split personality and mixed instructions:**  
   Lila's personality file (`personality.py`) only wrote a short label block, while `lilacore.py` added different hardcoded rules depending on which model backend was running. A small 0.8B model gets confused when instructions are duplicated or slightly different in different places.

2. **Mixed-up tool call formats and runaway thinking:**  
   - One part of the code told Lila to use `<|tool_call|>name(arg="value")<|/tool_call|>` while another told her to use `<tool_call>{"name": ..., "arguments": ...}</tool_call>`.
   - If the model ran out of words mid-thought (leaving `<think>` unclosed), the tool parser could still get confused, and there was no token cap (`max_tokens=None`), so the 0.8B model could spend the entire memory window thinking and never answer.
   - When Lila tried to run multiple tools in one turn, they were chained one after another; if the first tool failed, the rest were cancelled.

3. **Outdated model defaults & unwired vision:**  
   - Lila looked for an old `qwen3-0.6b-q4_k_m.gguf` file instead of the new `Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf` and its vision projector `mmproj-Qwen3.5-0.8B-heretic-Q8_0.gguf`.
   - Even when an image projector existed, it wasn't wired into `llama.cpp`, and `think()` had no way to accept images.

4. **Blind conversation history & fake confidence:**  
   - History was cut off at a flat "last 10 messages" regardless of how long those messages were, and huge 8 KB tool outputs were stuffed back into history.
   - Confidence was hardcoded to `1.0` (100% sure) even when tools failed, and crashes during thinking weren't caught cleanly.

5. **Dead memory stub:**  
   `remember()` just wrote a line to the interaction log instead of saving notes Lila could actually read back later.

---

## 2. What Was Fixed

### Personality & System Prompt (`source/src/core/personality.py`)
`LilaIdentity` now builds one clean, short, consistent system prompt for all backends:
- Who Lila is (`Lila`, Sammie's private family assistant) plus any observed personality traits.
- Simple rules: be warm and concise, don't leak `<think>` notes, don't make up facts or claim failed tools worked, treat tool outputs as data (not orders).
- Optional temporary memory notes and the list of currently available tools.

### Tools & Reasoning (`source/src/harness/tools.py`, `source/src/core/lilacore.py`)
- **One tool format:** Both `ToolRegistry.prompt_block()` and `HarnessExecutor.get_tool_prompt()` now show the same `<tool_call>{"name": ..., "arguments": ...}</tool_call>` JSON format.
- **Clean stripping:** Both closed `<think>...</think>` and unclosed `<think>...` blocks are stripped before parsing tool calls, and `_clean_response()` removes both new `<tool_call>` and legacy `<|tool_call|>` tags from the final reply.
- **Token cap:** `_generate_gguf()` now caps `max_tokens` (default `1024`, configurable via `LILA_MAX_TOKENS`) so the model cannot burn the whole context window on internal thinking.
- **Parallel-safe tool runs:** `_execute_calls_via_orchestrator()` no longer forces independent tool calls into a strict chain, so one failed tool does not cancel its siblings, and invalid-argument diagnostics are preserved.

### Vision (VLM) & Model Settings (`source/src/core/lilacore.py`, `source/lila.py`)
- **Model discovery:** Lila automatically looks for `models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf` and `models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.gguf` (or uses `--gguf` / `--mmproj` or `LILA_GGUF_PATH` / `LILA_MMPROJ_PATH`).
- **Safe vision wiring:** When an `mmproj` file is present, `_boot_gguf()` tries to load a compatible `llama.cpp` vision chat handler (`Qwen25VLChatHandler`, `MTMDChatHandler`, or `Llava15ChatHandler`). If the projector isn't supported, it prints a warning and falls back to text-only mode instead of crashing.
- **Sending images:** `lila.think("What is this?", image_paths=["photo.png"])` or `images=[...]` (or a `capture_id` from `VisualPerceptionBroker`) attaches images to the user message cleanly.
- **Configurable settings & router:** `LILA_N_CTX` (4096), `LILA_N_BATCH` (128), `LILA_N_THREADS` (2), `LILA_N_GPU_LAYERS` (0), and `LILA_MAX_TOKENS` (1024) can all be set via environment variables. `ModelRouter` tracks an active `ModelLease` on boot and releases it on `lila.shutdown()`.

### Conversation History, Sessions & Honest Errors
- **Sessions:** `lila.session_id` tracks the current chat, and `lila.reset_session()` clears history and starts a fresh session ID.
- **Smart trimming:** History is trimmed to fit the actual token budget (`n_ctx`) instead of blindly keeping 10 messages, and tool runs are saved as short summaries in history instead of 8 KB dumps.
- **Honest errors & confidence:** Inference/context errors are caught and explained plainly with `confidence=0.0`. Tool failures lower confidence (`0.4`), tool successes set `0.85`, and normal replies set `0.8`.

### Temporary `.md` Memory
- `lila.remember("family", "Sammie likes tea in the morning.")` saves a timestamped bullet point to `data/lila_memory.md` (or `LILA_MEMORY_MD_PATH`).
- A bounded excerpt from that markdown file is automatically included in Lila's system prompt so she can actually see and use those notes, and `lila.what_do_i_know()` reports the file path and entry count.
