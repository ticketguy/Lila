# Lila ASI v2 — Architecture & Implementation Plan

> **Purpose:** This document captures the agreed direction for **Lila ASI** (`.asi` Active System Image) in plain, everyday English and lays out the step-by-step engineering plan before any v2 implementation begins.

---

## 1. The Big Idea (In Plain English)

Instead of trying to stuff all of Lila (her desktop UI, security sandbox, voice, and AI model) into one giant file, we separate **three clean parts** that work together:

1. **The Cartridge (`model.asi`)** — A single, portable file that carries everything needed to run a model: its compressed weights, how its layers are wired, its vocabulary/tokenizer, how to format chats, optional vision/audio parts, optional adapters, and a tamper-check signature.
2. **The Engine (`Lila ASI Runtime`)** — A fast, **machine-direct** C/assembly inference engine. No Python, no heavy framework sitting in the way of the math. It maps the `.asi` file straight into memory (`mmap`), detects what shortcuts your CPU supports (like AVX2/FMA on Intel/AMD or NEON on ARM) at startup, and runs directly on the metal—while still staying portable across different PCs (not hard-locked to one specific machine).
3. **The Lila App (`Lila Host`)** — Core Intelligence, Harness (tools + sandbox), OIA (owner auth), `vTalks` (voice), `Island` (Windows desktop UI), and the Daemon. Lila sends a prompt/image request to the ASI runtime, and ASI streams back tokens.

**Why this separation matters:**
- **Security stays intact:** The model cartridge can never bypass Harness permissions, execute arbitrary code, or grant itself tools.
- **No guessing:** The `.asi` file explicitly describes the model's exact layer types, normalization, RoPE settings, and quantization—the engine never has to guess.
- **Portable across machines:** Machine-direct speed comes from C + runtime CPU-feature detection, not from compiling for only one CPU model.

---

## 2. ASI v2 Cartridge Layout

ASI v2 uses a clean, validated section directory:

| Section | What It Holds | Status |
| :--- | :--- | :--- |
| `HEADER` | Magic, version, architecture ID, section table, integrity hashes | Essential |
| `MODEL_CONFIG` | Layer structure, dimensions, attention/SSM rules, norm epsilon, RoPE | Essential |
| `WEIGHTS` | Quantized model tensors (with explicit per-tensor metadata) | Essential |
| `TOKENIZER` | Vocabulary, merges, special tokens | Essential |
| `CHAT_TEMPLATE` | Exact prompt/conversation formatting rules | Essential |
| `VISION` | Optional vision encoder / `mmproj` projector + preprocessing config | Optional |
| `AUDIO` | Optional audio model assets & config | Optional |
| `ADAPTERS` | Optional compatible LoRA adapters | Optional |
| `PERSONALITY` | Optional default persona profile (Lila Core remains authoritative) | Optional |
| `RUNTIME_HINTS` | Recommended threads, KV cache format, memory hints | Optional |
| `MEMORY_FABRIC` | Reserved for future Ember neural weight integration | Reserved |
| `SIGNATURE` | Checksums & publisher verification | Essential for trusted distribution |

**Key safety & ownership boundaries:**
- **Personality:** `.asi` may ship a default persona, but **Lila Core** owns the live system prompt, user preferences, and conversation context.
- **Harness / Tools:** `.asi` cannot grant tools or permissions; the live **Harness** registry supplies callable schemas per session.
- **Executable Bytecode (`BYTECODE`):** Excluded from the trusted model-loading path until an explicit security model exists.
- **Pre-warmed KV Snapshots (later):** Only valid for immutable static prefixes and must auto-invalidate whenever the model, tokenizer, prompt prefix, KV format, or runtime config changes.

---

## 3. Architecture Handlers (Supporting `Qwen3.5-0.8B` & Beyond)

The current `engine/` only runs standard dense decoder layers (attention + RoPE + MLP). Real `Qwen3.5-0.8B` is a **hybrid vision-language model** with 24 layers arranged as:
- `(3 × Gated DeltaNet / SSM layers + FFN) + (1 × Gated Attention layer with partial RoPE + FFN)` repeated 6 times, plus a native vision projector (`mmproj`).

To support both classic models and `Qwen3.5` cleanly without turning the engine into spaghetti:

```text
[ Model Loader & Validator ]
            │
            ▼
[ Architecture Handler Dispatch ]
   ├── Dense Transformer   (Llama / Gemma / Qwen2 / Qwen3)
   ├── Hybrid Transformer  (Qwen3.5: Gated DeltaNet + Gated Attention)
   ├── Vision-Language     (Image encoder / projector -> visual tokens)
   └── Future Handlers     (Extensible cleanly)
            │
            ▼
[ Shared Machine-Direct Runtime ]
   CPU feature dispatch (AVX2/FMA/F16C, NEON, scalar fallback)
   KV / SSM state caches · Scratchpad arena · Thread scheduler · Streaming
```

---

## 4. Phased Build Plan

1. **Phase 1 — ASI v2 Spec & Validator**
   Define the exact binary structs, tensor directory, architecture IDs, and strict bounds/checksum validation so the Python packer and C runtime stay 100% in sync.
2. **Phase 2 — Real-Model Support (`Qwen3.5-0.8B`)**
   Build the `GGUF -> ASI v2` converter and implement the `Hybrid Transformer` handler (Gated DeltaNet state + Gated Attention + partial RoPE) and `Vision` path so `lila-asi` runs a real trained model end-to-end.
3. **Phase 3 — Stable C ABI (`liblila_asi.so` / `lila_asi.dll`)**
   Expose clean C functions for load, session create/reset, prompt/image submit, token streaming, cancellation, thread/memory config, and unload.
4. **Phase 4 — Performance Engineering**
   Add batched prompt prefill (`matmul`), persistent worker-thread pool, pre-repacked SIMD weight layouts, and optional invalidated-on-change prefix KV caching.
5. **Phase 5 — Lila Core Integration & Apples-to-Apples Benchmark**
   Plug ASI in as a selectable backend in `LilaCore` alongside `llama-cpp-python`. Run identical prompts, threads, context sizes, and quantizations through both engines comparing:
   - Model load time
   - Time to first token (TTFT)
   - Prompt prefill throughput (tok/s)
   - Generation throughput (tok/s)
   - Peak resident memory (RSS) & CPU utilization
   - Output correctness & tool-calling parity
6. **Phase 6 — Portable ASI Toolchain**
   Package the packer, validator, benchmark suite, and shared runtime so any compatible machine can run `.asi` cartridges cleanly.
