# Lila ASI v2.4 Inference Engine

Standalone C11 + AVX2/FMA inference runtime for **`.asi` v2 (Active System Image)** cartridges, designed to be used by anyone as a self-contained alternative to `llama.cpp`.

## Key Features in ASI v2.4

1. **Page-Aligned Zero-Copy `.asi` v2 Cartridges (`asi_v2.c` / `gguf_to_asi_v2.py`):**
   - Single page-aligned (`4096 B`) `mmap`-ready file embedding model hyperparameters, quantized weights (`Q4_K`, `Q6_K`, `Q8_0`, `F16`, `F32`), byte-level BPE tokenizer, and chat template.
   - Supports **Hybrid Gated DeltaNet + Full Attention (`Qwen3.5`)** as well as **Dense Transformer architectures (`Llama`, `Gemma`, `Qwen2`, `Qwen3`)**.
2. **Sieve 2-Stage Full-Vocabulary LM-Head (`lila_lm_head_candidate.c`):**
   - Screens all `248,320` vocabulary rows with an L3-friendly 1-bit / 2-bit sign-sketch index (`31 MiB`), then evaluates exact `Q6_K` dot products on the top-$K$ finalists (`99.96%` exact top-1 match at `~20.6-21.1 tok/s` on 2-core Broadwell CPU).
   - Controlled via plain-English presets (`--mode fast`, `--mode balanced`, `--mode exact`) with zero weight modification and full multilingual coverage.
3. **Exp E05 — Model-Triggered Grammar-Sparse LM-Head (`asi_grammar_sparse.c`):**
   - Stays completely inactive (`0` overhead) during normal text generation until the model itself emits `<tool_call>`.
   - Once triggered, compiles the tool schemas into a deterministic token-level DFA that forces single-legal structural JSON tokens (`0` `lm_head` matmuls for ~`73%` of tool-call tokens) and evaluates only the sparse legal subset (`|L(s)| <= 2048`) at value positions.
4. **Exp E06 — State-Centric C11 Runtime (`asi_state_centric.c`):**
   - **Multi-Slot Copy-on-Write Forkable State Tree (`ASITREE1`):** Up to 16 live CoW checkpoint slots over recurrent DeltaNet (`h_conv`, `ssm_state`) and 16-token KV pages with per-branch provenance (`ACTIVE`, `COMMITTED`, `ABANDONED`) and SHA-256 token-trajectory verification.
   - **Crash-Recoverable Session WAL:** Atomic `ASITREE1` checkpoint files + CRC-64 write-ahead log (`lila_asi_wal_*`) for bit-for-bit `SIGKILL (-9)` recovery including PRNG state.
   - **C11 Confidence API (`lila_asi_sample_ex`):** Zero-overhead top-1/top-2 logit margin, log-probability, and Shannon entropy on every decoded token.

---

## Quick Start (Use It Just Like `llama.cpp`)

### 1. Build the Shared Library & Standalone C11 CLI (`lila-asi-cli`)

```bash
cd source/engine
make liblila-asi lila-asi-cli
```

This produces:
- `engine/asi/liblila_asi.so` — Standalone C11 shared library (`lila_asi.h` + `asi_grammar_sparse.h` + `asi_state_centric.h`)
- `engine/lila-asi-cli` — Pure C11 command-line executable (`zero` Python or C++ dependencies)

### 2. Convert Any Supported `.gguf` Model to `.asi` v2

```bash
cd source
./lila-asi convert /path/to/model.gguf /path/to/model.asi
```

### 3. Run From the Pure C11 CLI (`lila-asi-cli`, like `llama-cli`)

```bash
# Inspect cartridge header, architecture, and sections
./engine/lila-asi-cli ../models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi --info

# Run native C11 prefill + decode speed & E06 confidence benchmark
./engine/lila-asi-cli ../models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi --bench -t 2 --mode fast

# Run a prompt directly from C11
./engine/lila-asi-cli ../models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi -p "What is the capital of France?" -n 64
```

### 4. Run From the Python CLI & OpenAI-Compatible Server (`lila-asi`)

```bash
cd source

# Inspect cartridge & active runtime mode
./lila-asi info ../models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi

# One-shot prompt generation
./lila-asi run ../models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi -p "Explain page-aligned mmap in two sentences."

# Interactive multi-turn chat (supports /fork, /restore, /reset)
./lila-asi chat ../models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi

# Start an OpenAI-compatible HTTP server (/v1/models, /v1/chat/completions) just like llama-server
./lila-asi serve ../models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi --host 127.0.0.1 --port 8080
```

---

## Using ASI as a Library (Python or C11)

### Python SDK (`AsiRuntime` — Drop-In Replacement for `llama_cpp.Llama`)

```python
from src.core.asi_backend import AsiRuntime

llm = AsiRuntime(
    model_path="/path/to/model.asi",
    n_ctx=4096,
    n_threads=2,
)

# Standard OpenAI-style chat completion (streaming or non-streaming)
# If tools are passed, Exp E05 model-triggered grammar guardrails activate automatically when the model emits <tool_call>.
response = llm.create_chat_completion(
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=128,
    temperature=0.0,
)
print(response["choices"][0]["message"]["content"])

# Exp E06 multi-slot Copy-on-Write checkpoint fork & O(1) rewind
cp_id = llm.cp_fork(label="before_branch")
llm.cp_restore(cp_id)
```

### C11 ABI (`engine/asi/lila_asi.h`)

```c
#include "lila_asi.h"
#include "asi_state_centric.h"

char err[256];
LilaAsiModel *model = lila_asi_open("model.asi", err, sizeof(err));
LilaAsiSession *sess = lila_asi_session_create(model, 2048, 2, err, sizeof(err));

AsiV2ModelConfig cfg;
lila_asi_model_info(model, &cfg);
float *logits = malloc(cfg.vocab_size * sizeof(float));

lila_asi_eval_batch(sess, prompt_ids, n_prompt, 0, logits);
AsiSampleStats stats;
uint64_t rng = 12345ULL;
int32_t next_id = lila_asi_sample_ex(logits, cfg.vocab_size, 0.0f, 64, 1.0f, &rng, &stats);
```
