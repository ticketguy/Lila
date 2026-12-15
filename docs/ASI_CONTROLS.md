# ASI Engine Controls (Plain-English Guide)

You do **not** need to know how neural networks work to control how fast or strict ASI runs. ASI gives you **one simple mode switch (`LILA_ASI_MODE`)** with three plain-English choices. None of these modes ever modify your AI model weights or drop any language.

---

## Where the Controls Are Located

1. **Background Service Config (when running Lila as a service):**
   - File: `~/.config/lila/service.env`
   - Add one line: `LILA_ASI_MODE=fast` (or `balanced` or `exact`), then restart `lila.service`.
2. **Terminal / Command Line:**
   - Prefix any command with `LILA_ASI_MODE=exact ...` (or `balanced` / `fast`).
3. **Python Code (`AsiRuntime`):**
   - Defined in [`source/src/core/asi_backend.py`](../src/core/asi_backend.py) (`ASI_MODE_PRESETS`, `resolve_asi_mode()`).
4. **C Engine Core:**
   - Parsed directly in [`source/engine/asi/asi_arch.c`](../engine/asi/asi_arch.c) and [`source/engine/asi/lila_asi.c`](../engine/asi/lila_asi.c), so even standalone C tools and benchmarks obey `LILA_ASI_MODE`.

---

## The 3 Modes (What Each One Is, What It Does, and How It Affects Lila)

### 1. `fast` *(Default — Recommended for Everyday Use)*
- **What it is:** High-speed everyday mode using **Sieve** *(working name for our 1-bit dictionary skimmer)* plus smart autocomplete.
- **What it does:** Every time the AI picks its next word, it normally has to read all 248,320 full word entries (`208 MB` of data). In `fast` mode, it first skims a tiny `31 MiB` summary of all 248,320 words (keeping every language active) to pick the top 2,048 finalists, then checks only those 2,048 finalists with exact math. Smart autocomplete also guesses obvious repeated phrases ahead while skipping weak guesses on normal chat.
- **How it affects the engine & model:**
  - **Model weights:** Untouched. Every language stays available.
  - **Speed:** ~35–45% faster writing (`~20 tok/s` on a 2-core laptop).
  - **Memory & startup:** Uses `+31 MiB` extra RAM (`~645 MiB` total — still `280 MiB` less than `llama.cpp`) and takes `+0.6 s` once when Lila first boots.
  - **Accuracy:** Matches exact math **`99.96%`** of the time (`5,060 / 5,062` real multilingual test words).

### 2. `balanced` *(Extra-Strict Accuracy, Still Fast)*
- **What it is:** High-precision fast mode using a richer 2-bit Sieve summary plus smart autocomplete.
- **What it does:** Keeps a `61 MiB` summary of all 248,320 words and checks the top 1,024 finalists with exact math, preserving not just the #1 word but also the exact top-64 word rankings used during creative/random sampling.
- **How it affects the engine & model:**
  - **Model weights:** Untouched.
  - **Speed:** Slightly slower than `fast` (`~17–19 tok/s`), still much faster than `exact`.
  - **Memory & startup:** Uses `+61 MiB` extra RAM (`~670 MiB` total) and takes `+1.2 s` once at boot.
  - **Accuracy:** **`100.00%`** top-64 recall and near-zero probability drift (`KL = 0.00002`).

### 3. `exact` *(Zero Shortcuts & Lowest Memory)*
- **What it is:** 100% exact baseline math, one word at a time, with all speed shortcuts turned off.
- **What it does:** Reads every single full entry of the 248,320-word dictionary on every word and disables multi-word autocomplete guessing.
- **How it affects the engine & model:**
  - **Model weights:** Untouched.
  - **Speed:** Slower everyday writing (`~15–16 tok/s`).
  - **Memory & startup:** Lowest RAM (`~610 MiB`) and fastest cold startup (`~0.08 s`).
  - **Accuracy:** Guaranteed 100.000% exact baseline math — ideal for strict audits or very tight memory limits.

---

## Advanced Engineer Overrides (Optional)
If you are benchmarking or debugging, individual low-level flags still override `LILA_ASI_MODE` when explicitly set:
- `LILA_ASI_LMHEAD_MODE` (`off` | `1bit512` | `1bit1024` | `2bit1024`)
- `LILA_ASI_LMHEAD_K` (number of exact Stage-2 finalists, e.g., `1024` or `2048`)
- `LILA_ASI_SPECULATIVE` (`1` = on, `0` = off)
- `LILA_ASI_SPEC_GATE` (`1` = smart gate on, `0` = ungated)
- `LILA_ASI_FP32_REF` (`1` = unquantized FP32 activation audit mode)
