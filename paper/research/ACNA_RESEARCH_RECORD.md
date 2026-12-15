# ACNA Research Record — Parameter-Preserving Multi-Brain Neural Composition for ASI

> **Status:** Iterations 1 & 2 Complete (`7/7` Theorems Verified Passing; `0` Weight Mutations)  
> **Date:** 2026-11-26  
> **Target System:** Lila / ASI (`.asi` Active System Image v2+ multi-brain architecture)

---

## 1. Original Architectural Goal (Multi-Brain `.asi` + Memory Fabric)

We want a **single `.asi` cartridge/runtime** to host **two or more independent, frozen neural parameter sets ("brains")** dedicated to distinct functions:
1. **Base Reasoning / Language Brain:** e.g., `Qwen3.5-0.6B` / `0.8B` (frozen pretrained weights $\theta$).
2. **Memory Fabric (`MEMORY_FABRIC`):** Separate weight-encoded episodic/associative memory subsystem (modeled after the **Ember Diaries** architecture converted into native neural weights $\phi_{\text{mem}}$).
3. **Additional Specialist Brains:** Independent domain-specific weight sets $\phi_{\text{spec}_k}$ (math, code, perception, spatial reasoning, etc.).

**Core Operational Requirement:** During a single unified inference pass, the ASI runtime queries and exchanges internal activations across all active brains simultaneously — collecting reasoning state from the base LLM, querying/reading weight-encoded memory from Memory Fabric, and integrating specialist evidence — **without retraining, merging, or overwriting any brain's original weights** ($\theta' = \theta$, $\phi' = \phi$).

---

## 2. Provenance, Environment & Reproducibility

All experiments are deterministic, implemented in pure `float64` NumPy (zero external ML frameworks), and enforce bit-for-bit parameter immutability via read-only NumPy buffers and SHA-256 weight checksums (`assert_frozen()`).

- **Runtime:** Python `3.12.3`, `numpy 2.5.4` (stdlib only; `/home/ticket/workspaces/lila/environment/.venv/bin/python`)
- **Hardware:** Intel(R) Core(TM) i5-5300U CPU @ 2.30GHz (4 cores, CPU-only)
- **Primary Files:**
  - Formal theorems & derivations: `source/engine/experiments/acna/THEOREMS.md`
  - Pure-NumPy operators & frozen MLP engine: `source/engine/experiments/acna/acna_core.py`
  - Iteration 1 suite (`EXP-01`–`EXP-06`): `source/engine/experiments/acna/run_experiments.py`
  - Iteration 2 suite (`EXP-07`, frozen 2-layer causal Mini-Transformer): `source/engine/experiments/acna/exp07_transformer_composition.py`
  - Raw JSON logs: `source/engine/experiments/acna/results/iter1_results.json`, `source/engine/experiments/acna/results/iter2_results.json`

### Exact Reproduction Commands (WSL)
```bash
# Iteration 1 (EXP-01..06, 54.33s)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/ticket/workspaces/lila/environment/.venv/bin/python \
  /home/ticket/workspaces/lila/source/engine/experiments/acna/run_experiments.py

# Iteration 2 (EXP-07, 24.81s)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/ticket/workspaces/lila/environment/.venv/bin/python \
  /home/ticket/workspaces/lila/source/engine/experiments/acna/exp07_transformer_composition.py
```

---

## 3. Verified Theorems & Empirical Evidence (`EXP-01` through `EXP-07`)

| # | Theorem | Plain-English Principle | Formal Criterion | Observed Metrics (Exact JSON Values) | Immutability & Status |
|---|---|---|---|---|---|
| **1** | **Gauge Non-Identifiability Barrier** (`EXP-01`) | Independently trained models speak different internal coordinate languages ($g \in G$). Direct wiring causes destructive interference. | $\mathbb{E}_{g \sim \text{Haar}}[\langle g z_A, z_B\rangle] = 0$; naive stitch drops $\ge 30$ pp; explicit $g$ preserves $B$ identically. | Native `acc_A = 1.0`, `acc_B = 1.0`; naive stitch `0.385` (`-61.5 pp`); exact signed-perm $O(d)$ output diff `5.33e-15`, gauged self-stitch `0.0725`. | `weights_immutable=true`, **PASS** |
| **2** | **Parallel-Transport Connection & Lipschitz Bound** (`EXP-02`) | Unlabeled shared probes yield a closed-form rotation $Q^* = UV^\top$ or Ridge map $T^*$ aligning frozen spaces; downstream error is bounded by $L_B$; CKA predicts compatibility. | $\|B_{\text{tail}}(Q^* z_A) - B_{\text{tail}}(z_B)\|_2 \le L_B \|Q^* z_A - z_B\|_2$; $\ge 90\%$ recovery; neg CKA flags incompatibility. | Procrustes `1.0` (`1.0x`), Ridge `1.0`, mismatched `48->24` Ridge `1.0` (`1.0x`); `0` Lipschitz violations (`L_B = 2.7272`, mean ratio `0.8391`); `cka_equal = 0.9635` vs independent `cka_negative_control = 0.0161` (`neg_control_stitched_acc = 0.14`). | `weights_immutable=true`, **PASS** |
| **3** | **$GL(d)$-Whitened Relative Coordinate Protocol** (`EXP-03`) | Instead of $O(N^2)$ pairwise translators, models speak via anchor-centered, covariance-whitened cosine similarities to $K$ canonical landmarks. | Invariant under $O(d)$ and approximate $GL(d)$; zero-recalibration cross-architecture transfer $\ge 88\%$; phase jump at $K \approx r$. | `A (tanh)`, `B (ReLU)`, `C (3-layer SiLU)` all native `1.0`; exact $O(d)$ err `4.44e-15`; zero-shot transfer via `A`'s readout at $K=64$: `B = 0.9275` (`0.965` at $K=32$), `C = 1.0`; phase jump `K=2 -> 64`: `+0.60`. | `weights_immutable=true`, **PASS** |
| **4** | **Fisher-Orthogonal Conservation** (`EXP-04`) | Injecting external signals into the base model's predictive Fisher nullspace $\mathcal{P}_\perp = \ker(F_A)$ leaves existing knowledge intact; saturated rank forces direct-sum $Z_A \oplus Z_B$. | $\Delta\mathcal{L}_A \approx \mathbb{E}[g^\top\Delta h] + \frac{1}{2}\mathbb{E}[\Delta h^\top F_A \Delta h]$; $\ge 98\%$ Task 1 retention under $\mathcal{P}_\perp$. | At $\alpha = 5.0$: unprojected drops to `0.7275` while $\mathcal{P}_\perp$ preserves **`1.0`** (`acc2_recoverable = 1.0`); `fisher_pred_rel_err = 0.0661` (`6.61%`); saturated `d=8` (`k=6`) escapes via direct-sum to `0.9967 / 1.0`. | `weights_immutable=true`, **PASS** |
| **5** | **Coupled Dynamical Consensus & Bifurcation** (`EXP-05`) | Two partial-view specialists refine beliefs back-and-forth via adjoint coupling $(Q, Q^\top)$, minimizing Lyapunov free energy $\mathcal{F}$ to a super-additive MAP consensus iff $\rho_{\text{loop}} < 1$. | Monotone $\mathcal{F}^{(t+1)} \le \mathcal{F}^{(t)}$ for $\rho_{\text{loop}} < 1$; $\ge +5$ pp over best single model; divergence at $\rho_{\text{loop}} > 1$. | `acc_A_only = 0.8778`, `acc_B_only = 0.6289` $\to$ coupled single-head **`0.9622`** (`+8.44 pp`); 100% monotone descent for $\alpha \in \{0, 0.25, 0.5, 0.75\}$; blowup at $\alpha=1.15$ (`energy_end = 5.30e6`). | `weights_immutable=true`, **PASS** |
| **6** | **Zero-Holonomy Star Composition & PID Synergy** (`EXP-06`) | Connecting $N$ specialists through one canonical star hub eliminates loop drift ($\delta_{\text{hol}} = 0$); pure cross-factor synergy requires bilinear/cross-attentive fusion $z_A \otimes z_B$. | Star $\delta_{\text{hol}} < 10^{-12}$; $N=4$ scaling; linear fusion fails near chance on pure synergy while bilinear achieves $\ge 90\%$. | Pairwise $\delta_{\text{hol}} = 5.2559$ vs star `7.66e-15`; $N=1\to 4$ scaling: `0.7689 -> 0.9111 -> 0.9733 -> 0.9844`; pure synergy (`MI_A = 0.0078`, `MI_B = 0.0054` bits): linear **`0.522`** vs bilinear **`1.0`**. | `weights_immutable=true`, **PASS** |
| **7** | **Transformer Algorithmic-Boundary & Post-Routing Composition** (`EXP-07`) | Inside active attention routing, Transformers take divergent layer trajectories and positional gauges; after routing completes, streams converge linearly and compose cleanly. | Naive stitch collapses; per-pos mid-cut beats pooled while low CKA predicts partial recovery; post-routing $\ge 95\%$ (`24->24` & `24->32`); specialist fusion $\ge 95\%$. | Native `Ta=1.0`, `Tb=1.0`, `Tc32=0.9952`; mid-cut Block 0: naive `0.0433`, pooled CKA `0.0994` (`Procrustes=0.3462`, `Ridge=0.5481`) vs per-pos CKA `0.3127` (`Ridge=0.6683`); post-routing Block 1: naive `0.0962`, CKA **`0.7941`**, Procrustes **`0.9952`**, Ridge **`0.9904`**, mismatched `24->32` **`1.0`**; specialist bilinear (`T_val=0.9904`, `T_mod=1.0`, ceiling `0.4952`) **`0.9808`**. | `weights_immutable=true`, **PASS** |

---

## 4. Falsification & Iteration Audit Trail (Paper Integrity Log)

Three real negative/failure findings during experimentation forced genuine refinements to the theory rather than post-hoc tuning:

1. **Disproved Naive Relative Coordinates Across Activations (Iteration 1 $\to$ 1.6, Theorem 3):**
   - *Failure observed:* Uncentered cosine relative coordinates failed across `tanh` $\leftrightarrow$ `ReLU` (`0.385` accuracy) because `ReLU` outputs lie strictly in the positive orthant cone $\mathbb{R}_+^d$.
   - *Fix & verification:* Mean-centering lifted `ReLU` transfer to `0.745`, and **anchor-covariance whitening** upgraded exact invariance from $O(d)$ to approximate $GL(d)$, lifting zero-shot `ReLU` transfer to **`0.9275`** (`0.965` at $K=32$) and `SiLU` to **`1.0000`**.
2. **Identified Shared-Input CKA False Positive (Iteration 1 $\to$ 1.5, Theorem 2):**
   - *Failure observed:* A network trained on the *same inputs* $X$ with shuffled random labels retained `CKA = 0.7304` at Layer 1 due to shared input covariance even though Procrustes stitching collapsed (`0.1475`).
   - *Implication:* Compatibility gating for `.asi` modules must measure **independent-input or Fisher/output-weighted CKA** (`0.0161` on independent tasks) plus transport residual energy, not raw shared-input CKA alone.
3. **Disproved Naive Mid-Circuit Transformer Stitching (Iteration 2 $\to$ 2.5, Theorem 7):**
   - *Failure observed:* Splicing Block 0 of frozen 2-layer causal Transformer `Ta` into Block 1 of `Tb` via position-pooled Procrustes/Ridge collapsed to `0.3462` / `0.5481` (`CKA = 0.0994`); even per-position Ridge only reached `0.6683` (`per-pos CKA = 0.3127`), because attention heads across blocks solve routing via non-unique intermediate sub-circuits.
   - *Discovery:* Once routing completes at Block 1, representations converge linearly (`CKA = 0.7941`), recovering **`0.9952`** (`24->24`) and **`1.0000`** (`24->32`), while specialist cross-fusion reached **`0.9808`**.

---

## 5. Iteration 3 (`EXP-09`): Multi-Brain `.asi` C Orchestrator + Live Memory Fabric

- **Artifacts & Reproduction:**
  - Machine-direct C orchestrator: [asi_orchestrator.c](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/acna/asi_orchestrator.c) $\to$ compiled `libasi_orch.so` (`gcc -O3 -Wall -Wextra -Werror`)
  - Packed binary cartridge (`152,036` bytes): [multi_brain_ember.asi](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/acna/results/multi_brain_ember.asi)
  - Benchmark & results: [exp09_multi_brain_asi_orchestrator.py](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/acna/exp09_multi_brain_asi_orchestrator.py) | [iter3_exp09_results.json](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/acna/results/iter3_exp09_results.json)
  ```bash
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/ticket/workspaces/lila/environment/.venv/bin/python \
    /home/ticket/workspaces/lila/source/engine/experiments/acna/exp09_multi_brain_asi_orchestrator.py
  ```

### Summary of Verified Measurements (`PASS`, `85.749s`)

1. **C Binary `.asi` v2 Validation & Security Policy (`ASI_V2_PLAN.md`):**
   - Clean declarative cartridge (`ORCH_TABLE` + `BRAIN_WEIGHTS` + `ACNA_BRIDGES` + `MEMORY_FABRIC` + `SIGNATURE`): **`ASI_OK (0)`**
   - 1-byte tamper rejected: **`-5` (`ASI_ERR_CHECKSUM`)**
   - Injected `BYTECODE (99)` section rejected: **`-6` (`ASI_ERR_FORBIDDEN_BYTECODE`)**
2. **Multi-Brain Context-Tip Probing, Verification Gate & Bilinear Synergy (3 Frozen Brains: `tanh 48`, `silu 32`, `relu 40`):**
   - **Scenario 1 (`100` General Lead queries):** Lead Solo `1.00` $\to$ C Orchestrator **`1.00`** (`0` interference)
   - **Scenario 2 (`100` Specialist-A & Specialist-B queries):** Lead Solo `0.14` $\to$ C Orchestrator **`1.00`** (`spA = 1.00`, `spB = 1.00`)
   - **Scenario 3 (`100` Cross-Brain Complementary Synergy queries):** Best Single Brain `0.30` $\to$ C Bilinear Synergy **`0.97`**
   - **Scenario 4 (`50` Poisoned Secondary Brain Attacks):** Naive Averaging `0.00` $\to$ C Verification Gate **`1.00`** (`50/50` poisoned secondary outputs rejected)
3. **C Memory Fabric Kernels & Live Ember Selective Write-Back:**
   - **Scenario 5 (`100` Memory Fabric Read/Safety queries):** `25/25` Hard Rooms (`0.0` cross-room leakage via `asi_room_masked_recall`); `25/25` Conflict Detection (`0%` centroid hallucination); `25/25` Cold Poisoned $U=0$ Recovery via C `asi_ladc_heat_step` (max diff vs Python/Rust **`1.11e-16`**); `25/25` 2-hop Pairing Matrix + 10,000h Failure Inhibition.
   - **Scenario 6 (`50` Selective Write-Backs):** `25/25` promoted discoveries enter under **ELLA** strictly as `PROVISIONAL` (`0.95` confidence does not bypass **ELLA**) and flip to `VERIFIED` after 2nd independent brain confirmation, with **`25/25`** immediate recall; `25/25` failures persist in the zero-decay Failure bank and inhibit at `10,000h`.
   - **Immutability (`SHA-256`):** All `3` brain weight hashes and all pre-existing committed Memory Fabric rows remained bit-for-bit identical after all writes.

### Native ASI Scope Boundary (Honest Audit)
- `libasi_orch.so` ([`asi_orchestrator.c`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/acna/asi_orchestrator.c)) is a standalone C11 prototype inside `source/engine/experiments/acna/` invoked via Python `ctypes`, **not** yet integrated into Lila's production `.asi` runtime loader.
- Only 3 Memory Fabric kernels execute in C (`asi_room_masked_recall` with Python-supplied `decay_bias`, `asi_ladc_heat_step`, and dense `asi_pairing_select` without SHA-256 tie-break/budget checks); Ebbinghaus decay, ELLA, FUR, `FAILURE` checks, proposal promotion, conflict energy (`TR-CE`), and `H-MoP-LTM` run on the Python side of `exp09`. Cartridge validation uses `FNV-1a64` rather than Ember's canonical `SHA-256`. See [`ARCHITECTURAL_MIGRATION_AUDIT.md`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/paper/ARCHITECTURAL_MIGRATION_AUDIT.md).

