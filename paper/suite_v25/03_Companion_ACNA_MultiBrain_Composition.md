# Companion Paper: Parameter-Preserving Multi-Brain `.asi` Composition (`ACNA`) — Formal Theorems, Proofs, and Empirical Verification

**Suite Index:** [00_PAPER_SUITE_INDEX.md](file:///home/ticket/workspaces/lila/source/paper/suite_v25/00_PAPER_SUITE_INDEX.md)  
**Primary Status Tag:** **`[THEORY / TOY VERIFIED]`** *(ACNA Iterations 1 & 2 (`EXP-01`–`EXP-07`), pure `float64` NumPy; NOT yet integrated into live C11 `liblila_asi.so`, where V8 `ASI_SEC_PAIRING` (`[IMPLEMENTED & VERIFIED]`) realizes the cross-architecture projection half of the vision.)*

---

## 1. Problem Statement & Core Invariants

Classical multi-model composition relies on weight averaging (requiring shared initialization), LoRA merging (altering runtime weights), or gradient backprop fine-tuning (risking catastrophic forgetting and breaking cryptographic cartridge seals). **ACNA (ASI Composable Neural Architecture)** studies a stricter regime aligned with signed, mmap-backed `.asi` / `.asiv` cartridges:

> **Parameter-Preservation Invariant:** Given two or more independently trained, frozen neural modules $A_\theta = A_{\text{tail}} \circ A_{\text{head}}$ and $B_\phi = B_{\text{tail}} \circ B_{\text{head}}$ with immutable parameter hashes ($\theta' = \theta$, $\phi' = \phi$), construct a **training-free communication operator** $\mathcal{I} : Z_A \times Z_B \to Z_C$ strictly at runtime from unlabeled anchor probes $\mathcal{D}_{\text{anc}} = \{(x_i, y_i)\}_{i=1}^m$ via closed-form geometric, Fisher-spectral, or dynamical consensus laws.

Applications to `.asi` include composing a frozen reasoning LLM (`Qwen3.5`), an episodic weight-encoded **Memory Fabric** (`MEMORY_FABRIC`, e.g., neuralized Ember Diaries), and domain specialists without mutating base model weights or invalidating `ASI_SEC_SIGNATURE` digests.

---

## 2. Formal Mathematical Theorems (`Theorems 1–7`)

Primary statements follow [THEOREMS.md](file:///home/ticket/workspaces/lila/source/engine/experiments/acna/THEOREMS.md).

### 2.1 Theorem 1 — Gauge Non-Identifiability Barrier (Fiber Symmetry Theorem)
Let intermediate activations of $A_\theta$ and $B_\phi$ admit an internal gauge symmetry group $G$ (e.g., orthogonal $O(d)$ or permutation-scaling $P \rtimes D_+$) such that transforming adjacent layer weights $(W_\ell, W_{\ell+1}) \mapsto (W_\ell g^\top, g W_{\ell+1})$ leaves end-to-end network outputs identical: $B_{\phi_g}(x) = B_\phi(x)$ for all $x, g \in G$. For independently initialized networks drawn with Haar-random basis element $g \sim \mu_{O(d)}$:
$$\mathbb{E}_{g \sim \text{Haar}(O(d))}\big[\langle g z_A, z_B \rangle\big] = 0, \qquad \mathrm{Var}_{g \sim \text{Haar}(O(d))}\big[\langle g z_A, z_B \rangle\big] = \frac{\|z_A\|_2^2 \|z_B\|_2^2}{d}.$$
Direct stitching $B_{\text{tail}}(A_{\text{head}}(x))$ and naive coordinate addition $z_A + z_B$ therefore suffer destructive interference with probability $1 - O(e^{-c d})$, dropping accuracy toward chance even between functionally identical models.

### 2.2 Theorem 2 — Parallel-Transport Connection & Lipschitz Error Bound
Given centered unlabeled anchor matrices $\tilde{Z}_A \in \mathbb{R}^{m \times d_A}$ and $\tilde{Z}_B \in \mathbb{R}^{m \times d_B}$ with cross-covariance $C_{AB} = \tilde{Z}_A^\top \tilde{Z}_B = U \Sigma V^\top$:
1. **Minimal-Action Orthogonal Transport ($d_A = d_B$):** The Procrustes objective $E_{\text{trans}}(Q) = \frac{1}{2}\|\tilde{Z}_A Q - \tilde{Z}_B\|_F^2$ over $Q \in O(d)$ attains exact global minimum $Q^* = U V^\top$ with minimum energy $\frac{1}{2}(\|\tilde{Z}_A\|_F^2 + \|\tilde{Z}_B\|_F^2) - \mathrm{Tr}(\Sigma)$.
2. **Tikhonov Affine Transport ($d_A \neq d_B$):** Minimizing $\frac{1}{2}\|\tilde{Z}_A T - \tilde{Z}_B\|_F^2 + \frac{\lambda}{2}\|T\|_F^2$ gives closed form $T^* = (\tilde{Z}_A^\top \tilde{Z}_A + \lambda I_{d_A})^{-1} \tilde{Z}_A^\top \tilde{Z}_B$.
3. **Lipschitz Susceptibility Bound:** For tail Lipschitz constant $L_B = \mathrm{Lip}(B_{\text{tail}}) \le \prod_{j>\ell} \|W_j^{(B)}\|_2 \cdot L_\sigma$,
   $$\big\|B_{\text{tail}}(\mu_B + Q^*(z_A(x) - \mu_A)) - B_{\text{tail}}(z_B(x))\big\|_2 \le L_B \big\|(\mu_B + Q^*(z_A(x) - \mu_A)) - z_B(x)\big\|_2.$$
4. **Spectral Compatibility Gate (Centered Linear CKA):** High $\mathrm{CKA}(\tilde{Z}_A, \tilde{Z}_B) = \|\tilde{Z}_A^\top \tilde{Z}_B\|_F^2 / (\|\tilde{Z}_A^\top \tilde{Z}_A\|_F \|\tilde{Z}_B^\top \tilde{Z}_B\|_F)$ predicts recoverability, while near-zero independent CKA predicts failure.

### 2.3 Theorem 3 — $GL(d)$-Whitened Relative Coordinate Protocol
Given $K$ fixed anchor inputs $\mathcal{A} = \{a_1, \dots, a_K\}$ with anchor mean $\mu_M$ and regularized anchor covariance $C_M = \frac{1}{K}\tilde{Z}_{M,\text{anc}}^\top \tilde{Z}_{M,\text{anc}} + \epsilon \lambda_{\max} I_{d_M}$, define the anchor-whitened spherical relative vector:
$$w_M(x) = C_M^{-1/2}(z_M(x) - \mu_M), \qquad [\Phi_M(x)]_k = \left\langle \frac{w_M(x)}{\|w_M(x)\|_2}, \frac{w_M(a_k)}{\|w_M(a_k)\|_2} \right\rangle.$$
Then $[\Phi_{g \cdot M}(x)]_k = [\Phi_M(x)]_k$ identically for all $g \in O(d_M)$, covariance whitening removes anisotropic scaling and activation cones ($\mathrm{ReLU}$ positive orthant vs. $\tanh$/$\mathrm{SiLU}$) up to Tikhonov floor $\epsilon$, accuracy transitions sharply once $K$ spans the intrinsic concept dimension $r$, and $N$-model composition requires $O(N)$ maps instead of $O(N^2)$.

### 2.4 Theorem 4 — Fisher-Orthogonal Non-Destructive Conservation
When injecting specialist signal $\Delta h = \alpha \mathcal{T}(z_B)$ into frozen base activation $h_A$ with predictive Gauss-Newton Activation Fisher Matrix $F_A = \mathbb{E}[\sum_c p(c|x) g_c g_c^\top] = V \Lambda V^\top$, projecting onto the rank-$(d_A-k)$ null/low-curvature projector $\mathcal{P}_\perp = V_\perp V_\perp^\top = I_{d_A} - V_\parallel V_\parallel^\top$ bounds quadratic task loss degradation by
$$\Delta \mathcal{L}_A \approx \frac{1}{2}\mathbb{E}[\Delta h_\perp^\top F_A \Delta h_\perp] \le \frac{1}{2}\lambda_{k+1}(F_A)\,\mathbb{E}[\|\Delta h\|_2^2].$$
When Base Task $A$ saturates the representation ($k \approx d_A$, $\lambda_{d_A} \gg 0$), non-destructive preservation inside $Z_A$ hits a hard rank ceiling, forcing lift to the orthogonal direct-sum fiber $Z_A \oplus Z_B$ where $F_A|_{Z_B} \equiv 0$.

### 2.5 Theorem 5 — Coupled Dynamical Consensus, Lyapunov Free Energy & Bifurcation
Coupling partial-view frozen beliefs $z_A^{(0)}, z_B^{(0)}$ via $(Q, Q^\top)$ under relaxation $\alpha \in (0, 1)$, $z_A^{(t+1)} = (1-\alpha)z_A^{(0)} + \alpha Q^\top z_B^{(t)}$ and $z_B^{(t+1)} = (1-\alpha)z_B^{(0)} + \alpha Q z_A^{(t)}$, minimizes the quadratic free energy $\mathcal{F}(z_A, z_B) = \frac{1}{2}\|z_A - z_A^{(0)}\|_2^2 + \frac{1}{2}\|z_B - z_B^{(0)}\|_2^2 + \frac{\gamma}{2}\|Q^\top z_B - z_A\|_2^2$ ($\alpha = \gamma/(1+\gamma)$). Its spectral loop gain is $\rho_{\text{loop}} = \alpha \|Q^\top\|_2 \|Q\|_2 = \alpha$:
- For $\rho_{\text{loop}} < 1$: guaranteed contraction and monotonic Lyapunov descent $\mathcal{F}^{(t+1)} \le \mathcal{F}^{(t)}$ to the exact Gaussian MAP fused estimator $z_A^*$.
- For $\rho_{\text{loop}} > 1$: pitchfork/oscillatory instability bifurcation with $\rho_{\text{loop}}^t$ exponential divergence.

### 2.6 Theorem 6 — Zero-Holonomy Star Composition & PID Bilinear Synergy
1. **Holonomy Defect:** Finite-sample pairwise Procrustes maps exhibit non-zero closed-loop curvature $\delta_{\text{hol}}(i,j,k) = \|Q_{i\to k} - Q_{j\to k} Q_{i\to j}\|_F > 0$. Inducing transitions from one canonical hub $Z_*$ ($Q_{i\to j}^{\text{star}} := Q_{j\to *}^\top Q_{i\to *}$) forces $\delta_{\text{hol}}^{\text{star}} = 0$ identically.
2. **PID Synergy Necessity:** When Task $Y$ has pure Partial Information Decomposition synergy ($I(Y; Z_A) = I(Y; Z_B) = 0$ while $I(Y; Z_A, Z_B) > 0$), any linear/additive fusion $W_A z_A + W_B z_B$ cannot beat chance; closed-form ridge readout over bilinear interaction $z_A \otimes z_B$ solves the multiplicative cross-term cleanly with frozen encoders.

### 2.7 Theorem 7 — Transformer Algorithmic-Boundary & Post-Routing Composition
In multi-layer causal Transformers, self-attention is a bilinear $QK^\top$ softmax circuit:
1. **Mid-Routing Obstruction & Positional Gauge Heterogeneity:** Inside active routing (e.g., Block $0 \to 1$), distinct token positions occupy incompatible subspaces ($\text{CKA}_{\text{pooled}} \ll \text{CKA}_{\text{per-pos}}$), and blocks allocate lookup vs classification heterogeneously across models, keeping mid-circuit CKA low and stitching incomplete.
2. **Post-Routing Representational Convergence:** Once attention routing finishes (Block 1 output stream), representations converge linearly ($\text{CKA} \gg 0.5$) up to an internal gauge, allowing Procrustes $Q^*$, mismatched-width Ridge $T^*$, and frozen bilinear $z_A \otimes z_B$ composition to recover $\ge 95\%$ accuracy.

---

## 3. Experimental Validation (`EXP-01`–`EXP-07`, Pure `float64` NumPy)

All experiments enforce bit-for-bit weight immutability via `arr.flags.writeable = False` and SHA-256 verification (`assert_frozen()`) in [acna_core.py](file:///home/ticket/workspaces/lila/source/engine/experiments/acna/acna_core.py), [run_experiments.py](file:///home/ticket/workspaces/lila/source/engine/experiments/acna/run_experiments.py), and [exp07_transformer_composition.py](file:///home/ticket/workspaces/lila/source/engine/experiments/acna/exp07_transformer_composition.py). Runtime: `54.325 s` (Iteration 1, [iter1_results.json](file:///home/ticket/workspaces/lila/source/engine/experiments/acna/results/iter1_results.json)) and `24.814 s` (Iteration 2, [iter2_results.json](file:///home/ticket/workspaces/lila/source/engine/experiments/acna/results/iter2_results.json)).

| Exp | Architecture & Setup | Key Observed Metrics (Exact JSON Values) | Verification |
| :--- | :--- | :--- | :--- |
| **`EXP-01`** | `FrozenMLP` (`O(d)` gauge + naive stitch) | `acc_A = 1.0`, `acc_B = 1.0`, `naive_stitch_acc = 0.385` (`-61.5 pp`), `exact_gauge_output_diff = 5.33e-15`, `gauged_self_stitch_acc = 0.0725`, `mean_cosine_haar = -0.2549` | `PASS`, immutable |
| **`EXP-02`** | `FrozenMLP` equal (`48->48`) & mismatched (`48->24`) + neg control | `procrustes_acc = 1.0`, `ridge_equal_acc = 1.0`, `mismatched_ridge_acc = 1.0`, `cka_equal = 0.9635` vs `cka_negative_control = 0.0161` (`neg_acc = 0.14`), `tail_lipschitz_L_B = 2.7272`, `lipschitz_violations = 0` | `PASS`, immutable |
| **`EXP-03`** | Cross-architecture `A(tanh)`, `B(ReLU)`, `C(3L SiLU)`, `r=8`, `K=2..64` | `exact_Od_invariance_max_err = 4.44e-15`; zero-shot transfer at `K=64`: `B = 0.9275` (`0.965` at `K=32`), `C = 1.0`; `phase_transition_gain_K2_to_K64 = +0.60` (`B: 0.3275->0.965`, `C: 0.2425->1.0`) | `PASS`, immutable |
| **`EXP-04`** | `FrozenMLP` predictive Fisher $\mathcal{P}_\perp$ (`k=2/48`, `eig_ratio=23,956.45`) + saturated `d=8` | At $\alpha=5.0$: unprojected `0.7275` vs $\mathcal{P}_\perp$ **`1.0`** (`acc2 = 1.0`); `small_alpha_actual_dL = 0.00045` vs `pred = 0.00042` (`6.61%` err); saturated `k=6/8` direct-sum **`0.9967 / 1.0`** | `PASS`, immutable |
| **`EXP-05`** | Coupled partial-view `FrozenMLP` across $\alpha \in [0, 1.15]$ | `acc_A_only = 0.8778`, `acc_B_only = 0.6289` $\to$ coupled single-head **`0.9622`** (`+8.44 pp`); `monotone_descent = true` for $\alpha \le 0.75$ (`26.633 -> 3.8047`); blowup at $\alpha=1.15$ (`5,295,485.578`) | `PASS`, immutable |
| **`EXP-06`** | 4-view `FrozenMLP` star + PID XOR/parity synergy | `holonomy_pairwise_fro = 5.2559` vs `holonomy_star_fro = 7.66e-15`; `N=1..4` scaling: `0.7689 -> 0.9111 -> 0.9733 -> 0.9844`; PID (`MI_A=0.0078`, `MI_B=0.0054` bits): linear **`0.522`** vs bilinear **`1.0`** | `PASS`, immutable |
| **`EXP-07`** | 2-layer causal `FrozenMiniTransformer` (`seq=6, V=12, 560/208 split`, `d=24,32`) | Native `Ta=1.0`, `Tb=1.0`, `Tc32=0.9952`; mid Block 0: naive `0.0433`, pooled CKA `0.0994` (`Proc=0.3462, Ridge=0.5481`) vs per-pos CKA `0.3127` (`Ridge=0.6683`); post Block 1: naive `0.0962`, CKA **`0.7941`**, Proc **`0.9952`**, Ridge **`0.9904`**, `24->32` **`1.0`**; specialist (`T_val=0.9904, T_mod=1.0`, ceiling `0.4952`) bilinear **`0.9808`** | `PASS`, immutable |

---

## 4. Three Empirical Falsifications & Refinement History

Rigorous testing forced three honest rejections that reshaped ACNA before `EXP-07` ([ACNA_RESEARCH_RECORD.md](file:///home/ticket/workspaces/lila/source/paper/research/ACNA_RESEARCH_RECORD.md)):
1. **Uncentered Cosine Relative Coordinates Failed Across `tanh` $\leftrightarrow$ `ReLU`:** Raw positive-orthant $\mathrm{ReLU}$ activations collapsed relative transfer to `0.385`. Mean centering lifted transfer to `0.745`, and anchor-covariance whitening $C_M^{-1/2}$ elevated symmetry to $GL(d)$, reaching `0.9275` (`K=64`) / `0.965` (`K=32`) on `ReLU` and `1.0` on `SiLU`.
2. **Shared-Input CKA Produced False Positives:** Models trained on *identical inputs* $X$ with randomized labels still yielded high `CKA = 0.7304` despite stitching collapsing to `0.1475`. Independent-input evaluation dropped negative-control CKA to `0.0161` (`neg_acc = 0.14`). Compatibility checks must therefore pair CKA with task-sensitivity/transport residuals.
3. **Mid-Circuit Transformer Stitching Failed (`0.346–0.668`):** Unlike MLPs (`CKA = 0.9635`), splicing Block 0 of a causal Transformer collapsed (`0.3462` pooled Procrustes, `0.6683` per-position Ridge), validating Theorem 7's prediction that linear alignment holds cleanly only **post-routing** (`Block 1`, `CKA = 0.7941`, `0.9952–1.000` recovery).

---

## 5. Relation to V8 `ASI_SEC_PAIRING` & Future Multi-Brain `.asi` Bus

1. **Production Projection Realization (`ASI_SEC_PAIRING`, V8):** While ACNA computes closed-form linear/bilinear operators without gradients, ASI v2.5 V8 (`asi_pairing.h/.c`) already institutionalizes ACNA's **parameter-preservation principle** (`ASI_SEC_VISION` unchanged bit-for-bit, external bridge isolated in `ASIP0001` with cryptographic SHA-256 locks and fail-closed validation) for cross-architecture vision-to-LLM pairing.
2. **ACNA Roadmap (`EXP-08` & `.asi` Bus `[DESIGN ONLY]`):** Adding pre-flight $\text{CKA} \ge 0.65$ gates, canonical star hubs ($\delta_{\text{hol}}=0$), Fisher-nullspace $\mathcal{P}_\perp$ / direct-sum $Z_A \oplus Z_B$ slots for `MEMORY_FABRIC` (Ember Diaries weights $\phi_{\text{mem}}$), and damped $\rho_{\text{loop}} < 1$ feedback bridges awaits Iteration 3 (`EXP-08`) validation before any C11 promotion.
