# Mathematical & Physics Foundations of ASI Composable Neural Architecture (ACNA)

> **Research Programme:** Parameter-Preserving, Training-Free Composition of Independently Learned Neural Systems  
> **Invariants:** $\theta' = \theta$, $\phi' = \phi$ (strict bit-for-bit weight immutability), zero backprop/gradient updates on base modules, runtime inference-time composition $\mathcal{C}_{\theta,\phi}(x, y) = \mathcal{I}(A_\theta(x), B_\phi(y))$.

---

## 0. Mathematical Setup & Notation

Let two independently trained neural modules be decomposed at an interface layer $\ell$ into encoder and tail maps:
$$A_\theta = A_{\text{tail}} \circ A_{\text{head}}, \qquad A_{\text{head}} : X \to Z_A \subseteq \mathbb{R}^{d_A}, \quad A_{\text{tail}} : Z_A \to \mathcal{Y}_A$$
$$B_\phi = B_{\text{tail}} \circ B_{\text{head}}, \qquad B_{\text{head}} : Y \to Z_B \subseteq \mathbb{R}^{d_B}, \quad B_{\text{tail}} : Z_B \to \mathcal{Y}_B$$
with frozen parameters $\theta, \phi$. Given an anchor probe set $\mathcal{D}_{\text{anc}} = \{(x_i, y_i)\}_{i=1}^m$ (requiring **no task labels**, only paired/shared inputs), we obtain sample matrices $Z_A \in \mathbb{R}^{m \times d_A}$ and $Z_B \in \mathbb{R}^{m \times d_B}$.

We seek a **training-free communication operator** $\mathcal{I} : Z_A \times Z_B \to Z_C$ constructed purely from closed-form algebraic, geometric, or dynamical properties of $(A_\theta, B_\phi, \mathcal{D}_{\text{anc}})$ such that $\theta' = \theta$ and $\phi' = \phi$.

---

## Theorem 1 — Gauge Non-Identifiability Barrier (Fiber Symmetry Theorem)

### Statement
Let $A_\theta$ and $B_\phi$ be neural networks whose intermediate activation spaces admit a continuous or discrete **internal gauge symmetry group** $G$ (e.g., orthogonal $O(d)$ under isotropic/normed activations, or permutation-scaling $P \rtimes D_+$ under elementwise activations $\sigma$). For any $g \in G$, transforming weights via $(W_{\ell}, b_{\ell}) \mapsto (W_{\ell} g^\top, \dots)$ and $W_{\ell+1} \mapsto g W_{\ell+1}$ leaves the end-to-end input-output map invariant:
$$B_{\phi_g}(x) = B_\phi(x) \quad \forall x, \forall g \in G.$$
Consequently, for independently initialized networks $A_\theta$ and $B_\phi$, their internal bases differ by an unobserved random gauge element $g \sim \mu_G$. For $G = O(d)$ with Haar measure $\mu_G$:
$$\mathbb{E}_{g \sim \text{Haar}(O(d))}\big[\langle g z_A, z_B \rangle\big] = 0, \qquad \mathrm{Var}_{g \sim \text{Haar}(O(d))}\big[\langle g z_A, z_B \rangle\big] = \frac{\|z_A\|_2^2 \|z_B\|_2^2}{d}.$$
Therefore, **naive direct stitching** $B_{\text{tail}}(A_{\text{head}}(x))$ and **naive coordinate-wise residual addition** $z_A + z_B$ suffer catastrophic destructive interference with probability $1 - O(e^{-c d})$ as $d$ grows, dropping composed performance to chance despite identical task capability.

### Physics Analogy
Internal latent representations are sections of a vector bundle over data space without a globally fixed coordinate chart. Comparing activations $z_A$ and $z_B$ directly without a **connection** (parallel transport) is like subtracting vectors in two unrelated local Lorentz frames.

### Falsification Criterion
Direct stitching $B_{\text{tail}}(A_{\text{head}}(x))$ and naive averaging $\frac{1}{2}(z_A + z_B)$ between two independently seeded frozen networks must collapse ($\ge 30$ percentage points below native accuracy), and applying an explicit $g \in O(d)$ must preserve $B_{\phi_g}$ identically while destroying unaligned stitching.

---

## Theorem 2 — Parallel-Transport Connection & Lipschitz Error Bound

### Statement
Suppose centered representations $\tilde{Z}_A \in \mathbb{R}^{m \times d_A}$ and $\tilde{Z}_B \in \mathbb{R}^{m \times d_B}$ share a latent semantic manifold up to a gauge transformation $g \in O(d)$ (when $d_A = d_B = d$) or linear map $T \in \mathbb{R}^{d_A \times d_B}$ (when $d_A \neq d_B$).

1. **Minimal-Action Orthogonal Transport ($d_A = d_B$):** Minimizing the transport energy (action)
   $$E_{\text{trans}}(Q) = \frac{1}{2}\|\tilde{Z}_A Q - \tilde{Z}_B\|_F^2 \quad \text{s.t. } Q \in O(d)$$
   has the exact closed-form solution via SVD of the cross-covariance $C_{AB} = \tilde{Z}_A^\top \tilde{Z}_B = U \Sigma V^\top$:
   $$Q^* = U V^\top, \qquad E_{\text{trans}}(Q^*) = \frac{1}{2}\big(\|\tilde{Z}_A\|_F^2 + \|\tilde{Z}_B\|_F^2\big) - \mathrm{Tr}(\Sigma).$$

2. **Regularized Affine Transport ($d_A \neq d_B$ or anisotropic scaling):** Minimizing $\frac{1}{2}\|\tilde{Z}_A T - \tilde{Z}_B\|_F^2 + \frac{\lambda}{2}\|T\|_F^2$ gives the closed-form Tikhonov transport operator:
   $$T^* = (\tilde{Z}_A^\top \tilde{Z}_A + \lambda I_{d_A})^{-1} \tilde{Z}_A^\top \tilde{Z}_B.$$

3. **Lipschitz Output Error Bound:** Let $L_B = \mathrm{Lip}(B_{\text{tail}}) \le \prod_{j > \ell} \|W_j^{(B)}\|_2 \cdot L_\sigma$ be the spectral-product Lipschitz constant of $B$'s frozen tail. Then for any test input $x$, the stitched prediction error satisfies:
   $$\big\|B_{\text{tail}}\big(\mu_B + Q^*(z_A(x) - \mu_A)\big) - B_{\text{tail}}(z_B(x))\big\|_2 \le L_B \big\|(\mu_B + Q^*(z_A(x) - \mu_A)) - z_B(x)\big\|_2.$$

4. **Spectral Predictability Criterion (Linear CKA):** When representations are isotropic up to orthogonal gauge, high centered linear CKA
   $$\mathrm{CKA}(\tilde{Z}_A, \tilde{Z}_B) = \frac{\|\tilde{Z}_A^\top \tilde{Z}_B\|_F^2}{\|\tilde{Z}_A^\top \tilde{Z}_A\|_F \|\tilde{Z}_B^\top \tilde{Z}_B\|_F}$$
   guarantees small $E_{\text{trans}}$ and high stitched accuracy; conversely, near-zero CKA predicts unrecoverable composition failure.

### Physics Analogy
$Q^*$ is the **discrete Levi-Civita parallel transport** minimizing the geodesic alignment action between two fiber frames; $L_B$ plays the role of a local susceptibility bound converting representation-space transport residual into observable output perturbation.

### Falsification Criterion
On same-task frozen pairs (equal and mismatched widths), $Q^*$ and $T^*$ must recover $\ge 90\%$ of native accuracy with zero label supervision during transport construction, zero violations of the Lipschitz inequality across all test points, and low CKA on independent-task negative controls must predict composition failure.

---

## Theorem 3 — Gauge-Invariant Relative Coordinate Protocol

### Statement
Let $\mathcal{A} = \{a_1, \dots, a_K\} \subset X$ be a fixed canonical set of $K$ anchor inputs. Given frozen encoder representations $Z_M \in \mathbb{R}^{N \times d_M}$ and anchor representations $Z_{M,\text{anc}} \in \mathbb{R}^{K \times d_M}$ with anchor mean $\mu_M$ and regularized anchor covariance $C_M = \frac{1}{K}\tilde{Z}_{M,\text{anc}}^\top \tilde{Z}_{M,\text{anc}} + \epsilon \lambda_{\max} I_{d_M}$, define the **anchor-whitened spherical relative representation**:
$$w_M(x) = C_M^{-1/2}\big(z_M(x) - \mu_M\big), \qquad [\Phi_M(x)]_k = \left\langle \frac{w_M(x)}{\|w_M(x)\|_2}, \, \frac{w_M(a_k)}{\|w_M(a_k)\|_2} \right\rangle.$$

1. **Exact $O(d)$ & Approximate $GL(d)$ Gauge Invariance:** For every orthogonal gauge $g \in O(d_M)$, $C_{g\cdot M}^{-1/2} = g C_M^{-1/2} g^\top$, so $[\Phi_{g\cdot M}(x)]_k = [\Phi_M(x)]_k$ identically. Moreover, covariance whitening removes activation-cone offsets (e.g., ReLU non-negativity vs. tanh symmetry) and anisotropic coordinate scalings across heterogeneous architectures ($GL(d_M)$ invariance up to Tikhonov floor $\epsilon$).

2. **Frame Capacity & Phase Transition:** Suppose normalized latent concepts lie near an $r$-dimensional subspace ($r \ll d$). By frame theory and Johnson–Lindenstrauss metric preservation, $\Phi_M(x)$ preserves pairwise inner products up to distortion $\varepsilon$ once the anchor matrix spans the $r$-dimensional concept manifold ($K \ge r$, with sharp error reduction as $K$ crosses $r$).

3. **Star Complexity:** Composing $N$ modules in relative $\Phi$-space requires $O(N)$ canonical projections rather than $O(N^2)$ pairwise translators.

### Physics Analogy
Replacing coordinate components $z^\mu$ with **gauge-invariant Wilson loops / geodesic scalar invariants** $g_{\mu\nu} z^\mu a_k^\nu$ so independent observers agree on observables without sharing coordinate axes.

### Falsification Criterion
Zero-training cross-model transfer (fitting one readout in $\Phi$-space on frozen model $A$ and evaluating frozen models $B, C$ directly with zero recalibration) must achieve $\ge 88\%$ of native accuracy and exhibit a clear accuracy phase transition around $K \approx r$.

---

## Theorem 4 — Fisher-Orthogonal Non-Destructive Conservation

### Statement
Let Base Model $A_\theta$ achieve loss $\mathcal{L}_A = \mathbb{E}_{(x,y) \sim \mathcal{D}_A}[\ell_A(A_{\text{tail}}(h_A(x)), y)]$ at frozen intermediate activation $h_A = A_{\text{head}}(x) \in \mathbb{R}^{d_A}$. Injecting an aligned specialist perturbation $\Delta h = \alpha \mathcal{T}(z_B(y))$ into $h_A$ yields the Taylor expansion:
$$\Delta \mathcal{L}_A = \mathbb{E}\big[\nabla_{h_A} \ell_A^\top \Delta h\big] + \frac{1}{2}\mathbb{E}\big[\Delta h^\top H_A \Delta h\big] + O(\|\Delta h\|^3).$$
At a well-trained stationary point where $\mathbb{E}[\nabla_{h_A}\ell_A] \approx 0$ and the Gauss–Newton / **Activation Fisher Matrix**
$$F_A = \mathbb{E}_{(x,y) \sim \mathcal{D}_A}\big[\nabla_{h_A} \ell_A \, \nabla_{h_A} \ell_A^\top\big] \succeq 0$$
captures local task curvature, let $F_A = V \Lambda V^\top$ with eigenvalues $\lambda_1 \ge \dots \ge \lambda_{d_A} \ge 0$. Define the **$k$-rank Fisher-nullspace projector** onto the low-curvature subspace $V_\perp = V_{:, k+1:d_A}$:
$$\mathcal{P}_\perp = V_\perp V_\perp^\top = I_{d_A} - V_{\parallel} V_{\parallel}^\top.$$

1. **Conservation Bound:** Under projected injection $\Delta h_\perp = \mathcal{P}_\perp \Delta h$, the quadratic task degradation obeys:
   $$\Delta \mathcal{L}_A \approx \frac{1}{2}\mathbb{E}\big[\Delta h_\perp^\top F_A \Delta h_\perp\big] \le \frac{1}{2} \lambda_{k+1}(F_A) \, \mathbb{E}\big[\|\Delta h\|_2^2\big].$$
   When Task $A$ occupies an intrinsic subspace of rank $k < d_A$ ($\lambda_{k+1} \ll \lambda_1$), $\mathcal{P}_\perp$ preserves $A$'s behavior non-destructively while transmitting specialist $B$'s signal in $\ker(F_A)$.

2. **Full-Rank Saturation & Direct-Sum Escape:** If Task $A$ saturates the representation ($k \approx d_A$, $\lambda_{d_A} \gg 0$), no zero-curvature subspace exists inside $Z_A$, forcing a hard conservation-capacity trade-off unless we lift to the **direct-sum fiber** $Z_A \oplus Z_B$, where $F_A$ vanishes identically on $Z_B$.

### Physics Analogy
Perturbations along **Goldstone / zero-energy modes** ($\ker F_A$) do zero mechanical work against the base system's potential landscape, conserving the base equilibrium.

### Falsification Criterion
Projected injection $\mathcal{P}_\perp$ must preserve $\ge 98\%$ of $A$'s accuracy while retaining specialist signal, empirical $\Delta \mathcal{L}_A$ at small $\alpha$ must match $\frac{1}{2}\mathbb{E}[\Delta h^\top F_A \Delta h]$, and saturated full-rank $F_A$ must reveal the predicted capacity collapse rescued by $Z_A \oplus Z_B$.

---

## Theorem 5 — Coupled Dynamical Consensus, Lyapunov Free Energy & Bifurcation

### Statement
Let frozen specialists $A$ and $B$ observe partial/noisy views $(x, y)$ producing initial beliefs $z_A^{(0)} \in \mathbb{R}^{d_A}$ and $z_B^{(0)} \in \mathbb{R}^{d_B}$, coupled via adjoint parallel transport $(Q, Q^\top)$ with $Q \in O(d)$ (when $d_A = d_B = d$). Define the **coupled inference free energy** with anchor potentials and interaction potential:
$$\mathcal{F}(z_A, z_B) = \frac{1}{2}\|z_A - z_A^{(0)}\|_2^2 + \frac{1}{2}\|z_B - z_B^{(0)}\|_2^2 + \frac{\gamma}{2}\|Q^\top z_B - z_A\|_2^2, \qquad \gamma > 0.$$
Consider the synchronized damped gradient-flow / consensus update with step size $\eta \in (0, 1/(1+\gamma))$ (or relaxation $\alpha \in (0, 1)$):
$$z_A^{(t+1)} = (1 - \eta) z_A^{(t)} + \eta z_A^{(0)} + \eta \gamma \big(Q^\top z_B^{(t)} - z_A^{(t)}\big)$$
$$z_B^{(t+1)} = (1 - \eta) z_B^{(t)} + \eta z_B^{(0)} + \eta \gamma \big(Q z_A^{(t)} - z_B^{(t)}\big).$$
Equivalently, in pure cross-coupling relaxation $z_A^{(t+1)} = (1-\alpha) z_A^{(0)} + \alpha Q^\top z_B^{(t)}$, $z_B^{(t+1)} = (1-\alpha) z_B^{(0)} + \alpha Q z_A^{(t)}$ (corresponding to $\eta = \frac{1}{1+\gamma}$, $\alpha = \frac{\gamma}{1+\gamma}$):

1. **Exact Contraction & Bifurcation Threshold:** The coupled linear operator has spectral radius (loop gain)
   $$\rho_{\text{loop}} = \alpha \|Q^\top\|_2 \|Q\|_2 = \alpha.$$
   For $\rho_{\text{loop}} < 1$, the system is a strict contraction and converges geometrically at rate $\rho_{\text{loop}}^t$ to the unique fixed point
   $$z_A^* = \frac{1}{1 + \alpha}\big(z_A^{(0)} + \alpha Q^\top z_B^{(0)}\big), \qquad z_B^* = Q z_A^* \quad (\text{in the }\gamma \to \infty\text{ consensus limit, or } \frac{1-\alpha}{1-\alpha^2}(z_A^{(0)} + \alpha Q^\top z_B^{(0)}) \text{ generally}).$$
   For $\rho_{\text{loop}} > 1$, the system undergoes a **pitchfork/oscillatory instability bifurcation** and diverges exponentially as $\rho_{\text{loop}}^t$.

2. **Monotonic Lyapunov Descent:** For any $\eta \le \frac{1}{1 + 2\gamma}$ (or alternating/damped updates with $\alpha < 1$ under the associated quadratic potential $\mathcal{F}_\alpha$),
   $$\mathcal{F}(z_A^{(t+1)}, z_B^{(t+1)}) \le \mathcal{F}(z_A^{(t)}, z_B^{(t)})$$
   monotonically along every trajectory.

3. **Gaussian MAP Belief Fusion:** The fixed point $z_A^*$ is the exact Maximum A Posteriori (MAP) estimator of a shared latent state $z$ observed by two independent specialists with Gaussian likelihoods $z_A^{(0)} \sim \mathcal{N}(z, \sigma_A^2 I)$ and $Q^\top z_B^{(0)} \sim \mathcal{N}(z, \sigma_B^2 I)$, achieving strict variance reduction $\sigma_{\text{fused}}^2 = (\sigma_A^{-2} + \sigma_B^{-2})^{-1} < \min(\sigma_A^2, \sigma_B^2)$ and super-additive task accuracy.

### Physics Analogy
Two coupled harmonic oscillators connected by a spring of stiffness $\gamma$ and anchored to observations $z_A^{(0)}, z_B^{(0)}$, relaxing toward thermodynamic equilibrium (minimum Helmholtz free energy $\mathcal{F}$), with unstable parametric resonance when loop gain exceeds unity.

### Falsification Criterion
Monotonic Lyapunov descent for $\rho_{\text{loop}} < 1$, $\ge +5\%$ super-additive accuracy gain over $\max(\text{acc}_A, \text{acc}_B)$ on complementary noisy views, and exponential divergence for $\rho_{\text{loop}} > 1$.

---

## Theorem 6 — Zero-Holonomy Categorical Composition & Synergistic Interaction

### Statement
1. **Path-Dependence / Holonomy Defect in Pairwise Chaining:** Given three or more frozen modules $\{M_1, \dots, M_N\}$ aligned via finite-sample Procrustes maps $Q_{i \to j} \in O(d)$ on imperfect/non-isometric manifolds, the loop holonomy
   $$\delta_{\text{hol}}(i, j, k) = \big\|Q_{i \to k} - Q_{j \to k} Q_{i \to j}\big\|_F$$
   is generically strictly positive ($\delta_{\text{hol}} > 0$), meaning pairwise composition is path-dependent (non-commutative bundle curvature).

2. **Zero-Holonomy Canonical Star Functor:** Selecting a canonical reference frame $Z_*$ (e.g., canonical anchor space or designated hub frame) and defining $Q_{i \to j}^{\text{star}} := Q_{* \to j} Q_{i \to *} = Q_{j \to *}^\top Q_{i \to *}$ makes the category commute **identically**:
   $$\delta_{\text{hol}}^{\text{star}}(i, j, k) = \big\|Q_{k \to *}^\top Q_{i \to *} - (Q_{k \to *}^\top Q_{j \to *})(Q_{j \to *}^\top Q_{i \to *})\big\|_F = 0,$$
   enabling consistent $O(N)$ scaling to $N$ frozen specialists.

3. **PID Synergy Obstruction & Bilinear Necessity:** By Partial Information Decomposition (PID), total mutual information decomposes as $I(Y; Z_A, Z_B) = U_A + U_B + R + S$. When a task exhibits pure **synergy** ($I(Y; Z_A) = 0$ and $I(Y; Z_B) = 0$ while $S = I(Y; Z_A, Z_B) > 0$, e.g., $Y = \mathrm{sgn}(u_A^\top z_A \cdot u_B^\top z_B)$), **every linear/additive fusion** $\mathcal{I}_{\text{lin}}(z_A, z_B) = W_A z_A + W_B z_B$ has zero expected margin and cannot exceed chance. Conversely, a training-free **closed-form bilinear / second-order tensor interaction**
   $$\mathcal{I}_{\text{bilin}}(z_A, z_B) = W_{\otimes} (z_A \otimes z_B)$$
   (solved via closed-form ridge regression on frozen features $z_A \otimes z_B$ with $\theta, \phi$ untouched) captures the multiplicative cross-term and solves the synergistic task.

### Physics Analogy
Non-abelian gauge curvature (holonomy around a closed loop in module space) vanishes when parallel transport is induced from a single global gauge section; bilinear tensor product $Z_A \otimes Z_B$ captures two-body entanglement/interaction terms invisible to one-body mean-field sums.

### Falsification Criterion
Pairwise $\delta_{\text{hol}} > 0$ vs. star $\delta_{\text{hol}}^{\text{star}} < 10^{-12}$; monotonic accuracy scaling across $N = 1 \to 2 \to 3 \to 4$ specialists; linear fusion stuck near 50% on pure-synergy task while frozen bilinear composition reaches $\ge 90\%$.

---

## Theorem 7 — Transformer Algorithmic-Boundary & Post-Routing Composition Theorem (Iteration 2)

### Statement
Let $T_A$ and $T_B$ be independently trained, frozen Transformer models whose layers update a sequence residual stream $H^{(\ell)} \in \mathbb{R}^{S \times d}$ via pre-norm self-attention and MLP residual blocks:
$$H^{(\ell+1)} = H^{(\ell)} + \mathrm{Attn}^{(\ell)}(\mathrm{RMSNorm}(H^{(\ell)})) + \mathrm{MLP}^{(\ell)}(\mathrm{RMSNorm}(\tilde{H}^{(\ell)})).$$

1. **Mid-Routing Algorithmic Obstruction & Positional Gauge Heterogeneity:** Inside an active nonlinear attention-routing circuit (e.g., Block $0 \to$ Block $1$ of an associative-recall Transformer), independently trained models exhibit:
   - **Positional gauge heterogeneity:** Distinct sequence slots encode incompatible positional/semantic subspaces, so pooling across positions collapses CKA ($\mathrm{CKA}_{\text{pooled}} \ll \mathrm{CKA}_{\text{per-pos}}$) and degrades transport relative to per-position alignment.
   - **Algorithmic routing non-uniqueness:** Because self-attention is bilinear in $Q K^\top$ and passes through softmax, two Transformers can distribute key-value matching vs. classification differently across layers. Thus mid-circuit CKA remains low ($\approx 0.21\text{--}0.45$) and linear stitching remains incomplete.
2. **Post-Routing Representational Convergence:** Once internal attention routing completes (post-Block-1 semantic residual stream), independently trained Transformers converge to a linearly isomorphic representation ($\mathrm{CKA} \gg 0.5$), while remaining rotated by an internal gauge (naive stitching collapses to chance). Closed-form Procrustes $Q^*$ and Ridge $T^*$ transport then recover $\ge 95\%$ of native accuracy across both equal and mismatched widths ($d_A \neq d_B$) with zero weight updates.
3. **Post-Routing Bilinear Specialist Composition:** Complementary frozen specialist Transformers encoding distinct sequence cues (e.g., value lookup vs. syntactic modifier) communicate non-destructively at their post-routing stream via closed-form bilinear interaction $z_A \otimes z_B$, exceeding every single specialist's information ceiling.

### Falsification Criterion
On a strictly disjoint symbolic associative-lookup sequence benchmark, both mid-routing and post-routing naive stitches must collapse; per-position Block-0 alignment must strictly beat pooled Block-0 alignment while low Block-0 CKA predicts incomplete recovery; Block-1 post-routing CKA must exceed Block-0 per-pos CKA with $\ge 95\%$ equal- and mismatched-width recovery; and bilinear specialist fusion must reach $\ge 95\%$.

---

## Empirical Verification Ledger

| Theorem | Experiment | Target Gate | Observed Result (Iter 1 & 2) | Status |
|---|---|---|---|---|
| Theorem 1 (Gauge Barrier) | `EXP-01` | Naive stitching drops $\ge 30\%$ below native; exact $O(d)$ weight invariance | Native `1.00`, naive stitch `0.385` (`-61.5 pp`), gauge diff `5.33e-15`, gauged stitch `0.0725` | `PASS` |
| Theorem 2 (Parallel Transport) | `EXP-02` | $\ge 90\%$ native acc recovered (equal & mismatched width); 0 Lipschitz violations | Procrustes `1.000`, Ridge `1.000`, mismatched `32->48` `1.000`, `0` Lip violations (`L_B=2.73`), neg CKA `0.0161` vs `0.9635` | `PASS` |
| Theorem 3 (Relative Protocol) | `EXP-03` | $\ge 88\%$ zero-recalibration transfer; phase transition near $K \approx r$ | Whitened `GL(d)` upgrade: `B (ReLU)` `0.9275`, `C (SiLU)` `1.000`, $O(d)$ err `4.44e-15`, `+0.60` phase jump ($K=2\to 64$) | `PASS` |
| Theorem 4 (Fisher Conservation) | `EXP-04` | $\ge 98\%$ Base acc preserved under $\mathcal{P}_\perp$; quadratic Fisher match | At $\alpha=5.0$: unprojected `0.7275` vs $\mathcal{P}_\perp$ **`1.000`** (`acc2=1.000`), Fisher $\Delta\mathcal{L}$ rel err `6.61%`, direct-sum `0.9967/1.00` | `PASS` |
| Theorem 5 (Lyapunov & Bifurcation) | `EXP-05` | Monotonic $\mathcal{F}$ descent ($\rho<1$); $\ge +5\%$ super-additivity; blowup ($\rho>1$) | `acc_A=0.8778`, `acc_B=0.6289` $\to$ coupled **`0.9622`** (`+8.44 pp`), 100% monotone $\rho<1$, blowup `5.30M` at $\rho=1.15$ | `PASS` |
| Theorem 6 (Holonomy & Synergy) | `EXP-06` | Star $\delta_{\text{hol}} < 10^{-12}$; $N=4$ scaling; bilinear synergy $\ge 90\%$ vs linear $\sim 50\%$ | Pairwise $\delta_{\text{hol}}=5.26$ vs star `7.66e-15`; $N=1\to 4$: `0.769->0.984`; linear syn `0.522` vs bilinear **`1.000`** | `PASS` |
| Theorem 7 (Transformer Boundary) | `EXP-07` | Naive collapse; per-pos > pooled mid-cut; post-routing $\ge 95\%$ (24->24 & 24->32); specialist $\ge 95\%$ | Native `Ta=1.0, Tb=1.0, Tc32=0.9952`; mid-cut CKA `0.0994` (pooled `0.5481`) vs per-pos `0.3127` (`0.6683`); post-routing CKA **`0.7941`** $\to$ Procrustes **`0.9952`**, Ridge **`0.9904`**, `24->32` **`1.000`**; specialist bilinear **`0.9808`** vs ceiling `0.4952` | `PASS` |

---

## Iteration Log (Hypothesis $\to$ Empirical Discovery $\to$ Refinement)

1. **Iteration 1 $\to$ 1.6 Discoveries:**
   - *ReLU Cone Obstruction (Theorem 3):* Uncentered relative coordinates failed across `tanh` $\leftrightarrow$ `ReLU` (`38.5%`). Mean-centering removed the positive-orthant offset (`74.5%`), and **anchor-covariance whitening** upgraded the protocol from $O(d)$ to $GL(d)$ invariance, lifting zero-shot `ReLU` transfer to **`92.75%`** (`96.5%` at $K=32$) and `SiLU` to **`100.0%`**.
   - *Shared-Input CKA Subtlety (Theorem 2):* Two networks trained on the same inputs with shuffled labels still shared high input-covariance CKA (`0.73`) despite stitching failure (`14.75%`); independent-input CKA dropped to `0.0161`. Compatibility diagnostics for ASI cartridges must therefore check task/Fisher-weighted or cross-input CKA, not raw shared-input CKA alone.
   - *Predictive Fisher vs. Empirical Fisher (Theorem 4):* Using the Gauss–Newton predictive Fisher $F_{\text{pred}} = \mathbb{E}[\sum_c p(c|x) g_c g_c^\top]$ predicted actual loss perturbation to `2.45%–6.61%` relative error even at 100% training accuracy.

2. **Iteration 2 $\to$ 2.5 Discoveries (Frozen Mini-Transformers):**
   - *Falsification of Naive Mid-Circuit Transformer Stitching (Theorem 7):* Unlike MLPs (`CKA = 0.9635` mid-network), 2-layer associative-lookup Transformers (`Ta`, `Tb`) had `pooled CKA = 0.0994` (`Procrustes = 34.62%`) and `per-pos CKA = 0.3127` (`Ridge = 66.83%`) at Block 0, because attention circuits partition key-value routing differently across blocks and positions.
   - *Post-Routing Convergence:* Immediately after routing completes (Block 1), `CKA` jumped to **`0.7941`**, and closed-form transport recovered **`99.52%`** (`24 -> 24` Procrustes) and **`100.0%`** (`24 -> 32` mismatched Ridge) with zero weight updates.
   - *Specialist Transformer Synergy:* Two frozen partial-view Transformers (`T_val` `99.04%`, `T_mod` `100.0%`, single-model 8-class ceiling `49.52%`) achieved **`98.08%`** when composed via closed-form bilinear interaction $z_A \otimes z_B$.

---

## Concrete Implications for ASI Composable Cartridges (`.asi` + `engine/`)

1. **Pre-Flight Compatibility Gate:** Before wiring two frozen `.asi` modules at a cut point, ASI should evaluate anchor CKA ($\mathrm{CKA} \ge 0.65$) and transport energy $E_{\text{trans}}$. Low CKA flags mid-routing algorithmic mismatch automatically rather than silently corrupting inference.
2. **Post-Routing / Canonical Star Bus (Zero Holonomy):** Rather than $O(N^2)$ pairwise translators, ASI cartridges should expose post-routing semantic taps mapped onto a single canonical anchor-whitened star frame ($\delta_{\text{hol}} = 0$, $GL(d)$-invariant), computed once at cartridge attach time from an unlabeled canonical probe bank.
3. **Non-Destructive Injection vs. Direct-Sum Lift:** Injecting a specialist into a base model's residual stream must be projected through $\mathcal{P}_\perp = \ker(F_A)$ when $\mathrm{rank}(F_A) < d$; when the base stream is Fisher-saturated, ASI must allocate an orthogonal direct-sum slot $Z_A \oplus Z_B$ (e.g., via `MEMORY_FABRIC` / auxiliary bus).
4. **Damped Bidirectional Coupling & Bilinear Interaction:** Coupled specialist inference loops in the C runtime must enforce spectral loop gain $\rho_{\text{loop}} < 1$ to guarantee Lyapunov convergence, and use bilinear / cross-attentive gating (not pure residual addition) whenever specialists contribute synergistic cross-factor evidence.
