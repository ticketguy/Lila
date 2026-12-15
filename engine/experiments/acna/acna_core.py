"""Pure-NumPy mathematical, geometric, and neural primitives for ACNA experiments.

Every frozen neural module enforces bit-for-bit parameter immutability via
read-only NumPy buffers and SHA-256 checksum verification.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# Exact (or tight analytical) global Lipschitz upper bounds for scalar activations.
ACTIVATION_LIPSCHITZ: Dict[str, float] = {
    "tanh": 1.0,
    "relu": 1.0,
    "silu": 1.10,   # sup_x |d/dx (x * sigmoid(x))| ~= 1.09984
    "gelu": 1.13,   # sup_x |d/dx gelu(x)| ~= 1.1289
    "linear": 1.0,
}


def _act_forward(z: np.ndarray, name: str) -> np.ndarray:
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "silu":
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        return z * sig
    if name == "gelu":
        c = np.sqrt(2.0 / np.pi)
        return 0.5 * z * (1.0 + np.tanh(c * (z + 0.044715 * (z ** 3))))
    if name == "linear":
        return z
    raise ValueError(f"Unsupported activation: {name}")


def _act_deriv(z: np.ndarray, name: str) -> np.ndarray:
    if name == "tanh":
        t = np.tanh(z)
        return 1.0 - t * t
    if name == "relu":
        return (z > 0.0).astype(np.float64)
    if name == "silu":
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        return sig * (1.0 + z * (1.0 - sig))
    if name == "gelu":
        c = np.sqrt(2.0 / np.pi)
        u = c * (z + 0.044715 * (z ** 3))
        th = np.tanh(u)
        du = c * (1.0 + 3.0 * 0.044715 * (z ** 2))
        return 0.5 * (1.0 + th) + 0.5 * z * (1.0 - th * th) * du
    if name == "linear":
        return np.ones_like(z)
    raise ValueError(f"Unsupported activation: {name}")


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(np.clip(shifted, -50.0, 50.0))
    return exps / np.sum(exps, axis=-1, keepdims=True)


def cross_entropy_loss(logits: np.ndarray, y: np.ndarray) -> float:
    probs = softmax(logits)
    n = logits.shape[0]
    p = np.clip(probs[np.arange(n), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def accuracy(logits: np.ndarray, y: np.ndarray) -> float:
    preds = np.argmax(logits, axis=-1)
    return float(np.mean(preds == y))


class FrozenMLP:
    """Compact float64 MLP with layerwise slicing, Fisher gradients, and freeze hashing."""

    def __init__(
        self,
        layer_dims: Sequence[int],
        activation: str = "tanh",
        seed: int = 0,
        rmsnorm: bool = False,
        rms_eps: float = 1e-6,
    ) -> None:
        if len(layer_dims) < 2:
            raise ValueError("Need at least input and output dims.")
        self.layer_dims = list(layer_dims)
        self.activation = activation
        self.rmsnorm = rmsnorm
        self.rms_eps = rms_eps
        self.num_layers = len(self.layer_dims) - 1

        rng = np.random.default_rng(seed)
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        for idx in range(self.num_layers):
            din, dout = self.layer_dims[idx], self.layer_dims[idx + 1]
            scale = np.sqrt(2.0 / din) if activation == "relu" else np.sqrt(1.0 / din)
            self.weights.append(rng.normal(0.0, scale, size=(din, dout)).astype(np.float64))
            self.biases.append(np.zeros(dout, dtype=np.float64))

        self.frozen = False
        self._frozen_hash: Optional[str] = None

    def _apply_rmsnorm(self, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + self.rms_eps)
        return h / rms, rms

    def forward_cache(self, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, list]]:
        """Run full forward pass returning logits and intermediate caches."""
        h = np.asarray(x, dtype=np.float64)
        pre_acts: List[np.ndarray] = []
        post_acts: List[np.ndarray] = [h]
        rms_vals: List[Optional[np.ndarray]] = []
        pre_rms: List[Optional[np.ndarray]] = []

        for idx in range(self.num_layers):
            z = h @ self.weights[idx] + self.biases[idx]
            pre_acts.append(z)
            if idx < self.num_layers - 1:
                a = _act_forward(z, self.activation)
                if self.rmsnorm:
                    pre_rms.append(a)
                    h, rms = self._apply_rmsnorm(a)
                    rms_vals.append(rms)
                else:
                    pre_rms.append(None)
                    rms_vals.append(None)
                    h = a
            else:
                pre_rms.append(None)
                rms_vals.append(None)
                h = z
            post_acts.append(h)

        cache = {
            "pre_acts": pre_acts,
            "post_acts": post_acts,
            "rms_vals": rms_vals,
            "pre_rms": pre_rms,
        }
        return h, cache

    def forward(self, x: np.ndarray) -> np.ndarray:
        logits, _ = self.forward_cache(x)
        return logits

    def forward_to(self, x: np.ndarray, layer_idx: int) -> np.ndarray:
        """Return hidden representation after layer `layer_idx` (0-indexed hidden layer)."""
        if not (0 <= layer_idx < self.num_layers - 1):
            raise ValueError(f"layer_idx={layer_idx} must be in [0, {self.num_layers - 2}]")
        _, cache = self.forward_cache(x)
        return cache["post_acts"][layer_idx + 1].copy()

    def forward_from(self, h: np.ndarray, layer_idx: int) -> np.ndarray:
        """Run frozen tail starting from representation after `layer_idx`."""
        if not (0 <= layer_idx < self.num_layers - 1):
            raise ValueError(f"layer_idx={layer_idx} must be in [0, {self.num_layers - 2}]")
        cur = np.asarray(h, dtype=np.float64)
        for idx in range(layer_idx + 1, self.num_layers):
            z = cur @ self.weights[idx] + self.biases[idx]
            if idx < self.num_layers - 1:
                a = _act_forward(z, self.activation)
                if self.rmsnorm:
                    cur, _ = self._apply_rmsnorm(a)
                else:
                    cur = a
            else:
                cur = z
        return cur

    def _backward_from_grad_logits(
        self, grad_logits: np.ndarray, cache: Dict[str, list], stop_layer_idx: int = -1
    ) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
        """Backpropagate gradient from logits down to `post_acts[stop_layer_idx + 1]`."""
        pre_acts = cache["pre_acts"]
        post_acts = cache["post_acts"]
        rms_vals = cache["rms_vals"]
        pre_rms = cache["pre_rms"]

        dW: List[np.ndarray] = [np.empty(0)] * self.num_layers
        db: List[np.ndarray] = [np.empty(0)] * self.num_layers

        grad_h = grad_logits
        for idx in range(self.num_layers - 1, stop_layer_idx, -1):
            if idx < self.num_layers - 1:
                if self.rmsnorm:
                    rms = rms_vals[idx]
                    a = pre_rms[idx]
                    d = a.shape[-1]
                    dot = np.sum(grad_h * a, axis=-1, keepdims=True)
                    grad_a = grad_h / rms - a * (dot / (d * (rms ** 3)))
                else:
                    grad_a = grad_h
                grad_z = grad_a * _act_deriv(pre_acts[idx], self.activation)
            else:
                grad_z = grad_h

            h_prev = post_acts[idx]
            dW[idx] = h_prev.T @ grad_z
            db[idx] = np.sum(grad_z, axis=0)
            grad_h = grad_z @ self.weights[idx].T

        return dW, db, grad_h

    def activation_grad(self, x: np.ndarray, y: np.ndarray, layer_idx: int) -> np.ndarray:
        """Return exact per-sample gradient d(CE_loss_i)/d(h_layer_idx_i) of shape (N, d)."""
        logits, cache = self.forward_cache(x)
        probs = softmax(logits)
        grad_logits = probs.copy()
        grad_logits[np.arange(x.shape[0]), y] -= 1.0
        _, _, grad_h = self._backward_from_grad_logits(
            grad_logits, cache, stop_layer_idx=layer_idx
        )
        return grad_h

    def tail_lipschitz_bound(self, layer_idx: int) -> float:
        """Exact spectral-norm product upper bound for `forward_from(..., layer_idx)`."""
        if self.rmsnorm:
            # RMSNorm with eps has worst-case Jacobian norm bounded by 1/sqrt(eps),
            # which is very loose; standard Lip bound applies directly without RMSNorm.
            rms_lip = 1.0 / np.sqrt(self.rms_eps)
        else:
            rms_lip = 1.0
        act_lip = ACTIVATION_LIPSCHITZ[self.activation]
        lip = 1.0
        for idx in range(layer_idx + 1, self.num_layers):
            w_norm = float(np.linalg.norm(self.weights[idx], ord=2))
            lip *= w_norm
            if idx < self.num_layers - 1:
                lip *= act_lip * rms_lip
        return lip

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 250,
        lr: float = 1e-2,
        batch_size: int = 128,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> List[float]:
        """Train with Adam on cross-entropy loss (only allowed while unfrozen)."""
        if self.frozen:
            raise RuntimeError("Cannot train a frozen model!")

        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n = X.shape[0]

        m_W = [np.zeros_like(w) for w in self.weights]
        v_W = [np.zeros_like(w) for w in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        history: List[float] = []

        for _ in range(epochs):
            perm = rng.permutation(n)
            epoch_loss = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb, yb = X[idx], y[idx]
                bs = xb.shape[0]

                logits, cache = self.forward_cache(xb)
                probs = softmax(logits)
                p = np.clip(probs[np.arange(bs), yb], 1e-12, 1.0)
                epoch_loss += float(-np.mean(np.log(p)))
                batches += 1

                grad_logits = probs
                grad_logits[np.arange(bs), yb] -= 1.0
                grad_logits /= bs

                dW, db, _ = self._backward_from_grad_logits(grad_logits, cache, stop_layer_idx=-1)
                step += 1
                bc1 = 1.0 - (beta1 ** step)
                bc2 = 1.0 - (beta2 ** step)

                for l in range(self.num_layers):
                    gw = dW[l] + weight_decay * self.weights[l]
                    gb = db[l]

                    m_W[l] = beta1 * m_W[l] + (1.0 - beta1) * gw
                    v_W[l] = beta2 * v_W[l] + (1.0 - beta2) * (gw * gw)
                    m_b[l] = beta1 * m_b[l] + (1.0 - beta1) * gb
                    v_b[l] = beta2 * v_b[l] + (1.0 - beta2) * (gb * gb)

                    mw_hat = m_W[l] / bc1
                    vw_hat = v_W[l] / bc2
                    mb_hat = m_b[l] / bc1
                    vb_hat = v_b[l] / bc2

                    self.weights[l] -= lr * mw_hat / (np.sqrt(vw_hat) + eps)
                    self.biases[l] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

            history.append(epoch_loss / max(batches, 1))
        return history

    def weight_hash(self) -> str:
        """Compute deterministic SHA-256 over all weights and biases."""
        h = hashlib.sha256()
        for w, b in zip(self.weights, self.biases):
            h.update(np.asarray(w.shape, dtype=np.int64).tobytes())
            h.update(np.ascontiguousarray(w, dtype=np.float64).tobytes())
            h.update(np.asarray(b.shape, dtype=np.int64).tobytes())
            h.update(np.ascontiguousarray(b, dtype=np.float64).tobytes())
        return h.hexdigest()

    def freeze(self) -> str:
        """Lock all parameter arrays read-only and record canonical SHA-256."""
        self._frozen_hash = self.weight_hash()
        for w, b in zip(self.weights, self.biases):
            w.flags.writeable = False
            b.flags.writeable = False
        self.frozen = True
        return self._frozen_hash

    def assert_frozen(self) -> None:
        if not self.frozen or self._frozen_hash is None:
            raise AssertionError("Model was not frozen!")
        current = self.weight_hash()
        if current != self._frozen_hash:
            raise AssertionError(f"Frozen weight mutation detected: {current} != {self._frozen_hash}")

    def apply_orthogonal_gauge(self, layer_idx: int, Q: np.ndarray, seed_freeze: bool = True) -> "FrozenMLP":
        """Create a gauge-transformed copy with Q in O(d) at `layer_idx` (Theorem 1)."""
        if not (0 <= layer_idx < self.num_layers - 1):
            raise ValueError("Invalid hidden layer_idx")
        clone = FrozenMLP(self.layer_dims, self.activation, seed=0, rmsnorm=self.rmsnorm, rms_eps=self.rms_eps)
        clone.weights = [w.copy() for w in self.weights]
        clone.biases = [b.copy() for b in self.biases]
        # Transform incoming weights & bias at layer_idx, and outgoing weights at layer_idx+1.
        # Note: for isotropic/orthogonal-equivariant maps (e.g., linear or normalized sphere),
        # or for pure linear hidden layers, W_l' = W_l Q, b_l' = Q^T b_l, W_{l+1}' = Q^T W_{l+1}.
        clone.weights[layer_idx] = clone.weights[layer_idx] @ Q
        clone.biases[layer_idx] = clone.biases[layer_idx] @ Q
        clone.weights[layer_idx + 1] = Q.T @ clone.weights[layer_idx + 1]
        if seed_freeze:
            clone.freeze()
        return clone


# ---------------------------------------------------------------------------
# Geometry & Information Diagnostics
# ---------------------------------------------------------------------------

def linear_cka(Z_a: np.ndarray, Z_b: np.ndarray) -> float:
    """Centered linear Centered Kernel Alignment in [0, 1]."""
    Za = Z_a - np.mean(Z_a, axis=0, keepdims=True)
    Zb = Z_b - np.mean(Z_b, axis=0, keepdims=True)
    cross = Za.T @ Zb
    num = float(np.sum(cross * cross))
    na = float(np.linalg.norm(Za.T @ Za, ord="fro"))
    nb = float(np.linalg.norm(Zb.T @ Zb, ord="fro"))
    if na * nb < 1e-18:
        return 0.0
    return float(np.clip(num / (na * nb), 0.0, 1.0))


def spectral_overlap(Z_a: np.ndarray, Z_b: np.ndarray, top_k: int = 8) -> float:
    """Subspace principal-angle cosine overlap between top-k PCA subspaces."""
    Za = Z_a - np.mean(Z_a, axis=0, keepdims=True)
    Zb = Z_b - np.mean(Z_b, axis=0, keepdims=True)
    _, _, Vta = np.linalg.svd(Za, full_matrices=False)
    _, _, Vtb = np.linalg.svd(Zb, full_matrices=False)
    k = min(top_k, Vta.shape[0], Vtb.shape[0])
    # In general d_a != d_b, measure canonical correlations of sample subspaces Ua, Ub instead
    Ua, _, _ = np.linalg.svd(Za, full_matrices=False)
    Ub, _, _ = np.linalg.svd(Zb, full_matrices=False)
    k = min(top_k, Ua.shape[1], Ub.shape[1])
    svals = np.linalg.svd(Ua[:, :k].T @ Ub[:, :k], compute_uv=False)
    return float(np.mean(svals))


def compute_activation_fisher(
    model: FrozenMLP, X: np.ndarray, y: np.ndarray, layer_idx: int
) -> np.ndarray:
    """Compute empirical Activation Fisher Matrix F_A = E[grad_h ell * grad_h ell^T]."""
    grads = model.activation_grad(X, y, layer_idx)
    return (grads.T @ grads) / float(X.shape[0])


def compute_predictive_fisher(
    model: FrozenMLP, X: np.ndarray, layer_idx: int
) -> np.ndarray:
    """Compute true/predictive Activation Fisher (Gauss-Newton) matrix:
    F_pred = E_x [ sum_c p(c|x) g(x,c) g(x,c)^T ] = E_x [ J_h^T (diag(p) - p p^T) J_h ].
    Exact second-order curvature for cross-entropy loss even near 100% accuracy.
    """
    logits, cache = model.forward_cache(X)
    probs = softmax(logits)
    n, num_classes = probs.shape
    d = cache["post_acts"][layer_idx + 1].shape[1]
    F = np.zeros((d, d), dtype=np.float64)
    for c in range(num_classes):
        yc = np.full(n, c, dtype=np.int64)
        grad_logits = probs.copy()
        grad_logits[np.arange(n), yc] -= 1.0
        _, _, grad_h = model._backward_from_grad_logits(
            grad_logits, cache, stop_layer_idx=layer_idx
        )
        # Weight each sample by sqrt(p(c|x))
        w_grad = grad_h * np.sqrt(probs[:, c : c + 1])
        F += (w_grad.T @ w_grad) / float(n)
    return 0.5 * (F + F.T)


def mutual_information_binned(Z: np.ndarray, y: np.ndarray, bins: int = 8) -> float:
    """Estimate empirical mutual information I(Z_proj; Y) via top PC discretization."""
    Zc = Z - np.mean(Z, axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
    proj = Zc @ Vt[0]
    edges = np.quantile(proj, np.linspace(0.0, 1.0, bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    disc = np.digitize(proj, edges[1:-1])

    classes = np.unique(y)
    n = float(len(y))
    mi = 0.0
    for b in range(bins):
        mask_b = disc == b
        pb = np.sum(mask_b) / n
        if pb == 0.0:
            continue
        for c in classes:
            pbc = np.sum(mask_b & (y == c)) / n
            pc = np.sum(y == c) / n
            if pbc > 0.0 and pc > 0.0:
                mi += pbc * np.log2(pbc / (pb * pc))
    return float(max(0.0, mi))


# ---------------------------------------------------------------------------
# Training-Free Composition Operators
# ---------------------------------------------------------------------------

def procrustes_transport(
    Z_a: np.ndarray, Z_b: np.ndarray, center: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Closed-form Orthogonal Procrustes Q* in O(d) minimizing ||(Za - mu_a) Q - (Zb - mu_b)||_F."""
    if Z_a.shape[1] != Z_b.shape[1]:
        raise ValueError(f"Procrustes requires d_A == d_B, got {Z_a.shape[1]} vs {Z_b.shape[1]}")
    if center:
        mu_a = np.mean(Z_a, axis=0, keepdims=True)
        mu_b = np.mean(Z_b, axis=0, keepdims=True)
    else:
        mu_a = np.zeros((1, Z_a.shape[1]), dtype=np.float64)
        mu_b = np.zeros((1, Z_b.shape[1]), dtype=np.float64)

    Za_c = Z_a - mu_a
    Zb_c = Z_b - mu_b
    C = Za_c.T @ Zb_c
    U, svals, Vt = np.linalg.svd(C, full_matrices=True)
    Q = U @ Vt
    diff = Za_c @ Q - Zb_c
    energy = 0.5 * float(np.sum(diff * diff)) / float(Z_a.shape[0])
    return Q, mu_a, mu_b, energy, svals


def apply_procrustes(
    Z_a: np.ndarray, Q: np.ndarray, mu_a: np.ndarray, mu_b: np.ndarray
) -> np.ndarray:
    return (Z_a - mu_a) @ Q + mu_b


def ridge_transport(
    Z_a: np.ndarray, Z_b: np.ndarray, lam: float = 1e-2, center: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Closed-form Tikhonov/Ridge transport T* handling d_A != d_B and scale anisotropy."""
    if center:
        mu_a = np.mean(Z_a, axis=0, keepdims=True)
        mu_b = np.mean(Z_b, axis=0, keepdims=True)
    else:
        mu_a = np.zeros((1, Z_a.shape[1]), dtype=np.float64)
        mu_b = np.zeros((1, Z_b.shape[1]), dtype=np.float64)

    Za_c = Z_a - mu_a
    Zb_c = Z_b - mu_b
    da = Z_a.shape[1]
    gram = Za_c.T @ Za_c + lam * np.eye(da, dtype=np.float64)
    T = np.linalg.solve(gram, Za_c.T @ Zb_c)
    diff = Za_c @ T - Zb_c
    energy = 0.5 * float(np.sum(diff * diff)) / float(Z_a.shape[0])
    return T, mu_a, mu_b, energy


def apply_ridge_transport(
    Z_a: np.ndarray, T: np.ndarray, mu_a: np.ndarray, mu_b: np.ndarray
) -> np.ndarray:
    return (Z_a - mu_a) @ T + mu_b


def relative_representation(
    Z: np.ndarray,
    Z_anchors: np.ndarray,
    normalize: bool = True,
    center: bool = True,
    whiten: bool = True,
    whiten_eps: float = 1e-2,
) -> np.ndarray:
    """Affine-gauge-invariant anchor-relative representation Phi(x) (Theorem 3).

    1) Centering removes activation-cone offset (e.g., ReLU non-negativity).
    2) Anchor-covariance whitening upgrades invariance from O(d) to full GL(d)
       (up to Tikhonov floor whiten_eps), removing anisotropic scaling across
       heterogeneous architectures (tanh / ReLU / SiLU).
    3) L2-normalization yields cosine invariants on the whitened sphere.
    """
    if center:
        mu = np.mean(Z_anchors, axis=0, keepdims=True)
        Zc = Z - mu
        Ac = Z_anchors - mu
    else:
        Zc = Z
        Ac = Z_anchors

    if whiten and Ac.shape[0] >= 2:
        # Whitening in sample-anchor SVD basis: Ac = U S Vt -> W = V diag(1/sqrt(s^2/K + eps)) V^T
        _, svals, Vt = np.linalg.svd(Ac, full_matrices=False)
        vars_ = (svals ** 2) / float(Ac.shape[0])
        scale = 1.0 / np.sqrt(vars_ + whiten_eps * max(float(vars_[0]), 1e-12))
        Zc = (Zc @ Vt.T) * scale[None, :] @ Vt
        Ac = (Ac @ Vt.T) * scale[None, :] @ Vt

    if normalize:
        Zn = Zc / (np.linalg.norm(Zc, axis=-1, keepdims=True) + 1e-12)
        An = Ac / (np.linalg.norm(Ac, axis=-1, keepdims=True) + 1e-12)
        return Zn @ An.T
    return Zc @ Ac.T


def fisher_nullspace_projector(
    F_a: np.ndarray, energy_threshold: float = 0.98, min_null_dims: int = 1
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Return P_perp projecting onto the low-curvature subspace of Activation Fisher F_A."""
    eigvals, eigvecs = np.linalg.eigh(0.5 * (F_a + F_a.T))
    # Sort descending
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    total = float(np.sum(eigvals))
    if total < 1e-18:
        d = F_a.shape[0]
        return np.eye(d, dtype=np.float64), eigvals, 0

    cum = np.cumsum(eigvals) / total
    retained = int(np.searchsorted(cum, energy_threshold)) + 1
    retained = min(retained, F_a.shape[0] - min_null_dims)
    retained = max(retained, 0)

    V_null = eigvecs[:, retained:]
    P_perp = V_null @ V_null.T
    return P_perp, eigvals, retained


def coupled_lyapunov_inference(
    z_a0: np.ndarray,
    z_b0: np.ndarray,
    Q_ab: np.ndarray,
    alpha: float = 0.5,
    steps: int = 30,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], float]:
    """Bidirectional adjoint-coupled inference minimizing Lyapunov free energy (Theorem 5).

    Uses synchronous relaxation with coupling strength alpha = gamma / (1 + gamma),
    corresponding to step size eta = 1 / (1 + gamma) in the quadratic potential:
      F(z_A, z_B) = 0.5 ||z_A - z_A0||^2 + 0.5 ||z_B - z_B0||^2 + (gamma/2) ||Q z_A - z_B||^2
    Note: for alpha < 1, gamma = alpha / (1 - alpha) > 0 and synchronous update is
    exact coordinate/gradient contraction with loop spectral radius rho_loop = alpha.
    For alpha >= 1, we execute the raw linear cross-coupling loop to test bifurcation.
    """
    z_a = np.asarray(z_a0, dtype=np.float64).copy()
    z_b = np.asarray(z_b0, dtype=np.float64).copy()
    gamma = alpha / max(1.0 - alpha, 1e-6) if alpha < 1.0 else alpha

    def free_energy(za: np.ndarray, zb: np.ndarray) -> float:
        term_a = 0.5 * np.sum((za - z_a0) ** 2)
        term_b = 0.5 * np.sum((zb - z_b0) ** 2)
        term_c = 0.5 * gamma * np.sum((za @ Q_ab - zb) ** 2)
        return float((term_a + term_b + term_c) / za.shape[0])

    z_a_hist = [z_a.copy()]
    z_b_hist = [z_b.copy()]
    e_hist = [free_energy(z_a, z_b)]

    for _ in range(steps):
        if alpha < 1.0:
            # Gauss-Seidel / alternating exact block minimization guarantees monotonic descent
            # and converges to the identical fixed point z_A* = (z_A0 + gamma Q^T z_B0)/(1+gamma)...
            # Wait: synchronous update with eta = 1/(1+gamma) ALSO equals exact block update if
            # we evaluate energy on the coupled damped step, or let's verify:
            # Alternating exact minimization:
            # z_A <- (z_A0 + alpha * (z_B @ Q^T)) / (1 + 0) wait:
            # dF/dz_A = (z_A - z_A0) + gamma * (z_A - z_B @ Q^T) = 0 => z_A = (1/(1+gamma)) z_A0 + (gamma/(1+gamma)) z_B @ Q^T
            # Since alpha = gamma / (1 + gamma), 1 - alpha = 1 / (1 + gamma)!
            # So alternating exact minimization IS:
            #   z_A_new = (1 - alpha) z_A0 + alpha (z_B @ Q^T)
            #   z_B_new = (1 - alpha) z_B0 + alpha (z_A_new @ Q)
            # Every half-step strictly reduces F!
            z_a_new = (1.0 - alpha) * z_a0 + alpha * (z_b @ Q_ab.T)
            z_b_new = (1.0 - alpha) * z_b0 + alpha * (z_a_new @ Q_ab)
        else:
            # Unstable regime (rho_loop = alpha >= 1): raw positive-feedback loop
            z_a_new = (1.0 - alpha) * z_a0 + alpha * (z_b @ Q_ab.T)
            z_b_new = (1.0 - alpha) * z_b0 + alpha * (z_a_new @ Q_ab)

        z_a, z_b = z_a_new, z_b_new
        z_a_hist.append(z_a.copy())
        z_b_hist.append(z_b.copy())
        e_hist.append(free_energy(z_a, z_b))

    rho_loop = float(alpha * np.linalg.norm(Q_ab, ord=2) * np.linalg.norm(Q_ab.T, ord=2))
    return z_a_hist, z_b_hist, e_hist, rho_loop


def closed_form_bilinear_composer(
    Z_a_train: np.ndarray,
    Z_b_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    lam: float = 1e-2,
) -> Tuple[Callable[[np.ndarray, np.ndarray], np.ndarray], np.ndarray]:
    """Closed-form ridge readout over Kronecker interaction z_A (x) z_B (Theorem 6)."""
    # Outer product per sample: (N, d_A * d_B)
    outer = (Z_a_train[:, :, None] * Z_b_train[:, None, :]).reshape(Z_a_train.shape[0], -1)
    # Bias term appended
    feats = np.hstack([outer, np.ones((outer.shape[0], 1), dtype=np.float64)])
    Y_oh = np.eye(num_classes, dtype=np.float64)[y_train]

    dim = feats.shape[1]
    W = np.linalg.solve(feats.T @ feats + lam * np.eye(dim, dtype=np.float64), feats.T @ Y_oh)

    def predict(Za: np.ndarray, Zb: np.ndarray) -> np.ndarray:
        o = (Za[:, :, None] * Zb[:, None, :]).reshape(Za.shape[0], -1)
        f = np.hstack([o, np.ones((o.shape[0], 1), dtype=np.float64)])
        return f @ W

    return predict, W


def closed_form_linear_readout(
    Z_train: np.ndarray, y_train: np.ndarray, num_classes: int, lam: float = 1e-2
) -> Callable[[np.ndarray], np.ndarray]:
    """Closed-form ridge linear readout (for canonical space or baseline comparisons)."""
    feats = np.hstack([Z_train, np.ones((Z_train.shape[0], 1), dtype=np.float64)])
    Y_oh = np.eye(num_classes, dtype=np.float64)[y_train]
    dim = feats.shape[1]
    W = np.linalg.solve(feats.T @ feats + lam * np.eye(dim, dtype=np.float64), feats.T @ Y_oh)

    def predict(Z: np.ndarray) -> np.ndarray:
        f = np.hstack([Z, np.ones((Z.shape[0], 1), dtype=np.float64)])
        return f @ W

    return predict
