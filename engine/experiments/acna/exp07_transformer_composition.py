"""Iteration 2 / EXP-07 (Theorem 7): Frozen Mini-Transformer Residual-Stream & Specialist Composition.

Pure-NumPy 2-layer causal Mini-Transformer (RMSNorm, causal multi-head self-attention,
GELU MLP, residual connections) with exact analytical backpropagation and bit-for-bit
freeze hashing.

Run:
  /home/ticket/workspaces/lila/environment/.venv/bin/python \
    /home/ticket/workspaces/lila/source/engine/experiments/acna/exp07_transformer_composition.py
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from acna_core import (
    _act_deriv,
    _act_forward,
    accuracy,
    apply_procrustes,
    apply_ridge_transport,
    closed_form_bilinear_composer,
    linear_cka,
    procrustes_transport,
    ridge_transport,
    softmax,
)


def rmsnorm_fwd(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    x_hat = x / rms
    return x_hat * gamma, x_hat, rms


def rmsnorm_bwd(
    grad_y: np.ndarray, x: np.ndarray, gamma: np.ndarray, x_hat: np.ndarray, rms: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    # Sum over batch and sequence dims for gamma
    d_gamma = np.sum(grad_y * x_hat, axis=tuple(range(grad_y.ndim - 1)))
    g_hat = grad_y * gamma
    d = x.shape[-1]
    mean_dot = np.mean(g_hat * x_hat, axis=-1, keepdims=True)
    grad_x = (g_hat - x_hat * mean_dot) / rms
    return grad_x, d_gamma


class FrozenMiniTransformer:
    """2-layer causal Transformer in pure NumPy (float64) with freeze-hash verification."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        num_classes: int,
        seed: int = 0,
    ) -> None:
        assert d_model % n_heads == 0
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff
        self.num_classes = num_classes
        self.num_blocks = 2

        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(d_model)
        self.params: Dict[str, np.ndarray] = {
            "tok_emb": rng.normal(0.0, 0.25, size=(vocab_size, d_model)),
            "pos_emb": rng.normal(0.0, 0.15, size=(seq_len, d_model)),
            "norm_f": np.ones(d_model, dtype=np.float64),
            "W_head": rng.normal(0.0, s, size=(d_model, num_classes)),
            "b_head": np.zeros(num_classes, dtype=np.float64),
        }
        for b in range(self.num_blocks):
            p = f"b{b}_"
            self.params[p + "norm1"] = np.ones(d_model, dtype=np.float64)
            self.params[p + "Wq"] = rng.normal(0.0, s, size=(d_model, d_model))
            self.params[p + "Wk"] = rng.normal(0.0, s, size=(d_model, d_model))
            self.params[p + "Wv"] = rng.normal(0.0, s, size=(d_model, d_model))
            self.params[p + "Wo"] = rng.normal(0.0, s / np.sqrt(2.0), size=(d_model, d_model))
            self.params[p + "norm2"] = np.ones(d_model, dtype=np.float64)
            self.params[p + "W1"] = rng.normal(0.0, s, size=(d_model, d_ff))
            self.params[p + "b1"] = np.zeros(d_ff, dtype=np.float64)
            self.params[p + "W2"] = rng.normal(0.0, 1.0 / np.sqrt(d_ff), size=(d_ff, d_model))
            self.params[p + "b2"] = np.zeros(d_model, dtype=np.float64)

        self.causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float64), k=1)
        self.frozen = False
        self._frozen_hash: Optional[str] = None

    def _block_forward(self, h: np.ndarray, b: int) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        B, S, D = h.shape
        H, Dh = self.n_heads, self.d_head
        p = f"b{b}_"

        h1, xh1, rms1 = rmsnorm_fwd(h, self.params[p + "norm1"])
        Q = (h1 @ self.params[p + "Wq"]).reshape(B, S, H, Dh).transpose(0, 2, 1, 3)
        K = (h1 @ self.params[p + "Wk"]).reshape(B, S, H, Dh).transpose(0, 2, 1, 3)
        V = (h1 @ self.params[p + "Wv"]).reshape(B, S, H, Dh).transpose(0, 2, 1, 3)

        scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(Dh) + self.causal_mask[None, None, :, :]
        attn = softmax(scores)  # (B, H, S, S)
        ctx = (attn @ V).transpose(0, 2, 1, 3).reshape(B, S, D)
        h_mid = h + ctx @ self.params[p + "Wo"]

        h2, xh2, rms2 = rmsnorm_fwd(h_mid, self.params[p + "norm2"])
        ff_pre = h2 @ self.params[p + "W1"] + self.params[p + "b1"]
        ff_act = _act_forward(ff_pre, "gelu")
        h_out = h_mid + ff_act @ self.params[p + "W2"] + self.params[p + "b2"]

        cache = {
            "h_in": h,
            "h1": h1, "xh1": xh1, "rms1": rms1,
            "Q": Q, "K": K, "V": V, "attn": attn, "ctx": ctx,
            "h_mid": h_mid,
            "h2": h2, "xh2": xh2, "rms2": rms2,
            "ff_pre": ff_pre, "ff_act": ff_act,
        }
        return h_out, cache

    def _block_backward(
        self, grad_out: np.ndarray, b: int, c: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        B, S, D = grad_out.shape
        H, Dh = self.n_heads, self.d_head
        p = f"b{b}_"
        grads: Dict[str, np.ndarray] = {}

        # MLP residual backward
        grad_h_mid = grad_out.copy()
        grad_out_2d = grad_out.reshape(-1, D)
        grads[p + "b2"] = np.sum(grad_out_2d, axis=0)
        grads[p + "W2"] = c["ff_act"].reshape(-1, self.d_ff).T @ grad_out_2d
        grad_ff_act = grad_out @ self.params[p + "W2"].T
        grad_ff_pre = grad_ff_act * _act_deriv(c["ff_pre"], "gelu")
        grad_ff_2d = grad_ff_pre.reshape(-1, self.d_ff)
        grads[p + "b1"] = np.sum(grad_ff_2d, axis=0)
        grads[p + "W1"] = c["h2"].reshape(-1, D).T @ grad_ff_2d
        grad_h2 = grad_ff_pre @ self.params[p + "W1"].T
        grad_h_mid_n, grads[p + "norm2"] = rmsnorm_bwd(
            grad_h2, c["h_mid"], self.params[p + "norm2"], c["xh2"], c["rms2"]
        )
        grad_h_mid += grad_h_mid_n

        # Attention residual backward
        grad_h_in = grad_h_mid.copy()
        grad_h_mid_2d = grad_h_mid.reshape(-1, D)
        grads[p + "Wo"] = c["ctx"].reshape(-1, D).T @ grad_h_mid_2d
        grad_ctx = (grad_h_mid @ self.params[p + "Wo"].T).reshape(B, S, H, Dh).transpose(0, 2, 1, 3)

        attn, V, Q, K = c["attn"], c["V"], c["Q"], c["K"]
        grad_attn = grad_ctx @ V.transpose(0, 1, 3, 2)
        grad_V = attn.transpose(0, 1, 3, 2) @ grad_ctx

        # Softmax Jacobian: d_scores = attn * (grad_attn - sum(grad_attn * attn, -1, keepdims=True))
        dot_a = np.sum(grad_attn * attn, axis=-1, keepdims=True)
        grad_scores = attn * (grad_attn - dot_a) / np.sqrt(Dh)

        grad_Q = grad_scores @ K
        grad_K = grad_scores.transpose(0, 1, 3, 2) @ Q

        gQ_flat = grad_Q.transpose(0, 2, 1, 3).reshape(-1, D)
        gK_flat = grad_K.transpose(0, 2, 1, 3).reshape(-1, D)
        gV_flat = grad_V.transpose(0, 2, 1, 3).reshape(-1, D)

        h1_2d = c["h1"].reshape(-1, D)
        grads[p + "Wq"] = h1_2d.T @ gQ_flat
        grads[p + "Wk"] = h1_2d.T @ gK_flat
        grads[p + "Wv"] = h1_2d.T @ gV_flat

        grad_h1 = (
            gQ_flat @ self.params[p + "Wq"].T
            + gK_flat @ self.params[p + "Wk"].T
            + gV_flat @ self.params[p + "Wv"].T
        ).reshape(B, S, D)
        grad_h_in_n, grads[p + "norm1"] = rmsnorm_bwd(
            grad_h1, c["h_in"], self.params[p + "norm1"], c["xh1"], c["rms1"]
        )
        grad_h_in += grad_h_in_n
        return grad_h_in, grads

    def forward_with_streams(self, tokens: np.ndarray) -> Tuple[np.ndarray, Dict[str, object]]:
        h0 = self.params["tok_emb"][tokens] + self.params["pos_emb"][None, :, :]
        h_b0, c0 = self._block_forward(h0, 0)
        h_b1, c1 = self._block_forward(h_b0, 1)
        last = h_b1[:, -1, :]
        last_norm, xh_f, rms_f = rmsnorm_fwd(last, self.params["norm_f"])
        logits = last_norm @ self.params["W_head"] + self.params["b_head"]
        cache = {
            "tokens": tokens,
            "h0": h0,
            "h_b0": h_b0,
            "h_b1": h_b1,
            "c0": c0,
            "c1": c1,
            "last": last,
            "last_norm": last_norm,
            "xh_f": xh_f,
            "rms_f": rms_f,
        }
        return logits, cache

    def forward(self, tokens: np.ndarray) -> np.ndarray:
        logits, _ = self.forward_with_streams(tokens)
        return logits

    def stream_after_block0(self, tokens: np.ndarray) -> np.ndarray:
        h0 = self.params["tok_emb"][tokens] + self.params["pos_emb"][None, :, :]
        h_b0, _ = self._block_forward(h0, 0)
        return h_b0

    def stream_after_block1(self, tokens: np.ndarray) -> np.ndarray:
        h0 = self.params["tok_emb"][tokens] + self.params["pos_emb"][None, :, :]
        h_b0, _ = self._block_forward(h0, 0)
        h_b1, _ = self._block_forward(h_b0, 1)
        return h_b1

    def forward_from_block0_stream(self, h_b0: np.ndarray) -> np.ndarray:
        """Run frozen Block 1 + final RMSNorm + classification head from Block-0 residual stream."""
        h_b1, _ = self._block_forward(h_b0, 1)
        last = h_b1[:, -1, :]
        last_norm, _, _ = rmsnorm_fwd(last, self.params["norm_f"])
        return last_norm @ self.params["W_head"] + self.params["b_head"]

    def forward_head(self, z_last: np.ndarray) -> np.ndarray:
        """Run frozen final RMSNorm + classification head from Block-1 last-token stream."""
        last_norm, _, _ = rmsnorm_fwd(z_last, self.params["norm_f"])
        return last_norm @ self.params["W_head"] + self.params["b_head"]

    def train(
        self,
        tokens: np.ndarray,
        y: np.ndarray,
        epochs: int = 160,
        lr: float = 8e-3,
        batch_size: int = 64,
        weight_decay: float = 1e-4,
        seed: int = 0,
        stop_loss: float = 0.015,
    ) -> List[float]:
        if self.frozen:
            raise RuntimeError("Cannot train frozen Transformer!")
        rng = np.random.default_rng(seed)
        n = tokens.shape[0]
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        losses: List[float] = []

        for _ in range(epochs):
            perm = rng.permutation(n)
            ep_loss = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                tb, yb = tokens[idx], y[idx]
                bs = tb.shape[0]

                logits, cache = self.forward_with_streams(tb)
                probs = softmax(logits)
                ep_loss += float(-np.mean(np.log(np.clip(probs[np.arange(bs), yb], 1e-12, 1.0))))
                batches += 1

                g_logits = probs
                g_logits[np.arange(bs), yb] -= 1.0
                g_logits /= bs

                grads: Dict[str, np.ndarray] = {}
                grads["b_head"] = np.sum(g_logits, axis=0)
                grads["W_head"] = cache["last_norm"].T @ g_logits
                g_last_norm = g_logits @ self.params["W_head"].T
                g_last, grads["norm_f"] = rmsnorm_bwd(
                    g_last_norm, cache["last"], self.params["norm_f"], cache["xh_f"], cache["rms_f"]
                )

                g_hb1 = np.zeros_like(cache["h_b1"])
                g_hb1[:, -1, :] = g_last
                g_hb0, g_b1 = self._block_backward(g_hb1, 1, cache["c1"])
                g_h0, g_b0 = self._block_backward(g_hb0, 0, cache["c0"])
                grads.update(g_b1)
                grads.update(g_b0)

                grads["pos_emb"] = np.sum(g_h0, axis=0)
                g_tok = np.zeros_like(self.params["tok_emb"])
                np.add.at(g_tok, tb, g_h0)
                grads["tok_emb"] = g_tok

                step += 1
                bc1 = 1.0 - (beta1 ** step)
                bc2 = 1.0 - (beta2 ** step)
                for k in self.params:
                    g = grads[k]
                    if self.params[k].ndim >= 2 and k != "pos_emb":
                        g = g + weight_decay * self.params[k]
                    m[k] = beta1 * m[k] + (1.0 - beta1) * g
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                    mh = m[k] / bc1
                    vh = v[k] / bc2
                    self.params[k] -= lr * mh / (np.sqrt(vh) + eps)

            avg_loss = ep_loss / max(batches, 1)
            losses.append(avg_loss)
            if avg_loss < stop_loss:
                break
        return losses

    def weight_hash(self) -> str:
        h = hashlib.sha256()
        for k in sorted(self.params):
            arr = self.params[k]
            h.update(k.encode("utf-8"))
            h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        return h.hexdigest()

    def freeze(self) -> str:
        self._frozen_hash = self.weight_hash()
        for arr in self.params.values():
            arr.flags.writeable = False
        self.frozen = True
        return self._frozen_hash

    def assert_frozen(self) -> None:
        if not self.frozen or self._frozen_hash is None:
            raise AssertionError("Transformer not frozen!")
        cur = self.weight_hash()
        if cur != self._frozen_hash:
            raise AssertionError(f"Frozen Transformer weight mutation: {cur} != {self._frozen_hash}")


def make_associative_sequence_dataset(
    n_train: int = 560, seed: int = 707
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate all 768 distinct length-6 associative lookup + modifier sequences (8 classes)
    and split strictly disjointly into train and completely unseen test sets.

    Layout: [k0, v0, k1, v1, modifier, query_key]
    - Keys in {0, 1, 2, 3} (k0 != k1 -> 12 ordered key pairs)
    - Values in {4, 5, 6, 7} (4^2 = 16 value pairs)
    - Modifier in {8, 9} (2 modifiers; 10 is neutral modifier mask token)
    - Query key in {k0, k1} (2 choices) -> 12 * 16 * 2 * 2 = 768 distinct sequences
    - Neutral key/val mask token: 11
    Target y in {0..7}: 2 * (matched_val - 4) + (modifier - 8)
    """
    rows = []
    ys = []
    yvs = []
    yms = []
    for k0 in range(4):
        for k1 in range(4):
            if k0 == k1:
                continue
            for v0 in range(4, 8):
                for v1 in range(4, 8):
                    for mod in (8, 9):
                        for q_idx in (0, 1):
                            q = k0 if q_idx == 0 else k1
                            v_match = v0 if q_idx == 0 else v1
                            rows.append([k0, v0, k1, v1, mod, q])
                            vc = v_match - 4
                            mb = mod - 8
                            yvs.append(vc)
                            yms.append(mb)
                            ys.append(2 * vc + mb)

    all_seq = np.array(rows, dtype=np.int64)
    all_y = np.array(ys, dtype=np.int64)
    all_yv = np.array(yvs, dtype=np.int64)
    all_ym = np.array(yms, dtype=np.int64)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(all_seq))
    tr_idx, te_idx = perm[:n_train], perm[n_train:]
    return (
        all_seq[tr_idx],
        all_y[tr_idx],
        all_yv[tr_idx],
        all_ym[tr_idx],
        all_seq[te_idx],
        all_y[te_idx],
    )


def run_exp07() -> Dict[str, object]:
    t0 = time.perf_counter()
    seq_tr, y_tr, yv_tr, ym_tr, seq_te, y_te = make_associative_sequence_dataset(
        n_train=560, seed=707
    )

    # 1) Equal-width pair (seq_len=6, d_model=24, n_heads=4, d_ff=48)
    Ta = FrozenMiniTransformer(vocab_size=12, seq_len=6, d_model=24, n_heads=4, d_ff=48, num_classes=8, seed=11)
    Tb = FrozenMiniTransformer(vocab_size=12, seq_len=6, d_model=24, n_heads=4, d_ff=48, num_classes=8, seed=29)
    Ta.train(seq_tr, y_tr, epochs=80, lr=1.5e-2, batch_size=140, seed=11, stop_loss=0.015)
    print(f"  Trained Ta acc_te={accuracy(Ta.forward(seq_te), y_te):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    Tb.train(seq_tr, y_tr, epochs=80, lr=1.5e-2, batch_size=140, seed=29, stop_loss=0.015)
    print(f"  Trained Tb acc_te={accuracy(Tb.forward(seq_te), y_te):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    Ta.freeze()
    Tb.freeze()

    acc_ta = accuracy(Ta.forward(seq_te), y_te)
    acc_tb = accuracy(Tb.forward(seq_te), y_te)

    # Residual stream after Block 0: shape (N, 6, 24)
    anc_n = 240
    Ha_anc = Ta.stream_after_block0(seq_tr[:anc_n])
    Hb_anc = Tb.stream_after_block0(seq_tr[:anc_n])
    Ha_te = Ta.stream_after_block0(seq_te)
    Hb_te = Tb.stream_after_block0(seq_te)

    # --- Mid-routing cut (Block 0 -> Block 1) ---
    acc_naive_b0 = accuracy(Tb.forward_from_block0_stream(Ha_te), y_te)

    # Pooled Block-0 alignment across all 6 token slots
    Ha_pool = Ha_anc.reshape(-1, 24)
    Hb_pool = Hb_anc.reshape(-1, 24)
    cka_b0_pooled = linear_cka(Ha_te.reshape(-1, 24), Hb_te.reshape(-1, 24))

    Q_res, mu_a, mu_b, _, _ = procrustes_transport(Ha_pool, Hb_pool)
    Ha_te_proc = apply_procrustes(Ha_te.reshape(-1, 24), Q_res, mu_a, mu_b).reshape(Ha_te.shape)
    acc_b0_pooled_proc = accuracy(Tb.forward_from_block0_stream(Ha_te_proc), y_te)

    T_res, mu_ar, mu_br, _ = ridge_transport(Ha_pool, Hb_pool, lam=1e-1)
    Ha_te_ridge = apply_ridge_transport(Ha_te.reshape(-1, 24), T_res, mu_ar, mu_br).reshape(Ha_te.shape)
    acc_b0_pooled_ridge = accuracy(Tb.forward_from_block0_stream(Ha_te_ridge), y_te)

    # Per-position Block-0 alignment
    perpos_ckas = [linear_cka(Ha_te[:, s, :], Hb_te[:, s, :]) for s in range(6)]
    cka_b0_perpos_mean = float(np.mean(perpos_ckas))
    Ha_perpos_ridge = np.zeros_like(Ha_te)
    for s in range(6):
        Ts, mas, mbs, _ = ridge_transport(Ha_anc[:, s, :], Hb_anc[:, s, :], lam=1e-1)
        Ha_perpos_ridge[:, s, :] = apply_ridge_transport(Ha_te[:, s, :], Ts, mas, mbs)
    acc_b0_perpos_ridge = accuracy(Tb.forward_from_block0_stream(Ha_perpos_ridge), y_te)

    # --- Post-routing semantic cut (Block 1 -> Frozen Head) ---
    Za1_anc = Ta.stream_after_block1(seq_tr[:anc_n])[:, -1, :]
    Zb1_anc = Tb.stream_after_block1(seq_tr[:anc_n])[:, -1, :]
    Za1_te = Ta.stream_after_block1(seq_te)[:, -1, :]
    Zb1_te = Tb.stream_after_block1(seq_te)[:, -1, :]

    acc_naive_b1 = accuracy(Tb.forward_head(Za1_te), y_te)
    cka_b1 = linear_cka(Za1_te, Zb1_te)

    Q1, m1a, m1b, _, _ = procrustes_transport(Za1_anc, Zb1_anc)
    acc_b1_proc = accuracy(Tb.forward_head(apply_procrustes(Za1_te, Q1, m1a, m1b)), y_te)

    T1, m1ar, m1br, _ = ridge_transport(Za1_anc, Zb1_anc, lam=1e-1)
    acc_b1_ridge = accuracy(Tb.forward_head(apply_ridge_transport(Za1_te, T1, m1ar, m1br)), y_te)

    # 2) Mismatched-width Frozen Transformer (d_model=24 -> d_model=32)
    Tc = FrozenMiniTransformer(vocab_size=12, seq_len=6, d_model=32, n_heads=4, d_ff=64, num_classes=8, seed=37)
    Tc.train(seq_tr, y_tr, epochs=130, lr=1.5e-2, batch_size=140, seed=37, stop_loss=0.015)
    print(f"  Trained Tc acc_te={accuracy(Tc.forward(seq_te), y_te):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    Tc.freeze()
    acc_tc = accuracy(Tc.forward(seq_te), y_te)

    Zc1_anc = Tc.stream_after_block1(seq_tr[:anc_n])[:, -1, :]
    T1_mis, m1am, m1cm, _ = ridge_transport(Za1_anc, Zc1_anc, lam=1e-1)
    acc_b1_mis = accuracy(Tc.forward_head(apply_ridge_transport(Za1_te, T1_mis, m1am, m1cm)), y_te)

    # 3) Partial-view specialist Transformers composed via closed-form bilinear fusion
    # Specialist T_val sees sequences with modifier position 4 masked (token 10) -> predicts 4 value classes
    seq_tr_val = seq_tr.copy()
    seq_tr_val[:, 4] = 10
    seq_te_val = seq_te.copy()
    seq_te_val[:, 4] = 10

    # Specialist T_mod sees sequences with key-value slots masked (token 11) -> predicts 2 modifier classes
    seq_tr_mod = seq_tr.copy()
    seq_tr_mod[:, :4] = 11
    seq_tr_mod[:, 5] = 11
    seq_te_mod = seq_te.copy()
    seq_te_mod[:, :4] = 11
    seq_te_mod[:, 5] = 11

    T_val = FrozenMiniTransformer(vocab_size=12, seq_len=6, d_model=20, n_heads=4, d_ff=40, num_classes=4, seed=61)
    T_mod = FrozenMiniTransformer(vocab_size=12, seq_len=6, d_model=12, n_heads=2, d_ff=24, num_classes=2, seed=62)
    T_val.train(seq_tr_val, yv_tr, epochs=80, lr=1.5e-2, batch_size=140, seed=61, stop_loss=0.015)
    T_mod.train(seq_tr_mod, ym_tr, epochs=50, lr=1.5e-2, batch_size=140, seed=62, stop_loss=0.015)
    print(f"  Trained T_val & T_mod ({time.perf_counter()-t0:.1f}s)", flush=True)
    T_val.freeze()
    T_mod.freeze()

    # Best possible 8-class accuracy any single specialist could get on masked view
    yv_te = y_te // 2
    acc_val_4cls = accuracy(T_val.forward(seq_te_val), yv_te)
    acc_mod_2cls = accuracy(T_mod.forward(seq_te_mod), y_te % 2)
    single_8cls_ceiling = max(0.5 * acc_val_4cls, 0.25 * acc_mod_2cls)

    Zv_tr = T_val.stream_after_block1(seq_tr_val)[:, -1, :]
    Zm_tr = T_mod.stream_after_block1(seq_tr_mod)[:, -1, :]
    Zv_te = T_val.stream_after_block1(seq_te_val)[:, -1, :]
    Zm_te = T_mod.stream_after_block1(seq_te_mod)[:, -1, :]

    bilin_pred, _ = closed_form_bilinear_composer(Zv_tr, Zm_tr, y_tr, num_classes=8, lam=1e-1)
    acc_spec_composed = accuracy(bilin_pred(Zv_te, Zm_te), y_te)

    for m in (Ta, Tb, Tc, T_val, T_mod):
        m.assert_frozen()

    elapsed = time.perf_counter() - t0
    passed = (
        acc_ta >= 0.95
        and acc_tb >= 0.95
        and acc_tc >= 0.95
        and acc_naive_b0 < 0.30
        and acc_naive_b1 < 0.35
        and acc_b0_perpos_ridge > acc_b0_pooled_ridge
        and cka_b1 > cka_b0_perpos_mean
        and acc_b1_proc >= 0.95 * acc_tb
        and acc_b1_ridge >= 0.95 * acc_tb
        and acc_b1_mis >= 0.95 * acc_tc
        and acc_spec_composed >= 0.95
        and acc_spec_composed > single_8cls_ceiling + 0.35
    )

    result = {
        "experiment": "EXP-07",
        "theorem": "Theorem 7 (Transformer Algorithmic-Boundary & Post-Routing Composition)",
        "passed": bool(passed),
        "elapsed_sec": round(elapsed, 3),
        "native_Ta_acc": round(acc_ta, 4),
        "native_Tb_acc": round(acc_tb, 4),
        "native_Tc32_acc": round(acc_tc, 4),
        "naive_block0_stitch_acc": round(acc_naive_b0, 4),
        "block0_pooled_cka": round(cka_b0_pooled, 4),
        "block0_pooled_procrustes_acc": round(acc_b0_pooled_proc, 4),
        "block0_pooled_ridge_acc": round(acc_b0_pooled_ridge, 4),
        "block0_perpos_cka_mean": round(cka_b0_perpos_mean, 4),
        "block0_perpos_ridge_acc": round(acc_b0_perpos_ridge, 4),
        "naive_block1_stitch_acc": round(acc_naive_b1, 4),
        "block1_cka": round(cka_b1, 4),
        "block1_procrustes_acc": round(acc_b1_proc, 4),
        "block1_ridge_acc": round(acc_b1_ridge, 4),
        "block1_mismatched_24_to_32_ridge_acc": round(acc_b1_mis, 4),
        "block1_mismatched_recovery_ratio": round(acc_b1_mis / acc_tc, 4),
        "specialist_val_4cls_acc": round(acc_val_4cls, 4),
        "specialist_mod_2cls_acc": round(acc_mod_2cls, 4),
        "single_specialist_8cls_ceiling": round(single_8cls_ceiling, 4),
        "frozen_bilinear_8cls_composed_acc": round(acc_spec_composed, 4),
        "weights_immutable": True,
    }

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "iter2_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    status = "PASS" if passed else "FAIL"
    print(f"=== ACNA Iteration 2 (Mini-Transformer) [{status}] ({elapsed:.2f}s) ===")
    for k, v in result.items():
        if k not in ("experiment", "theorem", "passed"):
            print(f"   {k}: {v}")
    print(f"Saved: {out_path}")
    if not passed:
        raise SystemExit(1)
    return result


if __name__ == "__main__":
    run_exp07()
