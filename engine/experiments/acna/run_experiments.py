"""Iteration 1 Experimental Suite for ACNA Theorems 1 through 6.

Run:
  /home/ticket/workspaces/lila/environment/.venv/bin/python \
    /home/ticket/workspaces/lila/source/engine/experiments/acna/run_experiments.py
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np

from acna_core import (
    FrozenMLP,
    accuracy,
    apply_procrustes,
    apply_ridge_transport,
    closed_form_bilinear_composer,
    closed_form_linear_readout,
    compute_predictive_fisher,
    coupled_lyapunov_inference,
    cross_entropy_loss,
    fisher_nullspace_projector,
    linear_cka,
    mutual_information_binned,
    procrustes_transport,
    relative_representation,
    ridge_transport,
)


def make_latent_manifold_dataset(
    n_train: int = 800,
    n_test: int = 400,
    n_classes: int = 8,
    latent_dim: int = 8,
    obs_dim: int = 16,
    noise_std: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate structured multi-class data lying near an r-dim latent manifold."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.5, size=(n_classes, latent_dim))
    proj = np.linalg.qr(rng.normal(0.0, 1.0, size=(obs_dim, latent_dim)))[0].T  # (r, obs_dim)

    def sample(n: int) -> Tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, n_classes, size=n)
        z = centers[y] + rng.normal(0.0, 0.35, size=(n, latent_dim))
        x = z @ proj + rng.normal(0.0, noise_std, size=(n, obs_dim))
        return x, y

    X_tr, y_tr = sample(n_train)
    X_te, y_te = sample(n_test)
    return X_tr, y_tr, X_te, y_te


def exp01_gauge_barrier() -> Dict[str, object]:
    """EXP-01 (Theorem 1): Gauge non-identifiability & naive stitching collapse."""
    X_tr, y_tr, X_te, y_te = make_latent_manifold_dataset(seed=101)

    A = FrozenMLP([16, 48, 32, 8], activation="tanh", seed=11)
    B = FrozenMLP([16, 48, 32, 8], activation="tanh", seed=29)
    A.train(X_tr, y_tr, epochs=220, lr=1.5e-2, seed=11)
    B.train(X_tr, y_tr, epochs=220, lr=1.5e-2, seed=29)
    A.freeze()
    B.freeze()

    acc_a = accuracy(A.forward(X_te), y_te)
    acc_b = accuracy(B.forward(X_te), y_te)

    z_a_te = A.forward_to(X_te, layer_idx=1)
    z_b_te = B.forward_to(X_te, layer_idx=1)

    naive_stitch_acc = accuracy(B.forward_from(z_a_te, layer_idx=1), y_te)
    naive_avg_acc = accuracy(B.forward_from(0.5 * (z_a_te + z_b_te), layer_idx=1), y_te)

    # Exact discrete O(d) signed-permutation gauge g = P * D on tanh network
    rng = np.random.default_rng(7)
    perm = rng.permutation(32)
    signs = rng.choice([-1.0, 1.0], size=32)
    G_pd = np.eye(32, dtype=np.float64)[perm] * signs[None, :]
    B_gauged = B.apply_orthogonal_gauge(layer_idx=1, Q=G_pd)
    gauge_func_diff = float(np.max(np.abs(B_gauged.forward(X_te) - B.forward(X_te))))
    gauged_naive_stitch = accuracy(B_gauged.forward_from(z_b_te, layer_idx=1), y_te)

    # Expected inner product decay under random Haar O(d)
    Q_haar, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    cos_raw = np.sum(z_a_te * z_b_te, axis=1) / (
        np.linalg.norm(z_a_te, axis=1) * np.linalg.norm(z_b_te, axis=1) + 1e-12
    )
    z_rot = z_b_te @ Q_haar
    cos_haar = np.sum(z_rot * z_b_te, axis=1) / (
        np.linalg.norm(z_rot, axis=1) * np.linalg.norm(z_b_te, axis=1) + 1e-12
    )

    A.assert_frozen()
    B.assert_frozen()
    B_gauged.assert_frozen()

    native_min = min(acc_a, acc_b)
    drop = native_min - naive_stitch_acc
    passed = (
        native_min >= 0.90
        and drop >= 0.30
        and gauge_func_diff < 1e-11
        and (acc_b - gauged_naive_stitch) >= 0.30
    )

    return {
        "experiment": "EXP-01",
        "theorem": "Theorem 1 (Gauge Barrier)",
        "passed": bool(passed),
        "acc_A": round(acc_a, 4),
        "acc_B": round(acc_b, 4),
        "naive_stitch_acc": round(naive_stitch_acc, 4),
        "naive_avg_acc": round(naive_avg_acc, 4),
        "accuracy_drop_pp": round(drop * 100.0, 2),
        "exact_gauge_output_diff": gauge_func_diff,
        "gauged_self_stitch_acc": round(gauged_naive_stitch, 4),
        "mean_cosine_independent": round(float(np.mean(cos_raw)), 4),
        "mean_cosine_haar": round(float(np.mean(cos_haar)), 4),
        "weights_immutable": True,
    }


def exp02_parallel_transport() -> Dict[str, object]:
    """EXP-02 (Theorem 2): Procrustes & Ridge parallel transport + Lipschitz bound."""
    X_tr, y_tr, X_te, y_te = make_latent_manifold_dataset(seed=202)
    X_anc = X_tr[:128]  # Unlabeled shared anchor probes

    # 1) Equal-width pair (d_A = d_B = 32)
    A = FrozenMLP([16, 48, 32, 8], activation="tanh", seed=3)
    B = FrozenMLP([16, 48, 32, 8], activation="tanh", seed=5)
    A.train(X_tr, y_tr, epochs=220, lr=1.5e-2, seed=3)
    B.train(X_tr, y_tr, epochs=220, lr=1.5e-2, seed=5)
    A.freeze()
    B.freeze()

    Za_anc = A.forward_to(X_anc, layer_idx=1)
    Zb_anc = B.forward_to(X_anc, layer_idx=1)
    Za_te = A.forward_to(X_te, layer_idx=1)
    Zb_te = B.forward_to(X_te, layer_idx=1)

    acc_b = accuracy(B.forward(X_te), y_te)
    cka_eq = linear_cka(Za_te, Zb_te)

    Q, mu_a, mu_b, e_proc, _ = procrustes_transport(Za_anc, Zb_anc)
    Za_proc = apply_procrustes(Za_te, Q, mu_a, mu_b)
    acc_proc = accuracy(B.forward_from(Za_proc, layer_idx=1), y_te)

    T_eq, mu_a_r, mu_b_r, e_ridge = ridge_transport(Za_anc, Zb_anc, lam=1e-1)
    Za_ridge = apply_ridge_transport(Za_te, T_eq, mu_a_r, mu_b_r)
    acc_ridge_eq = accuracy(B.forward_from(Za_ridge, layer_idx=1), y_te)

    # Check Lipschitz output error bound on every test sample
    L_B = B.tail_lipschitz_bound(layer_idx=1)
    out_diff = np.linalg.norm(
        B.forward_from(Za_proc, layer_idx=1) - B.forward_from(Zb_te, layer_idx=1), axis=1
    )
    rep_diff = np.linalg.norm(Za_proc - Zb_te, axis=1)
    lip_violations = int(np.sum(out_diff > L_B * rep_diff + 1e-9))

    # 2) Mismatched-width pair (d_A = 48, d_B = 24)
    A_wide = FrozenMLP([16, 64, 48, 8], activation="tanh", seed=17)
    B_narrow = FrozenMLP([16, 40, 24, 8], activation="tanh", seed=19)
    A_wide.train(X_tr, y_tr, epochs=220, lr=1.5e-2, seed=17)
    B_narrow.train(X_tr, y_tr, epochs=220, lr=1.5e-2, seed=19)
    A_wide.freeze()
    B_narrow.freeze()

    Zw_anc = A_wide.forward_to(X_anc, layer_idx=1)
    Zn_anc = B_narrow.forward_to(X_anc, layer_idx=1)
    Zw_te = A_wide.forward_to(X_te, layer_idx=1)
    acc_bn = accuracy(B_narrow.forward(X_te), y_te)

    T_mis, mw, mn, e_mis = ridge_transport(Zw_anc, Zn_anc, lam=1e-1)
    Zw_aligned = apply_ridge_transport(Zw_te, T_mis, mw, mn)
    acc_mis = accuracy(B_narrow.forward_from(Zw_aligned, layer_idx=1), y_te)
    cka_mis = linear_cka(Zw_te, B_narrow.forward_to(X_te, layer_idx=1))

    # 3) Negative control: model trained on statistically independent input/task manifold
    rng = np.random.default_rng(99)
    X_indep_tr = rng.normal(0.0, 1.0, size=X_tr.shape)
    X_indep_te = rng.normal(0.0, 1.0, size=X_te.shape)
    y_indep_tr = rng.integers(0, 8, size=len(y_tr))
    y_indep_te = rng.integers(0, 8, size=len(y_te))
    C_indep = FrozenMLP([16, 48, 32, 8], activation="tanh", seed=41)
    C_indep.train(X_indep_tr, y_indep_tr, epochs=150, lr=1.5e-2, seed=41)
    C_indep.freeze()
    Zc_anc = C_indep.forward_to(X_indep_tr[:128], layer_idx=1)
    Zc_te = C_indep.forward_to(X_indep_te, layer_idx=1)
    cka_neg = linear_cka(Za_te, Zc_te)
    Q_neg, m1, m2, e_neg, _ = procrustes_transport(Za_anc, Zc_anc)
    acc_neg = accuracy(C_indep.forward_from(apply_procrustes(Za_te, Q_neg, m1, m2), layer_idx=1), y_indep_te)

    for m in (A, B, A_wide, B_narrow, C_indep):
        m.assert_frozen()

    passed = (
        acc_proc >= 0.90 * acc_b
        and acc_ridge_eq >= 0.90 * acc_b
        and acc_mis >= 0.90 * acc_bn
        and lip_violations == 0
        and cka_neg < 0.25 * cka_eq
        and acc_neg < 0.30
    )

    return {
        "experiment": "EXP-02",
        "theorem": "Theorem 2 (Parallel-Transport & Lipschitz Bound)",
        "passed": bool(passed),
        "native_B_acc": round(acc_b, 4),
        "procrustes_acc": round(acc_proc, 4),
        "procrustes_recovery_ratio": round(acc_proc / acc_b, 4),
        "ridge_equal_acc": round(acc_ridge_eq, 4),
        "native_Bnarrow_acc": round(acc_bn, 4),
        "mismatched_ridge_acc": round(acc_mis, 4),
        "mismatched_recovery_ratio": round(acc_mis / acc_bn, 4),
        "cka_equal": round(cka_eq, 4),
        "cka_mismatched": round(cka_mis, 4),
        "cka_negative_control": round(cka_neg, 4),
        "neg_control_stitched_acc": round(acc_neg, 4),
        "tail_lipschitz_L_B": round(L_B, 4),
        "mean_lip_ratio": round(float(np.mean(out_diff / (L_B * rep_diff + 1e-12))), 4),
        "lipschitz_violations": lip_violations,
        "weights_immutable": True,
    }


def exp03_relative_protocol() -> Dict[str, object]:
    """EXP-03 (Theorem 3): Gauge-invariant relative representation & K~r phase transition."""
    latent_r = 8
    X_tr, y_tr, X_te, y_te = make_latent_manifold_dataset(
        n_train=900, n_test=400, n_classes=8, latent_dim=latent_r, obs_dim=16, noise_std=0.2, seed=303
    )

    # Three heterogeneous frozen architectures (varying widths, depths, activations)
    M_a = FrozenMLP([16, 48, 24, 8], activation="tanh", seed=1)
    M_b = FrozenMLP([16, 64, 40, 8], activation="relu", seed=2)
    M_c = FrozenMLP([16, 56, 56, 56, 8], activation="silu", seed=3)

    M_a.train(X_tr, y_tr, epochs=220, lr=1.2e-2, seed=1)
    M_b.train(X_tr, y_tr, epochs=220, lr=1.2e-2, seed=2)
    M_c.train(X_tr, y_tr, epochs=220, lr=1.0e-2, seed=3)
    for m in (M_a, M_b, M_c):
        m.freeze()

    acc_native = {
        "A": accuracy(M_a.forward(X_te), y_te),
        "B": accuracy(M_b.forward(X_te), y_te),
        "C": accuracy(M_c.forward(X_te), y_te),
    }

    Za_tr, Za_te = M_a.forward_to(X_tr, 1), M_a.forward_to(X_te, 1)
    Zb_tr, Zb_te = M_b.forward_to(X_tr, 1), M_b.forward_to(X_te, 1)
    Zc_tr, Zc_te = M_c.forward_to(X_tr, 2), M_c.forward_to(X_te, 2)

    # Verify exact O(d) invariance of relative representation
    rng = np.random.default_rng(12)
    Q_rand, _ = np.linalg.qr(rng.normal(size=(24, 24)))
    phi_orig = relative_representation(Za_te, Za_tr[:32])
    phi_rot = relative_representation(Za_te @ Q_rand, Za_tr[:32] @ Q_rand)
    gauge_invariance_err = float(np.max(np.abs(phi_orig - phi_rot)))

    # Sweep anchor count K across intrinsic dimension r=8
    K_grid = [2, 4, 6, 8, 12, 16, 32, 64]
    sweep = []
    best_transfer_b = 0.0
    best_transfer_c = 0.0
    for K in K_grid:
        anc_idx = np.arange(K)
        # Canonical readout trained ONLY on model A's relative coordinates Phi_A
        phi_a_tr = relative_representation(Za_tr, Za_tr[anc_idx])
        readout = closed_form_linear_readout(phi_a_tr, y_tr, num_classes=8, lam=1e-2)

        # Evaluate frozen B and C zero-shot on A's readout with zero recalibration!
        phi_a_te = relative_representation(Za_te, Za_tr[anc_idx])
        phi_b_te = relative_representation(Zb_te, Zb_tr[anc_idx])
        phi_c_te = relative_representation(Zc_te, Zc_tr[anc_idx])

        acc_a_phi = accuracy(readout(phi_a_te), y_te)
        acc_b_phi = accuracy(readout(phi_b_te), y_te)
        acc_c_phi = accuracy(readout(phi_c_te), y_te)
        sweep.append({
            "K": K,
            "A_in_phi": round(acc_a_phi, 4),
            "B_zero_shot_via_A_readout": round(acc_b_phi, 4),
            "C_zero_shot_via_A_readout": round(acc_c_phi, 4),
        })
        if K == 64:
            best_transfer_b = acc_b_phi
            best_transfer_c = acc_c_phi

    for m in (M_a, M_b, M_c):
        m.assert_frozen()

    phase_jump = sweep[-1]["B_zero_shot_via_A_readout"] - sweep[0]["B_zero_shot_via_A_readout"]
    passed = (
        gauge_invariance_err < 1e-12
        and best_transfer_b >= 0.88 * acc_native["B"]
        and best_transfer_c >= 0.88 * acc_native["C"]
        and phase_jump >= 0.30
    )

    return {
        "experiment": "EXP-03",
        "theorem": "Theorem 3 (Gauge-Invariant Relative Protocol)",
        "passed": bool(passed),
        "intrinsic_dim_r": latent_r,
        "native_accs": {k: round(v, 4) for k, v in acc_native.items()},
        "exact_Od_invariance_max_err": gauge_invariance_err,
        "transfer_B_at_K64": round(best_transfer_b, 4),
        "transfer_C_at_K64": round(best_transfer_c, 4),
        "phase_transition_gain_K2_to_K64": round(phase_jump, 4),
        "K_sweep": sweep,
        "weights_immutable": True,
    }


def exp04_fisher_conservation() -> Dict[str, object]:
    """EXP-04 (Theorem 4): Fisher-nullspace non-destructive conservation & capacity escape."""
    rng = np.random.default_rng(404)

    def make_dual_task(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # 16D input: first 4 dims encode Task 1 (4 classes, moderate margin), next 4 dims encode Task 2
        y1 = rng.integers(0, 4, size=n)
        y2 = rng.integers(0, 4, size=n)
        c1 = np.array([[1.2, 1.2, 0, 0], [-1.2, 1.2, 0, 0], [-1.2, -1.2, 0, 0], [1.2, -1.2, 0, 0]], dtype=np.float64)
        c2 = np.array([[1.8, 0, 1.8, 0], [-1.8, 0, 1.8, 0], [-1.8, 0, -1.8, 0], [1.8, 0, -1.8, 0]], dtype=np.float64)
        X = np.zeros((n, 16), dtype=np.float64)
        X[:, :4] = c1[y1] + rng.normal(0.0, 0.35, size=(n, 4))
        X[:, 4:8] = c2[y2] + rng.normal(0.0, 0.35, size=(n, 4))
        X[:, 8:] = rng.normal(0.0, 0.5, size=(n, 8))
        return X, y1, y2

    X_tr, y1_tr, y2_tr = make_dual_task(900)
    X_te, y1_te, y2_te = make_dual_task(400)

    # Base model A trained ONLY on Task 1 in d=48 hidden space (with weight decay so nullspace is clean)
    A = FrozenMLP([16, 48, 48, 4], activation="tanh", seed=10)
    A.train(X_tr, y1_tr, epochs=180, lr=1.2e-2, weight_decay=5e-3, seed=10)
    A.freeze()

    # Specialist B trained ONLY on Task 2
    B = FrozenMLP([16, 32, 24, 4], activation="tanh", seed=20)
    B.train(X_tr, y2_tr, epochs=180, lr=1.2e-2, weight_decay=2e-3, seed=20)
    B.freeze()

    # Map B's representation into A's hidden space via fixed random isometric lift (simulating unaligned injection)
    Za_tr = A.forward_to(X_tr, layer_idx=1)
    Za_te = A.forward_to(X_te, layer_idx=1)
    Zb_tr = B.forward_to(X_tr, layer_idx=1)
    Zb_te = B.forward_to(X_te, layer_idx=1)

    # Normalize Zb scale to match Za norm
    Zb_tr_s = Zb_tr / (np.std(Zb_tr) + 1e-12) * np.std(Za_tr)
    Zb_te_s = Zb_te / (np.std(Zb_te) + 1e-12) * np.std(Za_tr)
    U_lift, _ = np.linalg.qr(rng.normal(size=(48, 24)))
    delta_tr = Zb_tr_s @ U_lift.T
    delta_te = Zb_te_s @ U_lift.T

    # Predictive Activation Fisher F_A at layer 1
    F_A = compute_predictive_fisher(A, X_tr, layer_idx=1)
    P_perp, eigvals, retained_k = fisher_nullspace_projector(F_A, energy_threshold=0.98, min_null_dims=8)

    base_logits = A.forward_from(Za_te, layer_idx=1)
    base_acc1 = accuracy(base_logits, y1_te)
    base_loss1 = cross_entropy_loss(base_logits, y1_te)

    # Check quadratic Fisher loss prediction at small alpha = 0.25
    # Exact Taylor: dL = E[g^T dh] + 0.5 * E[dh^T F_A dh]
    alpha_small = 0.25
    dh_small = alpha_small * delta_te
    grad_te = A.activation_grad(X_te, y1_te, layer_idx=1)
    first_order = float(np.mean(np.sum(grad_te * dh_small, axis=1)))
    second_order = float(0.5 * np.mean(np.sum((dh_small @ F_A) * dh_small, axis=1)))
    pred_dL = first_order + second_order
    actual_dL = cross_entropy_loss(A.forward_from(Za_te + dh_small, layer_idx=1), y1_te) - base_loss1

    # Compare Unprojected vs Fisher-Nullspace Projected across injection strengths
    sweep = []
    for alpha in [0.0, 0.5, 1.0, 2.5, 5.0]:
        h_unproj_te = Za_te + alpha * delta_te
        h_proj_te = Za_te + alpha * (delta_te @ P_perp.T)
        h_proj_tr = Za_tr + alpha * (delta_tr @ P_perp.T)

        acc1_unproj = accuracy(A.forward_from(h_unproj_te, layer_idx=1), y1_te)
        acc1_proj = accuracy(A.forward_from(h_proj_te, layer_idx=1), y1_te)

        # Verify Task 2 signal survives inside the Fisher-nullspace-injected representation!
        if alpha > 0.0:
            ro2 = closed_form_linear_readout(h_proj_tr, y2_tr, num_classes=4, lam=1e-2)
            acc2_in_nullspace = accuracy(ro2(h_proj_te), y2_te)
        else:
            ro2_base = closed_form_linear_readout(Za_tr, y2_tr, num_classes=4, lam=1e-2)
            acc2_in_nullspace = accuracy(ro2_base(Za_te), y2_te)

        sweep.append({
            "alpha": alpha,
            "acc1_unprojected": round(acc1_unproj, 4),
            "acc1_fisher_nullspace": round(acc1_proj, 4),
            "acc2_recoverable_from_hA": round(acc2_in_nullspace, 4),
        })

    # Saturation failure regime: tiny d=8 hidden space forced to solve 8-class full-rank task
    X_sat_tr, y_sat_tr, X_sat_te, y_sat_te = make_latent_manifold_dataset(
        n_train=700, n_test=300, n_classes=8, latent_dim=8, obs_dim=16, noise_std=0.2, seed=409
    )
    A_sat = FrozenMLP([16, 16, 8, 8], activation="tanh", seed=33)
    A_sat.train(X_sat_tr, y_sat_tr, epochs=180, lr=1.5e-2, seed=33)
    A_sat.freeze()
    F_sat = compute_predictive_fisher(A_sat, X_sat_tr, layer_idx=1)
    _, eig_sat, k_sat = fisher_nullspace_projector(F_sat, energy_threshold=0.98, min_null_dims=1)

    # Direct-sum escape Z_A (+) Z_B
    Z_ds_tr = np.hstack([A_sat.forward_to(X_sat_tr, 1), B.forward_to(X_tr[:700], 1)])
    Z_ds_te = np.hstack([A_sat.forward_to(X_sat_te, 1), B.forward_to(X_te[:300], 1)])
    ro_ds1 = closed_form_linear_readout(Z_ds_tr, y_sat_tr, num_classes=8, lam=1e-2)
    ro_ds2 = closed_form_linear_readout(Z_ds_tr, y2_tr[:700], num_classes=4, lam=1e-2)
    ds_acc1 = accuracy(ro_ds1(Z_ds_te), y_sat_te)
    ds_acc2 = accuracy(ro_ds2(Z_ds_te), y2_te[:300])

    for m in (A, B, A_sat):
        m.assert_frozen()

    at_alpha1 = [r for r in sweep if r["alpha"] == 1.0][0]
    at_alpha5 = [r for r in sweep if r["alpha"] == 5.0][0]
    fisher_rel_err = abs(actual_dL - pred_dL) / max(abs(actual_dL), 1e-6)

    passed = (
        at_alpha1["acc1_fisher_nullspace"] >= 0.98 * base_acc1
        and at_alpha5["acc1_fisher_nullspace"] >= 0.98 * base_acc1
        and at_alpha5["acc1_fisher_nullspace"] > at_alpha5["acc1_unprojected"] + 0.10
        and at_alpha1["acc2_recoverable_from_hA"] >= 0.90
        and fisher_rel_err < 0.35
        and ds_acc1 >= 0.90
        and ds_acc2 >= 0.90
    )

    return {
        "experiment": "EXP-04",
        "theorem": "Theorem 4 (Fisher-Orthogonal Conservation)",
        "passed": bool(passed),
        "base_acc1": round(base_acc1, 4),
        "fisher_retained_k_of_48": retained_k,
        "fisher_eig_ratio_top_vs_null": round(float(eigvals[0] / (eigvals[retained_k] + 1e-12)), 2),
        "small_alpha_actual_dL": round(actual_dL, 5),
        "small_alpha_fisher_pred_dL": round(pred_dL, 5),
        "fisher_pred_rel_err": round(fisher_rel_err, 4),
        "injection_sweep": sweep,
        "saturated_k_of_8": k_sat,
        "direct_sum_escape_acc1": round(ds_acc1, 4),
        "direct_sum_escape_acc2": round(ds_acc2, 4),
        "weights_immutable": True,
    }


def exp05_lyapunov_dynamics() -> Dict[str, object]:
    """EXP-05 (Theorem 5): Coupled bidirectional inference, Lyapunov descent & bifurcation."""
    rng = np.random.default_rng(505)
    # 8 classes structured as 4 quadrants (dims 0..3) x 2 half-spaces (dims 4..7) in 8D latent space.
    # View A sees dims 0..3 cleanly and dims 4..7 heavily corrupted -> A alone caps around ~50% (confuses pairs).
    # View B sees dims 4..7 cleanly and dims 0..3 heavily corrupted -> B alone caps around ~25-45%.
    n_classes = 8
    latent_dim = 8
    c_quad = np.array([[2, 2, 0, 0], [-2, 2, 0, 0], [-2, -2, 0, 0], [2, -2, 0, 0]], dtype=np.float64)
    c_half = np.array([[2, 2, 0, 0], [-2, -2, 0, 0]], dtype=np.float64)
    centers = np.zeros((n_classes, latent_dim), dtype=np.float64)
    for c in range(n_classes):
        centers[c, :4] = c_quad[c // 2]
        centers[c, 4:] = c_half[c % 2]

    Qa_fix, _ = np.linalg.qr(rng.normal(size=(latent_dim, latent_dim)))
    Qb_fix, _ = np.linalg.qr(rng.normal(size=(latent_dim, latent_dim)))

    def sample_consistent(n: int, noise_bad: float = 2.1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = rng.integers(0, n_classes, size=n)
        z = centers[y] + rng.normal(0.0, 0.2, size=(n, latent_dim))
        noise_a = np.hstack([rng.normal(0.0, 0.25, size=(n, 4)), rng.normal(0.0, noise_bad, size=(n, 4))])
        noise_b = np.hstack([rng.normal(0.0, noise_bad, size=(n, 4)), rng.normal(0.0, 0.25, size=(n, 4))])
        return (z + noise_a) @ Qa_fix, (z + noise_b) @ Qb_fix, y

    Xa_tr, Xb_tr, y_tr = sample_consistent(900)
    Xa_te, Xb_te, y_te = sample_consistent(450)

    A = FrozenMLP([8, 40, 24, n_classes], activation="tanh", seed=51)
    B = FrozenMLP([8, 40, 24, n_classes], activation="tanh", seed=52)
    A.train(Xa_tr, y_tr, epochs=160, lr=1.2e-2, seed=51)
    B.train(Xb_tr, y_tr, epochs=160, lr=1.2e-2, seed=52)
    A.freeze()
    B.freeze()

    acc_a_only = accuracy(A.forward(Xa_te), y_te)
    acc_b_only = accuracy(B.forward(Xb_te), y_te)

    # Closed-form Procrustes connection on anchor slice (unlabeled pairs)
    Za_anc = A.forward_to(Xa_tr[:200], layer_idx=1)
    Zb_anc = B.forward_to(Xb_tr[:200], layer_idx=1)
    Q_ab, mu_a, mu_b, _, _ = procrustes_transport(Za_anc, Zb_anc, center=True)

    Za_te0 = A.forward_to(Xa_te, layer_idx=1) - mu_a
    Zb_te0 = B.forward_to(Xb_te, layer_idx=1) - mu_b

    alpha_results = []
    best_fused_acc = 0.0
    all_monotone = True
    blowup_observed = False

    for alpha in [0.0, 0.25, 0.5, 0.75, 1.15]:
        za_h, zb_h, e_h, rho = coupled_lyapunov_inference(Za_te0, Zb_te0, Q_ab, alpha=alpha, steps=25)
        diffs = np.diff(e_h)
        monotone = bool(np.all(diffs <= 1e-10))
        norm_final = float(np.mean(np.linalg.norm(za_h[-1], axis=1)))

        if alpha < 1.0:
            all_monotone = all_monotone and monotone
            # Evaluate coupled consensus state in A's frozen tail and B's frozen tail
            logits_a_fused = A.forward_from(za_h[-1] + mu_a, layer_idx=1)
            logits_b_fused = B.forward_from(zb_h[-1] + mu_b, layer_idx=1)
            acc_a_f = accuracy(logits_a_fused, y_te)
            acc_b_f = accuracy(logits_b_fused, y_te)
            acc_ens_logits = accuracy(0.5 * (logits_a_fused + logits_b_fused), y_te)
            best_fused_acc = max(best_fused_acc, acc_a_f, acc_b_f)
        else:
            acc_a_f = 0.0
            acc_b_f = 0.0
            acc_ens_logits = 0.0
            if norm_final > 10.0 * float(np.mean(np.linalg.norm(za_h[0], axis=1))):
                blowup_observed = True

        alpha_results.append({
            "alpha_rho_loop": round(rho, 3),
            "energy_start": round(e_h[0], 4),
            "energy_end": round(e_h[-1], 4) if np.isfinite(e_h[-1]) and e_h[-1] < 1e9 else "DIVERGED",
            "monotone_descent": monotone,
            "final_norm": round(norm_final, 3) if norm_final < 1e9 else "DIVERGED",
            "acc_A_coupled": round(acc_a_f, 4),
            "acc_B_coupled": round(acc_b_f, 4),
            "acc_coupled_logits": round(acc_ens_logits, 4),
        })

    A.assert_frozen()
    B.assert_frozen()

    best_single = max(acc_a_only, acc_b_only)
    super_additive_gain = best_fused_acc - best_single
    passed = (
        all_monotone
        and super_additive_gain >= 0.05
        and blowup_observed
    )

    return {
        "experiment": "EXP-05",
        "theorem": "Theorem 5 (Coupled Lyapunov Dynamics & Bifurcation)",
        "passed": bool(passed),
        "acc_A_only": round(acc_a_only, 4),
        "acc_B_only": round(acc_b_only, 4),
        "best_coupled_single_head_acc": round(best_fused_acc, 4),
        "super_additive_gain_pp": round(super_additive_gain * 100.0, 2),
        "bifurcation_blowup_observed": blowup_observed,
        "alpha_sweep": alpha_results,
        "weights_immutable": True,
    }


def exp06_holonomy_and_synergy() -> Dict[str, object]:
    """EXP-06 (Theorem 6): Holonomy defect, N=4 star scaling & PID bilinear synergy."""
    rng = np.random.default_rng(606)

    # Part A: 4 partial-view frozen specialists + holonomy defect vs star zero-holonomy
    # 16 classes = 4-bit hypercube corners (+-2, +-2, +-2, +-2) embedded into 12D (3 dims per bit).
    # Each specialist sees only 1 bit cleanly (3 dims) and the other 3 bits heavily corrupted -> ~13-18% alone!
    n_classes = 16
    latent_dim = 12
    centers = np.zeros((n_classes, latent_dim), dtype=np.float64)
    for c in range(n_classes):
        for b in range(4):
            bit = 1.0 if ((c >> b) & 1) else -1.0
            centers[c, b * 3 : (b + 1) * 3] = 2.0 * bit
    views = [np.linalg.qr(rng.normal(size=(latent_dim, latent_dim)))[0] for _ in range(4)]

    def sample_4views(n: int) -> Tuple[List[np.ndarray], np.ndarray]:
        y = rng.integers(0, n_classes, size=n)
        z = centers[y] + rng.normal(0.0, 0.2, size=(n, latent_dim))
        Xs = []
        for idx, Qv in enumerate(views):
            noise = rng.normal(0.0, 2.2, size=(n, latent_dim))
            s = idx * 3
            noise[:, s : s + 3] = rng.normal(0.0, 0.25, size=(n, 3))
            Xs.append((z + noise) @ Qv)
        return Xs, y

    Xs_tr, y_tr = sample_4views(900)
    Xs_te, y_te = sample_4views(450)

    specs: List[FrozenMLP] = []
    for i in range(4):
        m = FrozenMLP([12, 36, 24, n_classes], activation="tanh", seed=60 + i)
        m.train(Xs_tr[i], y_tr, epochs=150, lr=1.2e-2, seed=60 + i)
        m.freeze()
        specs.append(m)

    anc_n = 200
    Z_anc = [m.forward_to(X[:anc_n], layer_idx=1) for m, X in zip(specs, Xs_tr)]
    Z_te = [m.forward_to(X, layer_idx=1) for m, X in zip(specs, Xs_te)]

    # Pairwise holonomy between M0, M1, M2
    Q01, _, _, _, _ = procrustes_transport(Z_anc[0], Z_anc[1])
    Q12, _, _, _, _ = procrustes_transport(Z_anc[1], Z_anc[2])
    Q02, _, _, _, _ = procrustes_transport(Z_anc[0], Z_anc[2])
    holonomy_pairwise = float(np.linalg.norm(Q02 - Q01 @ Q12, ord="fro"))

    # Star protocol relative to canonical hub M0
    Q_to_star = [np.eye(24, dtype=np.float64)]
    mu_list = [np.mean(Z_anc[0], axis=0, keepdims=True)]
    for i in range(1, 4):
        Qi, mi, _, _, _ = procrustes_transport(Z_anc[i], Z_anc[0])
        Q_to_star.append(Qi)
        mu_list.append(mi)

    # Star-induced map i->j is Q_{i->0} @ Q_{j->0}^T => holonomy is identically 0
    Q01_s = Q_to_star[0] @ Q_to_star[1].T
    Q12_s = Q_to_star[1] @ Q_to_star[2].T
    Q02_s = Q_to_star[0] @ Q_to_star[2].T
    holonomy_star = float(np.linalg.norm(Q02_s - Q01_s @ Q12_s, ord="fro"))

    # Star composition scaling N = 1, 2, 3, 4 evaluated in M0's frozen tail
    Z_te_star = [(Z_te[i] - mu_list[i]) @ Q_to_star[i] + mu_list[0] for i in range(4)]
    scaling_accs = []
    for k in range(1, 5):
        z_mean_k = np.mean(np.stack(Z_te_star[:k], axis=0), axis=0)
        acc_k = accuracy(specs[0].forward_from(z_mean_k, layer_idx=1), y_te)
        scaling_accs.append({"N_specialists": k, "star_composed_acc": round(acc_k, 4)})

    single_accs = [accuracy(m.forward(X), y_te) for m, X in zip(specs, Xs_te)]

    # Part B: Pure PID Synergy Task: Y = 1 if s_A * s_B > 0 else 0
    def sample_synergy(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sa = rng.choice([-1.0, 1.0], size=n)
        sb = rng.choice([-1.0, 1.0], size=n)
        y_syn = ((sa * sb) > 0).astype(np.int64)
        # X encodes sa in 8D; Y encodes sb in 8D
        ua = rng.normal(size=(1, 8))
        ub = rng.normal(size=(1, 8))
        Xa = sa[:, None] * np.ones((1, 8)) * 1.2 + rng.normal(0.0, 0.35, size=(n, 8))
        Xb = sb[:, None] * np.ones((1, 8)) * 1.2 + rng.normal(0.0, 0.35, size=(n, 8))
        # Apply fixed non-trivial transforms
        return Xa, Xb, y_syn, ((sa > 0).astype(np.int64)), ((sb > 0).astype(np.int64))

    Xa_s_tr, Xb_s_tr, y_syn_tr, ya_tr, yb_tr = sample_synergy(1600)
    Xa_s_te, Xb_s_te, y_syn_te, ya_te, yb_te = sample_synergy(500)

    Sa = FrozenMLP([8, 20, 8, 2], activation="tanh", seed=71)
    Sb = FrozenMLP([8, 20, 8, 2], activation="tanh", seed=72)
    Sa.train(Xa_s_tr, ya_tr, epochs=120, lr=1.5e-2, seed=71)
    Sb.train(Xb_s_tr, yb_tr, epochs=120, lr=1.5e-2, seed=72)
    Sa.freeze()
    Sb.freeze()

    Za_s_tr, Za_s_te = Sa.forward_to(Xa_s_tr, 1), Sa.forward_to(Xa_s_te, 1)
    Zb_s_tr, Zb_s_te = Sb.forward_to(Xb_s_tr, 1), Sb.forward_to(Xb_s_te, 1)

    mi_a = mutual_information_binned(Za_s_te, y_syn_te)
    mi_b = mutual_information_binned(Zb_s_te, y_syn_te)

    # Linear additive fusion baseline (must fail near 50%!)
    lin_ro = closed_form_linear_readout(np.hstack([Za_s_tr, Zb_s_tr]), y_syn_tr, num_classes=2, lam=1.0)
    acc_linear_syn = accuracy(lin_ro(np.hstack([Za_s_te, Zb_s_te])), y_syn_te)

    # Closed-form bilinear tensor interaction z_A (x) z_B
    bilin_pred, _ = closed_form_bilinear_composer(Za_s_tr, Zb_s_tr, y_syn_tr, num_classes=2, lam=1e-1)
    acc_bilinear_syn = accuracy(bilin_pred(Za_s_te, Zb_s_te), y_syn_te)

    for m in specs + [Sa, Sb]:
        m.assert_frozen()

    passed = (
        holonomy_pairwise > 0.05
        and holonomy_star < 1e-12
        and scaling_accs[-1]["star_composed_acc"] > max(single_accs) + 0.15
        and acc_linear_syn < 0.60
        and acc_bilinear_syn >= 0.90
    )

    return {
        "experiment": "EXP-06",
        "theorem": "Theorem 6 (Holonomy, N=4 Star Scaling & PID Synergy)",
        "passed": bool(passed),
        "holonomy_pairwise_fro": round(holonomy_pairwise, 4),
        "holonomy_star_fro": holonomy_star,
        "single_specialist_accs": [round(a, 4) for a in single_accs],
        "star_scaling": scaling_accs,
        "synergy_MI_A_bits": round(mi_a, 4),
        "synergy_MI_B_bits": round(mi_b, 4),
        "synergy_linear_fusion_acc": round(acc_linear_syn, 4),
        "synergy_bilinear_fusion_acc": round(acc_bilinear_syn, 4),
        "weights_immutable": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    results = [
        exp01_gauge_barrier(),
        exp02_parallel_transport(),
        exp03_relative_protocol(),
        exp04_fisher_conservation(),
        exp05_lyapunov_dynamics(),
        exp06_holonomy_and_synergy(),
    ]
    elapsed = time.perf_counter() - t0

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "iter1_results.json")
    payload = {"iteration": 1, "elapsed_sec": round(elapsed, 3), "results": results}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"=== ACNA Iteration 1 Suite ({elapsed:.2f}s) ===")
    all_ok = True
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        if not r["passed"]:
            all_ok = False
        print(f"[{status}] {r['experiment']} — {r['theorem']}")
        for k, v in r.items():
            if k not in ("experiment", "theorem", "passed"):
                print(f"   {k}: {v}")
    print(f"Saved: {out_path}")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
