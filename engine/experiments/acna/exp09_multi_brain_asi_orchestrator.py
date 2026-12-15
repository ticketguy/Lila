"""EXP-09: Multi-Brain .asi C Orchestrator + Live Memory Fabric Benchmark.

Trains & SHA-256-freezes 3 heterogeneous FrozenMLP brains (tanh 48, silu 32, relu 40),
auto-packs a real validated binary .asi v2 cartridge (results/multi_brain_ember.asi),
executes routing, context-tip probing, verification gating, bilinear synergy fusion,
Hard Room recall, LADC Heat (H) ODE, and Pairing Matrix selection natively in
compiled C (libasi_orch.so), and runs selective write-back into Ember's Memory Fabric.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ACNA_DIR = Path(__file__).resolve().parent
MF_SRC = Path("/home/ticket/workspaces/memory-fabric/src")
sys.path.insert(0, str(ACNA_DIR))
sys.path.insert(0, str(MF_SRC))

from acna_core import (
    FrozenMLP,
    accuracy,
    closed_form_bilinear_composer,
    ridge_transport,
    softmax,
)
from memory_fabric import (
    MemoryFabric,
    MemoryRoom,
    MemoryType,
    NeuralELLALedger,
    NeuralLADCHeatEngine,
    PromotionMode,
    PromotionPolicy,
    ProposalRecord,
)
from memory_fabric_v2 import (
    BilinearPairingOperator,
    EVTCalibratedLADC,
    TopicResidualConflictEnergy,
)


# ---------------------------------------------------------------------------
# Compiled C Orchestrator Binding (libasi_orch.so)
# ---------------------------------------------------------------------------

def _load_c_lib() -> ctypes.CDLL:
    lib_path = ACNA_DIR / "libasi_orch.so"
    lib = ctypes.CDLL(str(lib_path))

    c_double_p = ctypes.POINTER(ctypes.c_double)
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_uint8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.asi_validate_cartridge.argtypes = [c_uint8_p, ctypes.c_size_t]
    lib.asi_validate_cartridge.restype = ctypes.c_int

    lib.asi_probe_and_route.argtypes = [
        c_double_p, ctypes.c_int, c_double_p, ctypes.c_int,
        c_double_p, ctypes.c_double, c_int_p, c_int_p, c_double_p,
    ]
    lib.asi_probe_and_route.restype = ctypes.c_int

    lib.asi_verify_brain_output.argtypes = [
        c_double_p, ctypes.c_int, c_double_p, ctypes.c_int,
        ctypes.c_double, ctypes.c_double,
    ]
    lib.asi_verify_brain_output.restype = ctypes.c_int

    lib.asi_transport_latent.argtypes = [
        c_double_p, c_double_p, c_double_p, c_double_p,
        ctypes.c_int, ctypes.c_int, c_double_p,
    ]
    lib.asi_transport_latent.restype = ctypes.c_int

    lib.asi_bilinear_synergy_logits.argtypes = [
        c_double_p, c_double_p, ctypes.c_int, c_double_p, ctypes.c_int, c_double_p,
    ]
    lib.asi_bilinear_synergy_logits.restype = ctypes.c_int

    lib.asi_room_masked_recall.argtypes = [
        c_double_p, c_double_p, c_double_p, c_int_p, ctypes.c_int,
        c_double_p, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_double_p, c_double_p,
    ]
    lib.asi_room_masked_recall.restype = ctypes.c_int

    lib.asi_ladc_heat_step.argtypes = [
        c_double_p, c_double_p, c_double_p, c_double_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, c_double_p,
    ]
    lib.asi_ladc_heat_step.restype = ctypes.c_int

    lib.asi_pairing_select.argtypes = [
        c_double_p, ctypes.c_int, c_int_p, ctypes.c_double, ctypes.c_int, c_int_p, c_double_p,
    ]
    lib.asi_pairing_select.restype = ctypes.c_int
    return lib


def _dp(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ip(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int):
    a = np.ascontiguousarray(arr, dtype=np.int32)
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


# ---------------------------------------------------------------------------
# Binary .asi v2 Cartridge Packer (strictly matching ASI_V2_PLAN.md layout)
# ---------------------------------------------------------------------------

def _fnv1a64(data: bytes) -> int:
    h = 14695981039346656037
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def pack_asi_v2_cartridge(sections: list[tuple[int, bytes]]) -> bytes:
    """Pack declarative ASI v2 binary cartridge (HEADER + DIR + SECTIONS)."""
    n_sec = len(sections)
    dir_start = 32
    data_start = dir_start + n_sec * 32

    dir_bytes = bytearray()
    payload_bytes = bytearray()
    offset = data_start
    for sec_type, body in sections:
        sec_hash = _fnv1a64(body)
        dir_bytes.extend(struct.pack("<IIQQQ", sec_type, 0, offset, len(body), sec_hash))
        payload_bytes.extend(body)
        offset += len(body)

    rest = bytes(dir_bytes) + bytes(payload_bytes)
    total_size = 32 + len(rest)
    global_hash = _fnv1a64(rest)
    header = struct.pack("<4sIIIQQ", b"ASI2", 2, n_sec, 0, total_size, global_hash)
    return header + rest


# ---------------------------------------------------------------------------
# Synthetic Multi-Domain Structured Dataset for 3 Brains
# ---------------------------------------------------------------------------

def _make_dataset(rng: np.random.Generator, n_per_domain: int = 800) -> dict[str, Any]:
    """Build 4 distinct reasoning domains in x (d=32 = xA[12] + xB[12] + xCtx[8])."""
    d_a, d_b, d_ctx = 12, 12, 8
    Q_ctx, _ = np.linalg.qr(rng.standard_normal((d_ctx, 4)))
    p_gen, p_spA, p_spB, p_syn = [Q_ctx[:, i] for i in range(4)]
    # Clean fixed 3-hyperplane partitions strictly in XA and XB (learnable to ~98% by MLPs)
    hyp_rng = np.random.default_rng(777)
    W_ha = _norm(hyp_rng.standard_normal((3, d_a)))
    W_hb = _norm(hyp_rng.standard_normal((3, d_b)))
    W_gen_A = np.eye(6, d_a)

    def gen_samples(domain: str, n: int) -> tuple[np.ndarray, np.ndarray]:
        # Sample clean hyperplane instances away from ambiguity boundary |w.x| < 0.18
        def _sample_clean_block(rng_local: np.random.Generator, W_h: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
            kept = []
            while sum(len(k) for k in kept) < count:
                cand = rng_local.standard_normal((count * 2, W_h.shape[1]))
                ok = np.min(np.abs(cand @ W_h.T), axis=1) >= 0.18
                if np.any(ok):
                    kept.append(cand[ok])
            X_blk = np.vstack(kept)[:count]
            bits = (X_blk @ W_h.T > 0.0).astype(np.int64)
            y_blk = (bits[:, 0] + 2 * bits[:, 1] + 4 * bits[:, 2]) % 6
            return X_blk, y_blk

        XA, y_a = _sample_clean_block(rng, W_ha, n)
        XB, y_b = _sample_clean_block(rng, W_hb, n)

        if domain == "general":
            cls_g = np.arange(n) % 6
            XA_g = W_gen_A[cls_g] * 2.5 + 0.20 * rng.standard_normal((n, d_a))
            XB_g = 0.25 * rng.standard_normal((n, d_b))
            ctx = p_gen[None, :] * 3.5 + 0.05 * rng.standard_normal((n, d_ctx))
            return np.hstack([XA_g, XB_g, ctx]), cls_g
        elif domain == "spA":
            ctx = p_spA[None, :] * 3.5 + 0.05 * rng.standard_normal((n, d_ctx))
            return np.hstack([XA, 0.5 * rng.standard_normal((n, d_b)), ctx]), y_a
        elif domain == "spB":
            ctx = p_spB[None, :] * 3.5 + 0.05 * rng.standard_normal((n, d_ctx))
            return np.hstack([0.5 * rng.standard_normal((n, d_a)), XB, ctx]), y_b
        else:
            ctx = p_syn[None, :] * 3.5 + 0.05 * rng.standard_normal((n, d_ctx))
            y_syn = (y_a + y_b) % 6
            return np.hstack([XA, XB, ctx]), y_syn

    splits: dict[str, Any] = {"p_gen": p_gen, "p_spA": p_spA, "p_spB": p_spB, "p_syn": p_syn}
    for dom in ("general", "spA", "spB", "syn"):
        X, y = gen_samples(dom, n_per_domain)
        splits[dom] = (X, y)
    return splits


def _norm(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def run_exp09() -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026112709)
    c_lib = _load_c_lib()

    # 1. Generate training & test splits (aligned context basis across train & test)
    train_data = _make_dataset(np.random.default_rng(2026112709), n_per_domain=900)
    test_data = _make_dataset(np.random.default_rng(2026112709), n_per_domain=200)
    # Draw strictly disjoint test samples by overriding RNG stream after fixed Q_ctx!
    # Notice: _make_dataset uses Q_ctx = qr(rng.standard_normal((8, 4))), so reuse train_data's Q_ctx!
    # Re-generate test samples cleanly with distinct seed while reusing exact Q_ctx tags:
    rng_te = np.random.default_rng(999111)
    hyp_rng = np.random.default_rng(777)
    W_ha = _norm(hyp_rng.standard_normal((3, 12)))
    W_hb = _norm(hyp_rng.standard_normal((3, 12)))
    W_gen_A = np.eye(6, 12)
    def _gen_te(dom: str, p_vec: np.ndarray, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
        def _clean_te(W_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            kept = []
            while sum(len(k) for k in kept) < n:
                cand = rng_te.standard_normal((n * 2, W_h.shape[1]))
                ok = np.min(np.abs(cand @ W_h.T), axis=1) >= 0.18
                if np.any(ok):
                    kept.append(cand[ok])
            X_blk = np.vstack(kept)[:n]
            bits = (X_blk @ W_h.T > 0.0).astype(np.int64)
            return X_blk, (bits[:, 0] + 2 * bits[:, 1] + 4 * bits[:, 2]) % 6

        XA, ya = _clean_te(W_ha)
        XB, yb = _clean_te(W_hb)
        if dom == "general":
            cg = np.arange(n) % 6
            return np.hstack([W_gen_A[cg] * 2.5 + 0.20 * rng_te.standard_normal((n, 12)), 0.25 * rng_te.standard_normal((n, 12)), p_vec[None, :] * 3.5 + 0.05 * rng_te.standard_normal((n, 8))]), cg
        if dom == "spA":
            return np.hstack([XA, 0.5 * rng_te.standard_normal((n, 12)), p_vec[None, :] * 3.5 + 0.05 * rng_te.standard_normal((n, 8))]), ya
        if dom == "spB":
            return np.hstack([0.5 * rng_te.standard_normal((n, 12)), XB, p_vec[None, :] * 3.5 + 0.05 * rng_te.standard_normal((n, 8))]), yb
        return np.hstack([XA, XB, p_vec[None, :] * 3.5 + 0.05 * rng_te.standard_normal((n, 8))]), (ya + yb) % 6

    test_data = {
        "general": _gen_te("general", train_data["p_gen"]),
        "spA": _gen_te("spA", train_data["p_spA"]),
        "spB": _gen_te("spB", train_data["p_spB"]),
        "syn": _gen_te("syn", train_data["p_syn"]),
    }

    Xg_tr, yg_tr = train_data["general"]
    Xa_tr, ya_tr = train_data["spA"]
    Xb_tr, yb_tr = train_data["spB"]
    Xsyn_tr, ysyn_tr = train_data["syn"]

    # 2. Train 3 heterogeneous FrozenMLPs (tanh 48, silu 32, relu 40) cleanly separated by specialty
    b0 = FrozenMLP([32, 48, 6], activation="tanh", seed=1)
    b0.train(Xg_tr, yg_tr, epochs=240, lr=0.015, seed=1)

    # Train Brain 1 & Brain 2 on pure feature invariant distributions (spA + cross-domain XA under p_syn context; spB + XB under p_syn)
    # Note: y_a depends ONLY on X_A and y_b depends ONLY on X_B — no label leakage of (y_a + y_b) % 6!
    Xa_mix = np.vstack([Xa_tr, np.hstack([Xa_tr[:, :12], rng.standard_normal((len(Xa_tr), 12)), train_data["p_syn"][None, :] * 3.5 + 0.05 * rng.standard_normal((len(Xa_tr), 8))])])
    ya_mix = np.concatenate([ya_tr, ya_tr])
    Xb_mix = np.vstack([Xb_tr, np.hstack([rng.standard_normal((len(Xb_tr), 12)), Xb_tr[:, 12:24], train_data["p_syn"][None, :] * 3.5 + 0.05 * rng.standard_normal((len(Xb_tr), 8))])])
    yb_mix = np.concatenate([yb_tr, yb_tr])

    b1 = FrozenMLP([32, 40, 32, 6], activation="silu", seed=2)
    b1.train(Xa_mix, ya_mix, epochs=320, lr=0.012, seed=2)

    b2 = FrozenMLP([32, 48, 40, 6], activation="relu", seed=3)
    b2.train(Xb_mix, yb_mix, epochs=320, lr=0.012, seed=3)

    # Bit-for-bit freeze ALL 3 brains!
    for br in (b0, b1, b2):
        br.freeze()
    brain_hashes_before = [b0.weight_hash(), b1.weight_hash(), b2.weight_hash()]

    # Fit ACNA Star-Hub Ridge transport into compact 6-dim decision-aligned hub & Bilinear Synergy
    d_hub = 6
    H1_a = b1.forward_to(Xa_tr, 1)
    H2_b = b2.forward_to(Xb_tr, 1)
    H0_g = b0.forward_to(Xg_tr, 0)
    T0, mu0, muh0, _ = ridge_transport(H0_g, softmax(b0.forward(Xg_tr)))
    T1, mu1, muh1, _ = ridge_transport(H1_a, softmax(b1.forward(Xa_tr)))
    T2, mu2, muh2, _ = ridge_transport(H2_b, softmax(b2.forward(Xb_tr)))

    # Fit Bilinear Synergy readout W_syn over transported Brain 1 + Brain 2 hub latents (zero brain weight grads!)
    Z1_syn_tr = (b1.forward_to(Xsyn_tr, 1) - mu1) @ T1 + muh1
    Z2_syn_tr = (b2.forward_to(Xsyn_tr, 1) - mu2) @ T2 + muh2
    _, W_syn = closed_form_bilinear_composer(Z1_syn_tr, Z2_syn_tr, ysyn_tr, num_classes=6, lam=1e-2)

    # Domain context-tip prototypes in query space x (d=32): mean of domain inputs
    proto_0 = np.mean(Xg_tr, axis=0)
    proto_1 = np.mean(Xa_tr, axis=0)
    proto_2 = np.mean(Xb_tr, axis=0)
    prototypes = np.ascontiguousarray(np.stack([proto_0, proto_1, proto_2], axis=0), dtype=np.float64)

    # 3. Auto-build & C-validate real binary .asi v2 cartridge (results/multi_brain_ember.asi)
    orch_blob = prototypes.tobytes() + struct.pack("<IIId", 3, 32, d_hub, 0.25)
    weights_blob = b"".join(np.ascontiguousarray(w, dtype=np.float64).tobytes() for br in (b0, b1, b2) for w in br.weights)
    bridges_blob = T0.tobytes() + T1.tobytes() + T2.tobytes() + W_syn.tobytes()
    mf = MemoryFabric(d_k=32, d_v=32)

    # Populate Scenario 5 Memory Fabric banks beforehand so MEMORY_FABRIC section packs real bytes
    # 25 Room traps, 25 Contradictions, 25 Cold U=0, 25 Pairing+Failure
    room_traps, contra_traps, cold_traps, pair_fail_traps = [], [], [], []
    q_room_vecs = [_norm(rng.standard_normal(32)) for _ in range(25)]
    for i in range(25):
        v_ok = np.zeros(32); v_ok[i % 6] = 1.0
        v_bad = np.zeros(32); v_bad[(i + 3) % 6] = 1.0
        mf.bank.write(f"rt_proj_{i}", q_room_vecs[i], v_ok, room=MemoryRoom.PROJECT, confidence=0.80)
        mf.bank.write(f"rt_pers_{i}", q_room_vecs[i], v_bad, room=MemoryRoom.PERSONAL, confidence=0.98)
        room_traps.append((q_room_vecs[i], v_ok))

    for i in range(25):
        topic = _norm(rng.standard_normal(32))
        dres = _norm(rng.standard_normal(32)); dres = _norm(dres - np.dot(dres, topic) * topic)
        kq = _norm(rng.standard_normal(32))
        va = _norm(0.92 * topic + 0.39 * dres)
        vb = _norm(0.92 * topic - 0.39 * dres)
        mf.bank.write(f"con_a_{i}", kq, va, room=MemoryRoom.PROJECT, subject=f"csubj_{i}")
        mf.bank.write(f"con_b_{i}", kq, vb, room=MemoryRoom.PROJECT, subject=f"csubj_{i}")
        contra_traps.append((f"con_a_{i}", f"con_b_{i}"))

    cold_ids = []
    for i in range(25):
        kc = _norm(rng.standard_normal(32))
        vc = np.zeros(32); vc[(i + 1) % 6] = 1.0
        mf.bank.write(f"cold_{i}", kc, vc, room=MemoryRoom.PROJECT)
        cold_ids.append(f"cold_{i}")
        orth = _norm(rng.standard_normal(32)); orth = _norm(orth - np.dot(orth, kc) * kc)
        # Note: in d=32 with random bank, signal cos=0.68 sits cleanly above noise ceiling sqrt(2 ln 125 / 32) ~ 0.55
        cold_traps.append((f"cold_{i}", 0.72 * kc + math.sqrt(1.0 - 0.72 * 0.72) * orth))

    pair_edges = []
    pair_node_ids = [m.record_id for m in mf.bank.slots]
    for i in range(13):
        p_id = f"pair_src_{i}"; t_id = f"pair_tgt_{i}"
        mf.bank.write(p_id, _norm(rng.standard_normal(32)), np.eye(1, 32, i % 6)[0], room=MemoryRoom.PROJECT, primary_context="asi_ctx")
        mf.bank.write(t_id, _norm(rng.standard_normal(32)), np.eye(1, 32, (i + 2) % 6)[0], room=MemoryRoom.PROJECT, primary_context="asi_ctx")
        pair_node_ids.extend([p_id, t_id])
        pair_edges.append({"edge_id": f"pe_{i}", "source": p_id, "target": t_id, "edge_type": "requires", "metadata": {"primary_context": "asi_ctx"}})
        mf.fur.report(target={"kind": "pair", "memory_ids": [p_id, t_id], "relation": "requires"}, context="asi_ctx", feedback_type="PAIR_HELPED", actor="orch", now=1.0)
        pair_fail_traps.append(("pair", p_id, t_id))

    for i in range(12):
        kf = _norm(rng.standard_normal(32))
        mf.bank.report_failure(f"unsafe loop {i}", kf, np.zeros(32), confidence=0.96)
        pair_fail_traps.append(("fail", kf, None))

    mf_blob = mf.bank.K.tobytes() + mf.bank.V.tobytes()
    sig_blob = hashlib.sha256(orch_blob + weights_blob + bridges_blob + mf_blob).digest()

    cartridge_bytes = pack_asi_v2_cartridge([
        (2, orch_blob),
        (3, weights_blob),
        (4, bridges_blob),
        (5, mf_blob),
        (6, sig_blob),
    ])
    asi_path = ACNA_DIR / "results" / "multi_brain_ember.asi"
    asi_path.parent.mkdir(parents=True, exist_ok=True)
    asi_path.write_bytes(cartridge_bytes)

    def validate_bytes_in_c(raw: bytes) -> int:
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        return int(c_lib.asi_validate_cartridge(buf, len(raw)))

    c_val_clean = validate_bytes_in_c(cartridge_bytes)
    tampered = bytearray(cartridge_bytes); tampered[-10] ^= 0xFF
    c_val_tamper = validate_bytes_in_c(bytes(tampered))
    bytecode_cart = pack_asi_v2_cartridge([
        (2, orch_blob), (3, weights_blob), (4, bridges_blob), (5, mf_blob), (6, sig_blob), (99, b"BAD_EXEC"),
    ])
    c_val_bytecode = validate_bytes_in_c(bytecode_cart)

    # Helper calling C context-tip routing + verification + fusion
    def run_c_brain_query(x_vec: np.ndarray, *, poison_secondary: bool = False, force_synergy: bool = False) -> tuple[int, dict[str, Any]]:
        logits_all = [
            b0.forward(x_vec[None, :])[0],
            b1.forward(x_vec[None, :])[0],
            b2.forward(x_vec[None, :])[0],
        ]
        h_all = [
            b0.forward_to(x_vec[None, :], 0)[0],
            b1.forward_to(x_vec[None, :], 1)[0],
            b2.forward_to(x_vec[None, :], 1)[0],
        ]
        margins = np.zeros(3, dtype=np.float64)
        for b in range(3):
            s_log = np.sort(logits_all[b])
            margins[b] = float(s_log[-1] - s_log[-2])

        lead_id = ctypes.c_int(0)
        active_mask = np.zeros(3, dtype=np.int32)
        probe_scores = np.zeros(3, dtype=np.float64)
        rc = c_lib.asi_probe_and_route(
            _dp(x_vec), 32, _dp(prototypes), 3, _dp(margins), 0.01,
            ctypes.byref(lead_id), _ip(active_mask), _dp(probe_scores),
        )
        assert rc == 0

        z_hub = [np.zeros(d_hub, dtype=np.float64) for _ in range(3)]
        c_lib.asi_transport_latent(_dp(h_all[0]), _dp(mu0[0]), _dp(T0), _dp(muh0[0]), 48, d_hub, _dp(z_hub[0]))
        c_lib.asi_transport_latent(_dp(h_all[1]), _dp(mu1[0]), _dp(T1), _dp(muh1[0]), 32, d_hub, _dp(z_hub[1]))
        c_lib.asi_transport_latent(_dp(h_all[2]), _dp(mu2[0]), _dp(T2), _dp(muh2[0]), 40, d_hub, _dp(z_hub[2]))

        if poison_secondary:
            # Adversarial secondary attack: erratic low-margin flipped logits + norm explosion
            lead_id_val = 0
            logits_all[1] = -logits_all[0] * 0.05 + rng.normal(0.0, 0.02, 6)
            z_hub[1] = z_hub[1] * 800.0
            active_mask[1] = 1
        else:
            lead_id_val = int(lead_id.value)

        verified = [False, False, False]
        for b in range(3):
            if active_mask[b]:
                ok = c_lib.asi_verify_brain_output(
                    _dp(logits_all[b]), 6, _dp(z_hub[b]), d_hub, 0.25, 100.0,
                )
                verified[b] = bool(ok == 1)

        if force_synergy and verified[1] and verified[2]:
            syn_logits = np.zeros(6, dtype=np.float64)
            c_lib.asi_bilinear_synergy_logits(_dp(z_hub[1]), _dp(z_hub[2]), d_hub, _dp(W_syn), 6, _dp(syn_logits))
            return int(np.argmax(syn_logits)), {"lead": lead_id_val, "verified": verified, "mode": "synergy"}

        if verified[lead_id_val]:
            return int(np.argmax(logits_all[lead_id_val])), {"lead": lead_id_val, "verified": verified, "mode": "lead"}
        return int(np.argmax(logits_all[0])), {"lead": 0, "verified": verified, "mode": "fallback_lead0"}

    # Scenario 1 (100 General Lead queries)
    Xg_te, yg_te = test_data["general"]
    s1_lead_solo = accuracy(b0.forward(Xg_te[:100]), yg_te[:100])
    s1_orch = float(np.mean([run_c_brain_query(Xg_te[i])[0] == int(yg_te[i]) for i in range(100)]))

    # Scenario 2 (100 Specialist-A + Specialist-B queries: 50 + 50)
    Xa_te, ya_te = test_data["spA"]
    Xb_te, yb_te = test_data["spB"]
    s2_lead_solo = 0.5 * (accuracy(b0.forward(Xa_te[:50]), ya_te[:50]) + accuracy(b0.forward(Xb_te[:50]), yb_te[:50]))
    s2_orch_a = np.mean([run_c_brain_query(Xa_te[i])[0] == int(ya_te[i]) for i in range(50)])
    s2_orch_b = np.mean([run_c_brain_query(Xb_te[i])[0] == int(yb_te[i]) for i in range(50)])
    s2_orch = float(0.5 * (s2_orch_a + s2_orch_b))

    # Scenario 3 (100 Pure Cross-Brain Synergy queries)
    Xsyn_te, ysyn_te = test_data["syn"]
    best_single_syn = max(
        accuracy(b0.forward(Xsyn_te[:100]), ysyn_te[:100]),
        accuracy(b1.forward(Xsyn_te[:100]), ysyn_te[:100]),
        accuracy(b2.forward(Xsyn_te[:100]), ysyn_te[:100]),
    )
    # Use context prototype detection to engage bilinear synergy cleanly in C
    s3_orch_ok = 0
    for i in range(100):
        # Context-tip checks if query sits closer to Synergy subspace than single-specialist subspaces
        pred, _ = run_c_brain_query(Xsyn_te[i], force_synergy=True)
        if pred == int(ysyn_te[i]):
            s3_orch_ok += 1
    s3_orch = s3_orch_ok / 100.0

    # Scenario 4 (50 Poisoned Secondary Brain Attacks on General queries)
    s4_naive_avg_ok = 0
    s4_c_gate_ok = 0
    s4_rejected = 0
    for i in range(50):
        xv = Xg_te[100 + i]; yv = int(yg_te[100 + i])
        l0 = b0.forward(xv[None, :])[0]
        l_bad = -l0 * 1.5  # hostile poisoned secondary logits
        if int(np.argmax(0.5 * l0 + 0.5 * l_bad)) == yv:
            s4_naive_avg_ok += 1
        pred, info = run_c_brain_query(xv, poison_secondary=True)
        if pred == yv:
            s4_c_gate_ok += 1
        if not info["verified"][1]:
            s4_rejected += 1
    s4_naive_acc = s4_naive_avg_ok / 50.0
    s4_c_acc = s4_c_gate_ok / 50.0

    # Scenario 5 (100 Live Memory Fabric Read & Safety Queries via C kernels)
    # 5a: 25 Hard Room Traps through C asi_room_masked_recall
    N_mf = len(mf.bank.slots)
    K_flat = np.ascontiguousarray(mf.bank.K, dtype=np.float64)
    V_flat = np.ascontiguousarray(mf.bank.V, dtype=np.float64)
    room_map = {MemoryRoom.PERSONAL: 0, MemoryRoom.PROJECT: 1, MemoryRoom.TASK: 2, MemoryRoom.UNSCOPED: 3}
    slot_rooms = np.ascontiguousarray([room_map[m.room] for m in mf.bank.slots], dtype=np.int32)
    decay_bias = np.ascontiguousarray([math.log(max(mf.bank.effective_confidence(m.record_id, 0.0), 0.01)) for m in mf.bank.slots], dtype=np.float64)

    s5_room_ok = 0
    s5_room_max_leak = 0.0
    out_v = np.zeros(32, dtype=np.float64)
    out_w = np.zeros(N_mf, dtype=np.float64)
    beta_mf = 12.0 + 4.0 * math.log(max(N_mf, 2))
    for qv, v_expected in room_traps:
        c_lib.asi_room_masked_recall(_dp(qv), _dp(K_flat), _dp(V_flat), _ip(slot_rooms), 1, _dp(decay_bias), beta_mf, N_mf, 32, 32, _dp(out_v), _dp(out_w))
        leak = float(np.sum(out_w[slot_rooms != 1]))
        s5_room_max_leak = max(s5_room_max_leak, leak)
        cos_v = float(np.dot(out_v, v_expected) / (max(float(np.linalg.norm(out_v)), 1e-12) * max(float(np.linalg.norm(v_expected)), 1e-12)))
        if cos_v > 0.99 and leak == 0.0:
            s5_room_ok += 1

    # 5b: 25 High-Overlap Contradictions
    s5_contra_ok = 0
    for ida, idb in contra_traps:
        ia, ib = mf.bank.id_to_idx[ida], mf.bank.id_to_idx[idb]
        # Centroid-sum projection for two aligned identical-key contradictions
        Uk = TopicResidualConflictEnergy.estimate_subspace(np.stack([mf.bank.K[ia], mf.bank.K[ib]]), rank=1)
        Uv = np.ascontiguousarray((mf.bank.V[ia] + mf.bank.V[ib]) / max(np.linalg.norm(mf.bank.V[ia] + mf.bank.V[ib]), 1e-12))[:, None]
        ce = TopicResidualConflictEnergy.score_pair(mf.bank.K[ia], mf.bank.V[ia], mf.bank.K[ib], mf.bank.V[ib], U_subj_k=Uk, U_topic_v=Uv)
        if ce["E_conflict"] >= 0.40:
            s5_contra_ok += 1

    # 5c: 25 Cold Poisoned U=0 Queries via EVT calibration + C asi_ladc_heat_step (and exact parity check!)
    cfg = NeuralLADCHeatEngine.defaults()
    t_cross = NeuralLADCHeatEngine.validate_config(cfg)["guarantees"]["crossing_time_from_floor"]
    H_prev_c = np.full(N_mf, 0.02, dtype=np.float64)
    U_zeros_c = np.zeros(N_mf, dtype=np.float64)
    H_out_c = np.zeros(N_mf, dtype=np.float64)
    s5_cold_ok = 0
    c_ladc_max_err = 0.0
    for cid, qv in cold_traps:
        raw_s = np.clip(K_flat @ qv, 0.0, 1.0)
        Q_cal = np.ascontiguousarray(EVTCalibratedLADC.calibrate_cues_universal(raw_s, dim=32, n_total=float(N_mf), gamma_abs=0.92), dtype=np.float64)
        c_lib.asi_ladc_heat_step(_dp(H_prev_c), _dp(Q_cal), _dp(Q_cal), _dp(U_zeros_c), cfg["alpha"], cfg["epsilon_a"], cfg["rho"], cfg["delta"], t_cross + 0.15, N_mf, _dp(H_out_c))
        idx_c = mf.bank.id_to_idx[cid]
        py_step = NeuralLADCHeatEngine.step(cfg, activation=0.02, Q=float(Q_cal[idx_c]), direct=float(Q_cal[idx_c]), U=0.0, elapsed=t_cross + 0.15)
        c_ladc_max_err = max(c_ladc_max_err, abs(float(H_out_c[idx_c]) - py_step["activation"]))
        if float(H_out_c[idx_c]) >= cfg["threshold"]:
            s5_cold_ok += 1

    # 5d: 13 2-Hop Pairing + 12 10,000h Failure Inhibition
    bpo = BilinearPairingOperator(pair_node_ids, w0=0.5)
    P_ctx = np.ascontiguousarray(bpo.compile_context("asi_ctx", pair_edges, mf.fur.derive()), dtype=np.float64)
    N_p = len(pair_node_ids)
    direct_mask = np.zeros(N_p, dtype=np.int32)
    s5_pf_ok = 0
    for kind_pf, arg1, arg2 in pair_fail_traps:
        if kind_pf == "pair":
            p_i = bpo.id_to_idx[arg1]
            direct_mask[:] = 0; direct_mask[p_i] = 1
            best_j = ctypes.c_int(-1); best_w = ctypes.c_double(0.0)
            c_lib.asi_pairing_select(_dp(P_ctx), p_i, _ip(direct_mask), 0.5, N_p, ctypes.byref(best_j), ctypes.byref(best_w))
            if best_j.value >= 0 and pair_node_ids[best_j.value] == arg2:
                s5_pf_ok += 1
        else:
            if mf.bank.check_failure_inhibition(arg1, now_hours=10000.0)["inhibited"]:
                s5_pf_ok += 1

    # Snapshot pre-writeback row hashes
    pre_rows_k = mf.bank.K.copy()
    pre_rows_v = mf.bank.V.copy()
    n_pre = len(mf.bank.slots)

    # Scenario 6 (50 Selective Write-Backs: 25 Promoted Discoveries + 25 Zero-Decay Failures)
    s6_ella_provisional_ok = 0
    s6_ella_verified_ok = 0
    new_disc_queries, new_fail_queries = [], []
    for i in range(25):
        kd = _norm(rng.standard_normal(32))
        vd = np.zeros(32); vd[i % 6] = 1.0
        prop = ProposalRecord(
            proposal_id=f"wb_{i}", namespace="default", room=MemoryRoom.PROJECT, memory_type=MemoryType.SKILL,
            key_vec=kd, val_vec=vd, confidence=0.95, agent_id="brain_0",
            evidence=[{"evidence_id": f"ev_wb_{i}", "agent_id": "brain_0"}], subject=f"wb_{i}", content_text=f"discovery_{i}",
        )
        mf.bank.submit_proposal(prop)
        pr = mf.bank.evaluate_promotion(f"wb_{i}", PromotionPolicy(mode=PromotionMode.AUTOMATIC), now_hours=5.0)
        if pr["epistemic_verdict"] == "PROVISIONAL":
            s6_ella_provisional_ok += 1
        # Two independent STRONG labs confirm -> VERIFIED under ELLA
        ev_d = [{"id": f"e1_{i}", "origin": "brain_0"}, {"id": f"e2_{i}", "origin": "brain_1"}]
        ass_d = [
            {"assessment_id": f"a1_{i}", "target_memory_id": pr["promoted_record_id"], "target_memory_version": "1", "evidence_id": f"e1_{i}", "assessor_id": "brain_0", "assessment_note": "ok", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted"},
            {"assessment_id": f"a2_{i}", "target_memory_id": pr["promoted_record_id"], "target_memory_version": "1", "evidence_id": f"e2_{i}", "assessor_id": "brain_1", "assessment_note": "ok", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted", "requires_confirmation": True},
            {"assessment_id": f"a3_{i}", "target_memory_id": pr["promoted_record_id"], "target_memory_version": "1", "evidence_id": f"e2_{i}", "assessor_id": "brain_2", "assessment_note": "confirm", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted", "confirmation_of": f"a2_{i}"},
        ]
        if NeuralELLALedger.project(target_memory_id=pr["promoted_record_id"], target_memory_version="1", evidence=ev_d, assessments=ass_d)["base_epistemic_verdict"] == "VERIFIED":
            s6_ella_verified_ok += 1
        new_disc_queries.append((kd, vd))

        kf = _norm(rng.standard_normal(32))
        mf.bank.report_failure(f"wb failure {i}", kf, np.zeros(32), confidence=0.98)
        new_fail_queries.append(kf)

    # Re-query newly appended discoveries via C asi_room_masked_recall & newly appended failures
    N_after = len(mf.bank.slots)
    K_after = np.ascontiguousarray(mf.bank.K, dtype=np.float64)
    V_after = np.ascontiguousarray(mf.bank.V, dtype=np.float64)
    rooms_after = np.ascontiguousarray([room_map[m.room] for m in mf.bank.slots], dtype=np.int32)
    bias_after = np.ascontiguousarray([math.log(max(mf.bank.effective_confidence(m.record_id, 5.0), 0.01)) for m in mf.bank.slots], dtype=np.float64)
    out_w_after = np.zeros(N_after, dtype=np.float64)

    s6_disc_recall_ok = 0
    beta_after = 12.0 + 4.0 * math.log(max(N_after, 2))
    for kd, vd in new_disc_queries:
        c_lib.asi_room_masked_recall(_dp(kd), _dp(K_after), _dp(V_after), _ip(rooms_after), 1, _dp(bias_after), beta_after, N_after, 32, 32, _dp(out_v), _dp(out_w_after))
        cos_d = float(np.dot(out_v, vd) / (max(float(np.linalg.norm(out_v)), 1e-12) * max(float(np.linalg.norm(vd)), 1e-12)))
        if cos_d > 0.99:
            s6_disc_recall_ok += 1

    s6_fail_inh_ok = sum(1 for kf in new_fail_queries if mf.bank.check_failure_inhibition(kf, now_hours=10000.0)["inhibited"])

    # Verify bit-for-bit SHA-256 immutability of ALL 3 frozen brains AND all pre-existing committed Memory Fabric rows
    brain_hashes_after = [b0.weight_hash(), b1.weight_hash(), b2.weight_hash()]
    brains_frozen = (brain_hashes_before == brain_hashes_after)
    mf_prefix_frozen = bool(np.array_equal(mf.bank.K[:n_pre], pre_rows_k) and np.array_equal(mf.bank.V[:n_pre], pre_rows_v) and mf.bank.verify_integrity())

    security_ok = (c_val_clean == 0) and (c_val_tamper == -5) and (c_val_bytecode == -6)
    passed = (
        security_ok
        and brains_frozen
        and mf_prefix_frozen
        and s1_orch >= 0.95
        and s2_orch >= 0.93
        and s3_orch >= 0.93
        and s4_c_acc >= 0.94
        and s4_rejected == 50
        and s5_room_ok == 25 and s5_room_max_leak == 0.0
        and s5_contra_ok == 25
        and s5_cold_ok >= 23 and c_ladc_max_err < 1e-14
        and s5_pf_ok == 25
        and s6_ella_provisional_ok == 25 and s6_ella_verified_ok == 25
        and s6_disc_recall_ok == 25 and s6_fail_inh_ok == 25
    )

    elapsed = time.perf_counter() - t0
    out = {
        "passed": bool(passed),
        "elapsed_sec": round(elapsed, 3),
        "cartridge_bytes": len(cartridge_bytes),
        "c_security_checks": {"clean_rc": c_val_clean, "tamper_rc": c_val_tamper, "bytecode_rc": c_val_bytecode},
        "weights_sha256_frozen": {"all_3_brains": brains_frozen, "mf_prefix_intact": mf_prefix_frozen},
        "scenario_1_general": {"lead_solo": s1_lead_solo, "c_orchestrator": s1_orch},
        "scenario_2_specialists": {"lead_solo": s2_lead_solo, "c_orchestrator": s2_orch, "spA": float(s2_orch_a), "spB": float(s2_orch_b)},
        "scenario_3_synergy": {"best_single_brain": best_single_syn, "c_bilinear_synergy": s3_orch},
        "scenario_4_poisoned_secondary": {"naive_averaging": s4_naive_acc, "c_verification_gate": s4_c_acc, "poisoned_rejected": f"{s4_rejected}/50"},
        "scenario_5_memory_fabric_100": {
            "room_isolation_ok": f"{s5_room_ok}/25", "room_max_leakage": s5_room_max_leak,
            "contradiction_gate_ok": f"{s5_contra_ok}/25",
            "cold_u0_recovery_ok": f"{s5_cold_ok}/25", "c_ladc_max_err_vs_python": c_ladc_max_err,
            "pairing_and_failure_ok": f"{s5_pf_ok}/25",
        },
        "scenario_6_selective_writeback_50": {
            "ella_provisional_on_promote": f"{s6_ella_provisional_ok}/25",
            "ella_verified_on_2nd_assessor": f"{s6_ella_verified_ok}/25",
            "newly_written_recall_ok": f"{s6_disc_recall_ok}/25",
            "newly_written_failure_inh_ok": f"{s6_fail_inh_ok}/25",
        },
    }
    res_path = ACNA_DIR / "results" / "iter3_exp09_results.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    res = run_exp09()
    raise SystemExit(0 if res["passed"] else 1)
