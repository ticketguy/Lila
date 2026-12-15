"""
Adaptive Gear-Shifter (AsiStepPolicy) & Strict Verifiable Execution Receipts.

Implements:
  1. AsiStepPolicy + per-step telemetry (margin = top1 - top2, Shannon entropy,
     generation phase):
       - Cruise gear (Exp E03 1bit1024) when confident (margin >= threshold
         and entropy <= threshold).
       - Careful gear (exact Q6_K) when margin < margin_threshold or
         entropy > entropy_threshold (or in strict phases).
       - Branch-and-Verify gear when margin < branch_verify_margin: forks the
         StateTree, evaluates top-2 candidate continuations with exact Q6_K,
         commits the verified winner, and deletes temporary slots cleanly.
  2. Verifiable Execution Receipts (.asireceipt.json):
       - Deterministic cryptographic receipt sealing:
           {cartridge_sha256, engine_sha256, numerics_version,
            prompt_token_ids_sha256, grammar_sha256, seed,
            tool_observations_sha256, output_token_ids_sha256}
       - Self-sealing receipt_sha256 + replay verifier that catches any 1-bit
         tamper in any input, artifact, or output token.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from state_tree import AsiGenPhase, LILA_ASI_NUMERICS_VERSION, StateTree


# ---------------------------------------------------------------------------
# 1. Adaptive Gear-Shifter (AsiStepPolicy) & Per-Step Telemetry
# ---------------------------------------------------------------------------

class AsiPrecisionGear(IntEnum):
    CRUISE_E03 = 0       # Fast Exp E03 (1bit1024) path
    CAREFUL_Q6K = 1      # Exact Q6_K full-precision path
    BRANCH_VERIFY = 2    # StateTree fork + exact Q6_K branch-and-verify


@dataclass
class AsiStepTelemetry:
    step_index: int
    pos: int
    phase: AsiGenPhase
    selected_gear: AsiPrecisionGear
    top1_logit: float
    top2_logit: float
    margin: float
    entropy: float
    escalated: bool
    branch_verified: bool = False
    chosen_token: int = -1


def compute_margin_and_entropy(logits: Sequence[float]) -> Tuple[float, float, float, float]:
    """
    Compute (top1_logit, top2_logit, margin, shannon_entropy_nats) over finite
    logits using numerically stable log-sum-exp softmax.
    """
    finite = [float(x) for x in logits if math.isfinite(x)]
    if not finite:
        raise ValueError("No finite logits available")
    if len(finite) == 1:
        return finite[0], -math.inf, math.inf, 0.0

    top1 = -math.inf
    top2 = -math.inf
    for x in finite:
        if x >= top1:
            top2 = top1
            top1 = x
        elif x > top2:
            top2 = x
    margin = top1 - top2

    # Numerically stable softmax entropy
    exps = [math.exp(x - top1) for x in finite]
    total = sum(exps)
    entropy = 0.0
    for e in exps:
        p = e / total
        if p > 0.0:
            entropy -= p * math.log(p)
    return top1, top2, margin, entropy


@dataclass
class AsiStepPolicy:
    """
    Per-step precision gear-shifter policy.
      - Cruise (E03 1bit1024): margin >= margin_threshold and entropy <= entropy_threshold
      - Careful (Q6_K):        margin < margin_threshold or entropy > entropy_threshold
                               or phase in careful_phases
      - Branch-and-Verify:     margin < branch_verify_margin (extreme ambiguity)
    """

    margin_threshold: float = 1.5
    entropy_threshold: float = 1.2
    branch_verify_margin: float = 0.25
    careful_phases: Set[AsiGenPhase] = field(default_factory=set)

    def decide(
        self,
        logits: Sequence[float],
        step_index: int,
        pos: int,
        phase: AsiGenPhase,
    ) -> AsiStepTelemetry:
        top1, top2, margin, entropy = compute_margin_and_entropy(logits)

        if margin < self.branch_verify_margin:
            gear = AsiPrecisionGear.BRANCH_VERIFY
            escalated = True
        elif (
            margin < self.margin_threshold
            or entropy > self.entropy_threshold
            or phase in self.careful_phases
        ):
            gear = AsiPrecisionGear.CAREFUL_Q6K
            escalated = True
        else:
            gear = AsiPrecisionGear.CRUISE_E03
            escalated = False

        return AsiStepTelemetry(
            step_index=step_index,
            pos=pos,
            phase=phase,
            selected_gear=gear,
            top1_logit=top1,
            top2_logit=top2,
            margin=margin,
            entropy=entropy,
            escalated=escalated,
        )


class AdaptiveStepExecutor:
    """
    Executes generation steps combining AsiStepPolicy + StateTree.
    When BRANCH_VERIFY triggers, forks the StateTree, evaluates top-2 candidate
    branches with exact Q6_K lookahead, commits the winner, and deletes all
    temporary branch slots with zero state leak.
    """

    def __init__(
        self,
        policy: AsiStepPolicy,
        tree: StateTree,
        cruise_logit_fn: Callable[[StateTree], Sequence[float]],
        careful_logit_fn: Callable[[StateTree], Sequence[float]],
        lookahead_steps: int = 2,
    ) -> None:
        self.policy = policy
        self.tree = tree
        self.cruise_logit_fn = cruise_logit_fn
        self.careful_logit_fn = careful_logit_fn
        self.lookahead_steps = lookahead_steps
        self.history: List[AsiStepTelemetry] = []

    @staticmethod
    def _top_k_indices(logits: Sequence[float], k: int = 2) -> List[int]:
        ranked = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)
        return ranked[:k]

    @staticmethod
    def _log_prob(logits: Sequence[float], idx: int) -> float:
        m = max(logits)
        lse = m + math.log(sum(math.exp(x - m) for x in logits))
        return float(logits[idx]) - lse

    def execute_step(self, step_index: int, phase: AsiGenPhase) -> Tuple[int, AsiStepTelemetry]:
        cruise_logits = list(self.cruise_logit_fn(self.tree))
        telem = self.policy.decide(cruise_logits, step_index=step_index, pos=self.tree.pos, phase=phase)

        if telem.selected_gear == AsiPrecisionGear.CRUISE_E03:
            chosen = self._top_k_indices(cruise_logits, 1)[0]
            self.tree.step_token(chosen, phase=phase)
            telem.chosen_token = chosen
            self.history.append(telem)
            return chosen, telem

        if telem.selected_gear == AsiPrecisionGear.CAREFUL_Q6K:
            careful_logits = list(self.careful_logit_fn(self.tree))
            chosen = self._top_k_indices(careful_logits, 1)[0]
            self.tree.step_token(chosen, phase=phase)
            telem.chosen_token = chosen
            self.history.append(telem)
            return chosen, telem

        # BRANCH_VERIFY: fork StateTree, score top-2 exact Q6_K branches, commit winner
        careful_logits = list(self.careful_logit_fn(self.tree))
        candidates = self._top_k_indices(careful_logits, 2)
        base_slot = self.tree.fork(label=f"bv_base_{step_index}")
        temp_slots: List[int] = [base_slot]

        best_cand = candidates[0]
        best_score = -math.inf
        try:
            for cand in candidates:
                b_slot = self.tree.branch(base_slot, label=f"bv_cand_{step_index}_{cand}")
                temp_slots.append(b_slot)
                score = self._log_prob(careful_logits, cand)
                self.tree.step_token(cand, phase=phase)
                for _ in range(self.lookahead_steps):
                    nxt_logits = list(self.careful_logit_fn(self.tree))
                    nxt_tok = self._top_k_indices(nxt_logits, 1)[0]
                    score += self._log_prob(nxt_logits, nxt_tok)
                    self.tree.step_token(nxt_tok, phase=phase)
                if score > best_score:
                    best_score = score
                    best_cand = cand

            # Restore exact base state and commit winning candidate
            self.tree.restore(base_slot)
            self.tree.step_token(best_cand, phase=phase)
        finally:
            for sid in reversed(temp_slots):
                if sid in self.tree.slots:
                    self.tree.delete(sid)

        telem.branch_verified = True
        telem.chosen_token = best_cand
        self.history.append(telem)
        return best_cand, telem

    def summary(self) -> Dict[str, int]:
        cruise = sum(1 for t in self.history if t.selected_gear == AsiPrecisionGear.CRUISE_E03)
        careful = sum(1 for t in self.history if t.selected_gear == AsiPrecisionGear.CAREFUL_Q6K)
        bv = sum(1 for t in self.history if t.selected_gear == AsiPrecisionGear.BRANCH_VERIFY)
        return {
            "total_steps": len(self.history),
            "cruise_e03_steps": cruise,
            "careful_q6k_steps": careful,
            "branch_verify_steps": bv,
        }


# ---------------------------------------------------------------------------
# 2. Strict Verifiable Execution Receipts (.asireceipt.json)
# ---------------------------------------------------------------------------

def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_token_ids(token_ids: Sequence[int]) -> str:
    if not token_ids:
        return hashlib.sha256(b"").hexdigest()
    raw = struct.pack(f"<{len(token_ids)}i", *(int(t) for t in token_ids))
    return hashlib.sha256(raw).hexdigest()


def hash_canonical_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ExecutionReceipt:
    """
    Cryptographic execution receipt (.asireceipt.json) proving deterministic
    reproducibility of an ASI Cognitive VM run.
    """

    receipt_version: str
    cartridge_sha256: str
    engine_sha256: str
    numerics_version: int
    prompt_token_ids_sha256: str
    grammar_sha256: str
    seed: int
    tool_observations_sha256: str
    output_token_ids_sha256: str
    receipt_sha256: str

    def payload_dict(self) -> Dict[str, Any]:
        return {
            "receipt_version": self.receipt_version,
            "cartridge_sha256": self.cartridge_sha256,
            "engine_sha256": self.engine_sha256,
            "numerics_version": self.numerics_version,
            "prompt_token_ids_sha256": self.prompt_token_ids_sha256,
            "grammar_sha256": self.grammar_sha256,
            "seed": self.seed,
            "tool_observations_sha256": self.tool_observations_sha256,
            "output_token_ids_sha256": self.output_token_ids_sha256,
        }

    def to_dict(self) -> Dict[str, Any]:
        d = self.payload_dict()
        d["receipt_sha256"] = self.receipt_sha256
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExecutionReceipt":
        return cls(
            receipt_version=str(data["receipt_version"]),
            cartridge_sha256=str(data["cartridge_sha256"]),
            engine_sha256=str(data["engine_sha256"]),
            numerics_version=int(data["numerics_version"]),
            prompt_token_ids_sha256=str(data["prompt_token_ids_sha256"]),
            grammar_sha256=str(data["grammar_sha256"]),
            seed=int(data["seed"]),
            tool_observations_sha256=str(data["tool_observations_sha256"]),
            output_token_ids_sha256=str(data["output_token_ids_sha256"]),
            receipt_sha256=str(data["receipt_sha256"]),
        )


def generate_receipt(
    *,
    cartridge_bytes_or_sha: bytes | str,
    engine_bytes_or_sha: bytes | str,
    prompt_token_ids: Sequence[int],
    grammar_canonical: str,
    seed: int,
    tool_observations: Sequence[Dict[str, Any]],
    output_token_ids: Sequence[int],
    numerics_version: int = LILA_ASI_NUMERICS_VERSION,
) -> ExecutionReceipt:
    """Create a self-sealing ExecutionReceipt from run inputs and outputs."""
    cart_sha = (
        cartridge_bytes_or_sha
        if isinstance(cartridge_bytes_or_sha, str)
        else hash_bytes(cartridge_bytes_or_sha)
    )
    eng_sha = (
        engine_bytes_or_sha
        if isinstance(engine_bytes_or_sha, str)
        else hash_bytes(engine_bytes_or_sha)
    )
    prompt_sha = hash_token_ids(prompt_token_ids)
    grammar_sha = hash_bytes(grammar_canonical.encode("utf-8"))
    obs_sha = hash_canonical_json(list(tool_observations))
    out_sha = hash_token_ids(output_token_ids)

    payload = {
        "receipt_version": "asireceipt/v1",
        "cartridge_sha256": cart_sha,
        "engine_sha256": eng_sha,
        "numerics_version": int(numerics_version),
        "prompt_token_ids_sha256": prompt_sha,
        "grammar_sha256": grammar_sha,
        "seed": int(seed & 0xFFFFFFFFFFFFFFFF),
        "tool_observations_sha256": obs_sha,
        "output_token_ids_sha256": out_sha,
    }
    seal = hash_canonical_json(payload)
    return ExecutionReceipt(receipt_sha256=seal, **payload)


def save_receipt(receipt: ExecutionReceipt, filepath: str | Path) -> None:
    """Atomically write a .asireceipt.json file (tmp + fsync + replace)."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    content = json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_receipt(filepath: str | Path) -> ExecutionReceipt:
    data = json.loads(Path(filepath).read_text(encoding="utf-8"))
    return ExecutionReceipt.from_dict(data)


@dataclass
class ReceiptVerificationResult:
    ok: bool
    mismatches: List[str]


def verify_receipt(
    expected: ExecutionReceipt,
    observed: ExecutionReceipt,
) -> ReceiptVerificationResult:
    """
    Verify both self-seal integrity of `expected` and exact field-by-field
    match against a deterministic replay `observed`. Catches any 1-bit tamper.
    """
    mismatches: List[str] = []

    expected_seal = hash_canonical_json(expected.payload_dict())
    if expected.receipt_sha256 != expected_seal:
        mismatches.append("receipt_sha256 (self-seal integrity broken)")

    observed_seal = hash_canonical_json(observed.payload_dict())
    if observed.receipt_sha256 != observed_seal:
        mismatches.append("observed.receipt_sha256 (self-seal integrity broken)")

    fields = (
        "receipt_version",
        "cartridge_sha256",
        "engine_sha256",
        "numerics_version",
        "prompt_token_ids_sha256",
        "grammar_sha256",
        "seed",
        "tool_observations_sha256",
        "output_token_ids_sha256",
    )
    for fname in fields:
        if getattr(expected, fname) != getattr(observed, fname):
            mismatches.append(fname)

    return ReceiptVerificationResult(ok=(len(mismatches) == 0), mismatches=mismatches)
