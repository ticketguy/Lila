"""
Multi-Slot Copy-on-Write State Tree & Crash-Recoverable Session WAL.

Generalizes ASI's 1-slot ASIPFX02 prefix snapshot (asi_arch.c) into:
  1. StateTree: multi-slot Copy-on-Write KV page sharing + compact DeltaNet
     recurrent state slots (fork, restore, branch, delete, save_file, load_file).
  2. SessionWAL: durable fsync'd write-ahead log + atomic ASITREE1 checkpoints
     enabling exact mid-thought / mid-answer crash recovery on the exact next
     token with identical uint64_t rng_state.

Strictly isolated experimental prototype (zero modifications to production ASI).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import zlib
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Constants & Binary Format (matches include/asi_state_tree.h)
# ---------------------------------------------------------------------------

ASI_STATE_TREE_MAGIC = b"ASITREE1"
LILA_ASI_NUMERICS_VERSION = 2
ASI_ARCH_HYBRID_QWEN35 = 2
DEFAULT_KV_PAGE_TOKENS = 16

# 160-byte packed header matching AsiStateTreeFileHeader in asi_state_tree.h:
#   8s   magic
#   I    numerics_version
#   I    arch_id
#   24s  cart_identity_hash
#   32s  key_hash
#   I    slot_id
#   I    parent_slot_id
#   I    pos
#   I    phase
#   Q    rng_state
#   I    n_dn
#   I    n_fa
#   I    kv_page_tokens
#   I    fp32_ref
#   Q    conv_bytes
#   Q    ssm_bytes
#   Q    k_bytes
#   Q    v_bytes
#   Q    payload_crc64
#   Q    header_crc64
_HEADER_FMT = "<8sII24s32sIIIIQIIIIQQQQQQ"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
assert _HEADER_SIZE == 160, f"Expected 160-byte header, got {_HEADER_SIZE}"


class AsiGenPhase(IntEnum):
    PROMPT = 0
    THINK = 1
    TOOL_CALL = 2
    TOOL_OBS = 3
    ANSWER = 4


# ---------------------------------------------------------------------------
# CRC-64 ECMA & Deterministic xorshift64* PRNG
# ---------------------------------------------------------------------------

_CRC64_POLY = 0xC96C5795D7870F42
_CRC64_TABLE: List[int] = []


def _init_crc64_table() -> None:
    if _CRC64_TABLE:
        return
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ _CRC64_POLY
            else:
                crc >>= 1
        _CRC64_TABLE.append(crc)


def crc64_ecma(data: bytes, init: int = 0) -> int:
    """Compute CRC-64-ECMA matching asi_v2_crc64."""
    _init_crc64_table()
    crc = init ^ 0xFFFFFFFFFFFFFFFF
    for b in data:
        crc = _CRC64_TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFFFFFFFFFF


def xorshift64star_next(state: int) -> Tuple[int, int]:
    """Deterministic uint64_t xorshift64* step returning (new_state, u64_val)."""
    x = state & 0xFFFFFFFFFFFFFFFF
    if x == 0:
        x = 0x9E3779B97F4A7C15
    x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
    x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
    x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
    out = (x * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
    return x, out


def rng_uniform(state: int) -> Tuple[int, float]:
    """Return (new_rng_state, float in [0, 1)) using exact 53-bit mantissa."""
    new_state, u64 = xorshift64star_next(state)
    return new_state, (u64 >> 11) * (1.0 / (1 << 53))


# ---------------------------------------------------------------------------
# Copy-on-Write KV Pages & Compact DeltaNet State
# ---------------------------------------------------------------------------

class KvPage:
    """
    Fixed-size KV cache page for one full-attention layer.

    When shared across multiple StateTree slots (refcount > 1), any write must
    first clone the page (Copy-on-Write), guaranteeing zero cross-branch state
    pollution while avoiding gigabyte-scale KV duplication on fork.
    """

    __slots__ = ("page_id", "layer_index", "page_tokens", "kv_dim", "refcount", "n_used", "k_data", "v_data")

    def __init__(
        self,
        page_id: int,
        layer_index: int,
        page_tokens: int,
        kv_dim: int,
        n_used: int = 0,
        k_data: Optional[List[float]] = None,
        v_data: Optional[List[float]] = None,
    ) -> None:
        self.page_id = page_id
        self.layer_index = layer_index
        self.page_tokens = page_tokens
        self.kv_dim = kv_dim
        self.refcount = 1
        self.n_used = n_used
        total = page_tokens * kv_dim
        self.k_data = list(k_data) if k_data is not None else [0.0] * total
        self.v_data = list(v_data) if v_data is not None else [0.0] * total

    def write_slot(self, offset_in_page: int, k_vec: Sequence[float], v_vec: Sequence[float]) -> None:
        if self.refcount > 1:
            raise RuntimeError("CoW violation: attempted in-place write on shared KvPage")
        base = offset_in_page * self.kv_dim
        for i in range(self.kv_dim):
            self.k_data[base + i] = float(k_vec[i])
            self.v_data[base + i] = float(v_vec[i])
        if offset_in_page + 1 > self.n_used:
            self.n_used = offset_in_page + 1

    def clone(self, new_page_id: int) -> "KvPage":
        return KvPage(
            page_id=new_page_id,
            layer_index=self.layer_index,
            page_tokens=self.page_tokens,
            kv_dim=self.kv_dim,
            n_used=self.n_used,
            k_data=self.k_data[:],
            v_data=self.v_data[:],
        )


@dataclass
class DeltaNetState:
    """
    Compact O(1)-size recurrent state for hybrid DeltaNet layers.
    Copied directly per slot (small fixed size independent of sequence length).
    """

    n_dn_layers: int
    conv_dim: int
    ssm_dim: int
    conv_state: List[float] = field(default_factory=list)
    ssm_state: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.conv_state:
            self.conv_state = [0.0] * (self.n_dn_layers * self.conv_dim)
        if not self.ssm_state:
            self.ssm_state = [0.0] * (self.n_dn_layers * self.ssm_dim)

    def clone(self) -> "DeltaNetState":
        return DeltaNetState(
            n_dn_layers=self.n_dn_layers,
            conv_dim=self.conv_dim,
            ssm_dim=self.ssm_dim,
            conv_state=self.conv_state[:],
            ssm_state=self.ssm_state[:],
        )

    def digest(self) -> str:
        raw = struct.pack(f"<{len(self.conv_state)}f", *self.conv_state) + struct.pack(
            f"<{len(self.ssm_state)}f", *self.ssm_state
        )
        return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class StateSlot:
    """One node (bookmark / branch) in the State Tree."""

    slot_id: int
    parent_slot_id: int
    label: str
    pos: int
    phase: AsiGenPhase
    rng_state: int
    kv_pages: List[List[KvPage]]  # [n_fa_layers][page_idx]
    deltanet: DeltaNetState
    token_history: List[int] = field(default_factory=list)
    created_seq: int = 0


# ---------------------------------------------------------------------------
# Multi-Slot Copy-on-Write State Tree
# ---------------------------------------------------------------------------

class StateTree:
    """
    Multi-slot Copy-on-Write State Tree generalizing ASI's 1-slot ASIPFX02.

    Supports:
      - fork(label): snapshot active state into a new CoW slot
      - restore(slot_id): rewind active state to slot_id in O(pages) refcount ops
      - branch(parent_slot_id, label): fork a child from parent_slot_id & activate it
      - delete(slot_id): drop slot and release unreferenced KV pages
      - save_file / load_file: atomic ASITREE1 binary serialization with CRC-64
    """

    def __init__(
        self,
        n_dn_layers: int = 6,
        n_fa_layers: int = 2,
        kv_dim: int = 8,
        conv_dim: int = 8,
        ssm_dim: int = 16,
        kv_page_tokens: int = DEFAULT_KV_PAGE_TOKENS,
        cart_identity_hash: Optional[bytes] = None,
        initial_rng_state: int = 0x123456789ABCDEF0,
    ) -> None:
        self.n_dn_layers = n_dn_layers
        self.n_fa_layers = n_fa_layers
        self.kv_dim = kv_dim
        self.conv_dim = conv_dim
        self.ssm_dim = ssm_dim
        self.kv_page_tokens = kv_page_tokens
        self.cart_identity_hash = (
            cart_identity_hash if cart_identity_hash is not None else b"ASI_CART_PROTO_000000001"
        )
        assert len(self.cart_identity_hash) == 24

        self._next_page_id = 1
        self._next_slot_id = 1
        self._created_seq = 0
        self._page_pool: Dict[int, KvPage] = {}
        self.slots: Dict[int, StateSlot] = {}

        # Active live session state
        self.active_parent_slot_id: int = 0
        self.pos: int = 0
        self.phase: AsiGenPhase = AsiGenPhase.PROMPT
        self.rng_state: int = initial_rng_state & 0xFFFFFFFFFFFFFFFF
        self.kv_pages: List[List[KvPage]] = [[] for _ in range(n_fa_layers)]
        self.deltanet: DeltaNetState = DeltaNetState(n_dn_layers, conv_dim, ssm_dim)
        self.token_history: List[int] = []
        self.cow_copy_count: int = 0

    def _alloc_page(self, layer_index: int) -> KvPage:
        pid = self._next_page_id
        self._next_page_id += 1
        page = KvPage(pid, layer_index, self.kv_page_tokens, self.kv_dim)
        self._page_pool[pid] = page
        return page

    def _retain_pages(self, pages_by_layer: List[List[KvPage]]) -> List[List[KvPage]]:
        retained: List[List[KvPage]] = []
        for layer_pages in pages_by_layer:
            row: List[KvPage] = []
            for p in layer_pages:
                p.refcount += 1
                row.append(p)
            retained.append(row)
        return retained

    def _release_pages(self, pages_by_layer: List[List[KvPage]]) -> None:
        for layer_pages in pages_by_layer:
            for p in layer_pages:
                p.refcount -= 1
                if p.refcount <= 0:
                    self._page_pool.pop(p.page_id, None)

    def _ensure_writable_page(self, layer_index: int, page_idx: int) -> KvPage:
        layer_pages = self.kv_pages[layer_index]
        while len(layer_pages) <= page_idx:
            layer_pages.append(self._alloc_page(layer_index))
        page = layer_pages[page_idx]
        if page.refcount > 1:
            # Copy-on-Write! Detach from shared page and allocate a private copy.
            page.refcount -= 1
            new_pid = self._next_page_id
            self._next_page_id += 1
            private_page = page.clone(new_pid)
            self._page_pool[new_pid] = private_page
            layer_pages[page_idx] = private_page
            self.cow_copy_count += 1
            return private_page
        return page

    def step_token(self, token_id: int, phase: Optional[AsiGenPhase] = None) -> None:
        """
        Advance active session state by one token, updating:
          - Full-attention KV cache via Copy-on-Write pages
          - Compact DeltaNet recurrent conv + ssm states
        """
        if phase is not None:
            self.phase = phase
        pos = self.pos
        page_idx = pos // self.kv_page_tokens
        offset = pos % self.kv_page_tokens

        # Deterministic synthetic KV projection from (token_id, pos, layer)
        for l in range(self.n_fa_layers):
            page = self._ensure_writable_page(l, page_idx)
            k_vec = [
                math.sin((token_id + 1) * 0.13 + (pos + 1) * 0.07 + (l + 1) * 0.31 + d * 0.19)
                for d in range(self.kv_dim)
            ]
            v_vec = [
                math.cos((token_id + 1) * 0.11 + (pos + 1) * 0.05 + (l + 1) * 0.29 + d * 0.23)
                for d in range(self.kv_dim)
            ]
            page.write_slot(offset, k_vec, v_vec)

        # Deterministic DeltaNet recurrent update (conv + decaying SSM accumulator)
        dn = self.deltanet
        for l in range(dn.n_dn_layers):
            c_base = l * dn.conv_dim
            s_base = l * dn.ssm_dim
            for d in range(dn.conv_dim):
                prev = dn.conv_state[c_base + d]
                inp = math.sin((token_id + 1) * 0.17 + (l + 1) * 0.23 + d * 0.37)
                dn.conv_state[c_base + d] = round(0.75 * prev + 0.25 * inp, 6)
            for d in range(dn.ssm_dim):
                prev = dn.ssm_state[s_base + d]
                c_val = dn.conv_state[c_base + (d % dn.conv_dim)]
                decay = 0.92
                dn.ssm_state[s_base + d] = round(decay * prev + (1.0 - decay) * c_val * (1.0 + 0.01 * pos), 6)

        self.token_history.append(int(token_id))
        self.pos += 1

    def state_fingerprint(self) -> str:
        """Cryptographic fingerprint of active KV + DeltaNet + pos + rng_state."""
        h = hashlib.sha256()
        h.update(struct.pack("<IIQ", self.pos, int(self.phase), self.rng_state))
        h.update(struct.pack(f"<{len(self.deltanet.conv_state)}f", *self.deltanet.conv_state))
        h.update(struct.pack(f"<{len(self.deltanet.ssm_state)}f", *self.deltanet.ssm_state))
        for layer_pages in self.kv_pages:
            for p in layer_pages:
                n_vals = p.n_used * p.kv_dim
                h.update(struct.pack(f"<{n_vals}f", *p.k_data[:n_vals]))
                h.update(struct.pack(f"<{n_vals}f", *p.v_data[:n_vals]))
        return h.hexdigest()

    # ------------------------------------------------------------------
    # State Tree Operations: fork / restore / branch / delete
    # ------------------------------------------------------------------

    def fork(self, label: str = "bookmark") -> int:
        """Snapshot current active state into a new CoW slot and return slot_id."""
        slot_id = self._next_slot_id
        self._next_slot_id += 1
        self._created_seq += 1

        slot = StateSlot(
            slot_id=slot_id,
            parent_slot_id=self.active_parent_slot_id,
            label=label[:63],
            pos=self.pos,
            phase=self.phase,
            rng_state=self.rng_state,
            kv_pages=self._retain_pages(self.kv_pages),
            deltanet=self.deltanet.clone(),
            token_history=self.token_history[:],
            created_seq=self._created_seq,
        )
        self.slots[slot_id] = slot
        self.active_parent_slot_id = slot_id
        return slot_id

    def restore(self, slot_id: int) -> None:
        """Restore active session state from an existing slot."""
        if slot_id not in self.slots:
            raise KeyError(f"Unknown state slot_id: {slot_id}")
        slot = self.slots[slot_id]

        # Retain target pages BEFORE releasing active pages (handles overlap safely)
        new_pages = self._retain_pages(slot.kv_pages)
        self._release_pages(self.kv_pages)

        self.kv_pages = new_pages
        self.deltanet = slot.deltanet.clone()
        self.pos = slot.pos
        self.phase = slot.phase
        self.rng_state = slot.rng_state
        self.token_history = slot.token_history[:]
        self.active_parent_slot_id = slot_id

    def branch(self, parent_slot_id: int, label: str = "branch") -> int:
        """
        Create a new child slot forked from parent_slot_id and immediately
        restore/activate it so subsequent step_token() calls diverge cleanly.
        """
        if parent_slot_id not in self.slots:
            raise KeyError(f"Unknown parent_slot_id: {parent_slot_id}")
        self.restore(parent_slot_id)
        return self.fork(label=label)

    def delete(self, slot_id: int) -> None:
        """Delete a slot and free any KV pages whose refcount drops to 0."""
        slot = self.slots.pop(slot_id, None)
        if slot is None:
            raise KeyError(f"Unknown state slot_id: {slot_id}")
        self._release_pages(slot.kv_pages)
        if self.active_parent_slot_id == slot_id:
            self.active_parent_slot_id = slot.parent_slot_id

    def memory_stats(self) -> Dict[str, Any]:
        """Report CoW page sharing efficiency across active state + all slots."""
        physical = len(self._page_pool)
        logical = sum(len(lp) for lp in self.kv_pages)
        for s in self.slots.values():
            logical += sum(len(lp) for lp in s.kv_pages)
        shared = sum(1 for p in self._page_pool.values() if p.refcount > 1)
        savings = 1.0 - (physical / logical) if logical > 0 else 0.0
        return {
            "physical_kv_pages": physical,
            "logical_kv_pages": logical,
            "shared_kv_pages": shared,
            "cow_copies": self.cow_copy_count,
            "cow_savings_ratio": round(savings, 4),
            "n_slots": len(self.slots),
        }

    # ------------------------------------------------------------------
    # Atomic ASITREE1 Binary Persistence (save_file / load_file)
    # ------------------------------------------------------------------

    def save_file(self, slot_id: int, filepath: str | Path, key_hash: bytes) -> None:
        """Atomically persist a slot to disk using ASITREE1 format + CRC-64."""
        if slot_id not in self.slots:
            raise KeyError(f"Unknown state slot_id: {slot_id}")
        if len(key_hash) != 32:
            raise ValueError("key_hash must be 32 bytes (SHA-256)")

        slot = self.slots[slot_id]
        conv_raw = struct.pack(f"<{len(slot.deltanet.conv_state)}f", *slot.deltanet.conv_state)
        ssm_raw = struct.pack(f"<{len(slot.deltanet.ssm_state)}f", *slot.deltanet.ssm_state)

        k_chunks: List[bytes] = []
        v_chunks: List[bytes] = []
        for l in range(self.n_fa_layers):
            rem = slot.pos
            for p in slot.kv_pages[l]:
                take = min(rem, self.kv_page_tokens)
                if take <= 0:
                    break
                n_vals = take * self.kv_dim
                k_chunks.append(struct.pack(f"<{n_vals}f", *p.k_data[:n_vals]))
                v_chunks.append(struct.pack(f"<{n_vals}f", *p.v_data[:n_vals]))
                rem -= take
        k_raw = b"".join(k_chunks)
        v_raw = b"".join(v_chunks)

        payload_crc = 0
        for blob in (conv_raw, ssm_raw, k_raw, v_raw):
            if blob:
                payload_crc = crc64_ecma(blob, payload_crc)

        hdr_wo_crc = struct.pack(
            _HEADER_FMT[:-1],  # omit trailing header_crc64
            ASI_STATE_TREE_MAGIC,
            LILA_ASI_NUMERICS_VERSION,
            ASI_ARCH_HYBRID_QWEN35,
            self.cart_identity_hash,
            key_hash,
            slot.slot_id,
            slot.parent_slot_id,
            slot.pos,
            int(slot.phase),
            slot.rng_state,
            self.n_dn_layers,
            self.n_fa_layers,
            self.kv_page_tokens,
            0,  # fp32_ref
            len(conv_raw),
            len(ssm_raw),
            len(k_raw),
            len(v_raw),
            payload_crc,
        )
        hdr_crc = crc64_ecma(hdr_wo_crc)
        header_bytes = hdr_wo_crc + struct.pack("<Q", hdr_crc)
        assert len(header_bytes) == _HEADER_SIZE

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
        with open(tmp_path, "wb") as f:
            f.write(header_bytes)
            f.write(conv_raw)
            f.write(ssm_raw)
            f.write(k_raw)
            f.write(v_raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)

    def load_file(
        self,
        filepath: str | Path,
        expected_key_hash: bytes,
        label: str = "loaded",
    ) -> int:
        """Load and validate an ASITREE1 snapshot file into a new StateTree slot."""
        if len(expected_key_hash) != 32:
            raise ValueError("expected_key_hash must be 32 bytes (SHA-256)")

        raw = Path(filepath).read_bytes()
        if len(raw) < _HEADER_SIZE:
            raise ValueError("Truncated ASITREE1 file")

        hdr_bytes = raw[:_HEADER_SIZE]
        fields = struct.unpack(_HEADER_FMT, hdr_bytes)
        (
            magic,
            numerics_ver,
            arch_id,
            cart_hash,
            key_hash,
            _saved_slot_id,
            parent_slot_id,
            pos,
            phase_int,
            rng_state,
            n_dn,
            n_fa,
            kv_page_tokens,
            _fp32_ref,
            conv_bytes,
            ssm_bytes,
            k_bytes,
            v_bytes,
            payload_crc,
            header_crc,
        ) = fields

        if magic != ASI_STATE_TREE_MAGIC:
            raise ValueError(f"Invalid magic: {magic!r}")
        expected_hcrc = crc64_ecma(hdr_bytes[:-8])
        if header_crc != expected_hcrc:
            raise ValueError("ASITREE1 header CRC-64 mismatch (corrupted/tampered header)")
        if numerics_ver != LILA_ASI_NUMERICS_VERSION:
            raise ValueError(f"Numerics version mismatch: {numerics_ver}")
        if arch_id != ASI_ARCH_HYBRID_QWEN35:
            raise ValueError(f"Arch mismatch: {arch_id}")
        if cart_hash != self.cart_identity_hash:
            raise ValueError("Cartridge identity hash mismatch")
        if key_hash != expected_key_hash:
            raise ValueError("Session key_hash mismatch")
        if n_dn != self.n_dn_layers or n_fa != self.n_fa_layers or kv_page_tokens != self.kv_page_tokens:
            raise ValueError("State geometry mismatch")

        expected_total = _HEADER_SIZE + conv_bytes + ssm_bytes + k_bytes + v_bytes
        if len(raw) != expected_total:
            raise ValueError(f"Payload length mismatch: got {len(raw)}, expected {expected_total}")

        off = _HEADER_SIZE
        conv_raw = raw[off : off + conv_bytes]
        off += conv_bytes
        ssm_raw = raw[off : off + ssm_bytes]
        off += ssm_bytes
        k_raw = raw[off : off + k_bytes]
        off += k_bytes
        v_raw = raw[off : off + v_bytes]

        calc_pcrc = 0
        for blob in (conv_raw, ssm_raw, k_raw, v_raw):
            if blob:
                calc_pcrc = crc64_ecma(blob, calc_pcrc)
        if calc_pcrc != payload_crc:
            raise ValueError("ASITREE1 payload CRC-64 mismatch (corrupted/tampered payload)")

        conv_vals = list(struct.unpack(f"<{conv_bytes // 4}f", conv_raw)) if conv_bytes else []
        ssm_vals = list(struct.unpack(f"<{ssm_bytes // 4}f", ssm_raw)) if ssm_bytes else []
        deltanet = DeltaNetState(self.n_dn_layers, self.conv_dim, self.ssm_dim, conv_vals, ssm_vals)

        # Reconstruct KV pages from contiguous k_raw / v_raw
        k_floats = list(struct.unpack(f"<{k_bytes // 4}f", k_raw)) if k_bytes else []
        v_floats = list(struct.unpack(f"<{v_bytes // 4}f", v_raw)) if v_bytes else []
        kv_pages: List[List[KvPage]] = [[] for _ in range(self.n_fa_layers)]
        per_layer_floats = pos * self.kv_dim
        for l in range(self.n_fa_layers):
            l_base = l * per_layer_floats
            n_pages = (pos + self.kv_page_tokens - 1) // self.kv_page_tokens if pos > 0 else 0
            for p_idx in range(n_pages):
                page = self._alloc_page(l)
                tok_start = p_idx * self.kv_page_tokens
                take = min(self.kv_page_tokens, pos - tok_start)
                n_vals = take * self.kv_dim
                src_start = l_base + tok_start * self.kv_dim
                page.k_data[:n_vals] = k_floats[src_start : src_start + n_vals]
                page.v_data[:n_vals] = v_floats[src_start : src_start + n_vals]
                page.n_used = take
                kv_pages[l].append(page)

        slot_id = self._next_slot_id
        self._next_slot_id += 1
        self._created_seq += 1
        slot = StateSlot(
            slot_id=slot_id,
            parent_slot_id=parent_slot_id,
            label=label[:63],
            pos=pos,
            phase=AsiGenPhase(phase_int),
            rng_state=rng_state,
            kv_pages=kv_pages,
            deltanet=deltanet,
            created_seq=self._created_seq,
        )
        self.slots[slot_id] = slot
        return slot_id


# ---------------------------------------------------------------------------
# Crash-Recoverable Session WAL
# ---------------------------------------------------------------------------

@dataclass
class WalResumeResult:
    checkpoint_id: Optional[int]
    checkpoint_pos: int
    replayed_tokens: List[int]
    all_tokens: List[int]
    rng_state: int
    phase: AsiGenPhase
    tool_journal: List[Dict[str, Any]]
    corrupt_tail_lines_ignored: int


class SessionWAL:
    """
    Durable Write-Ahead Log + Atomic ASITREE1 Checkpoints for crash recovery.

    Every WAL record is appended as canonical JSON + CRC32 checksum, flushed,
    and fsync'd. On resume(), any torn trailing line from an abrupt crash is
    safely ignored, the latest valid ASITREE1 checkpoint is loaded, and ONLY
    the un-checkpointed tail tokens are replayed — restoring the exact
    uint64_t rng_state and continuing on the exact next token.
    """

    def __init__(self, wal_dir: str | Path, session_id: str, key_hash: Optional[bytes] = None) -> None:
        self.wal_dir = Path(wal_dir)
        self.wal_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.key_hash = (
            key_hash
            if key_hash is not None
            else hashlib.sha256(f"session:{session_id}".encode("utf-8")).digest()
        )
        self.wal_path = self.wal_dir / f"{session_id}.wal.jsonl"
        self._seq = 0
        self._next_checkpoint_id = 1

    def _checkpoint_path(self, checkpoint_id: int) -> Path:
        return self.wal_dir / f"{self.session_id}.ckpt_{checkpoint_id:04d}.asitree1"

    def _append_record(self, payload: Dict[str, Any]) -> None:
        self._seq += 1
        rec = dict(payload)
        rec["seq"] = self._seq
        body = json.dumps(rec, sort_keys=True, separators=(",", ":"))
        crc = zlib.crc32(body.encode("utf-8")) & 0xFFFFFFFF
        line = f"{crc:08x}|{body}\n"
        with open(self.wal_path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def append_tokens(
        self,
        token_ids: Sequence[int],
        rng_state: int,
        phase: AsiGenPhase,
        checkpoint_id: Optional[int] = None,
        tool_journal: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Durably log newly generated or ingested tokens + exact rng_state."""
        self._append_record(
            {
                "kind": "tokens",
                "checkpoint_id": checkpoint_id,
                "token_ids": [int(t) for t in token_ids],
                "rng_state": int(rng_state & 0xFFFFFFFFFFFFFFFF),
                "phase": int(phase),
                "tool_journal": tool_journal,
            }
        )

    def write_checkpoint(
        self,
        tree: StateTree,
        label: str = "wal_ckpt",
        tool_journal: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Atomically save active StateTree state as an ASITREE1 checkpoint file
        and durably commit a checkpoint record to the WAL.
        """
        ckpt_id = self._next_checkpoint_id
        self._next_checkpoint_id += 1
        slot_id = tree.fork(label=f"{label}_{ckpt_id}")
        ckpt_file = self._checkpoint_path(ckpt_id)
        tree.save_file(slot_id, ckpt_file, self.key_hash)
        self._append_record(
            {
                "kind": "checkpoint",
                "checkpoint_id": ckpt_id,
                "pos": tree.pos,
                "token_ids": [],
                "rng_state": int(tree.rng_state & 0xFFFFFFFFFFFFFFFF),
                "phase": int(tree.phase),
                "tool_journal": tool_journal,
            }
        )
        return ckpt_id

    def resume(self, tree: StateTree) -> WalResumeResult:
        """
        Recover session from WAL:
          1. Parse all intact WAL records (tolerating a torn trailing line).
          2. Load the latest valid ASITREE1 checkpoint into `tree`.
          3. Replay ONLY un-checkpointed tail tokens into `tree`.
          4. Restore exact uint64_t rng_state and AsiGenPhase.
        """
        if not self.wal_path.exists():
            raise FileNotFoundError(f"WAL file not found: {self.wal_path}")

        records: List[Dict[str, Any]] = []
        corrupt_tail = 0
        lines = self.wal_path.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                crc_hex, body = line.split("|", 1)
                expected_crc = int(crc_hex, 16)
                actual_crc = zlib.crc32(body.encode("utf-8")) & 0xFFFFFFFF
                if actual_crc != expected_crc:
                    raise ValueError("CRC mismatch")
                rec = json.loads(body)
                records.append(rec)
            except Exception:
                # Only tolerate corruption at the tail (simulated mid-write crash)
                if idx == len(lines) - 1:
                    corrupt_tail += 1
                    break
                raise ValueError(f"Corrupt WAL record at interior line {idx + 1}")

        if records:
            self._seq = max(int(r["seq"]) for r in records)

        # Find latest checkpoint whose file exists and loads cleanly
        latest_ckpt_idx: Optional[int] = None
        latest_ckpt_id: Optional[int] = None
        for i in range(len(records) - 1, -1, -1):
            if records[i].get("kind") == "checkpoint":
                cid = int(records[i]["checkpoint_id"])
                if self._checkpoint_path(cid).exists():
                    latest_ckpt_idx = i
                    latest_ckpt_id = cid
                    self._next_checkpoint_id = max(self._next_checkpoint_id, cid + 1)
                    break

        all_tokens: List[int] = []
        tool_journal: List[Dict[str, Any]] = []
        for r in records:
            all_tokens.extend(int(t) for t in r.get("token_ids", []))
            if r.get("tool_journal") is not None:
                tool_journal.append(r["tool_journal"])

        replayed_tokens: List[int] = []
        checkpoint_pos = 0
        if latest_ckpt_idx is not None and latest_ckpt_id is not None:
            ckpt_slot_id = tree.load_file(
                self._checkpoint_path(latest_ckpt_id),
                expected_key_hash=self.key_hash,
                label=f"resumed_ckpt_{latest_ckpt_id}",
            )
            tree.restore(ckpt_slot_id)
            checkpoint_pos = tree.pos
            tail_records = records[latest_ckpt_idx + 1 :]
        else:
            tail_records = records

        # Replay ONLY un-checkpointed tail tokens
        last_rng = tree.rng_state
        last_phase = tree.phase
        for r in tail_records:
            rec_phase = AsiGenPhase(int(r.get("phase", int(last_phase))))
            for tok in r.get("token_ids", []):
                tok_i = int(tok)
                tree.step_token(tok_i, phase=rec_phase)
                replayed_tokens.append(tok_i)
            if "rng_state" in r:
                last_rng = int(r["rng_state"]) & 0xFFFFFFFFFFFFFFFF
            last_phase = rec_phase

        # Restore exact PRNG state and phase after tail replay
        tree.rng_state = last_rng
        tree.phase = last_phase
        tree.token_history = all_tokens[:]

        return WalResumeResult(
            checkpoint_id=latest_ckpt_id,
            checkpoint_pos=checkpoint_pos,
            replayed_tokens=replayed_tokens,
            all_tokens=all_tokens,
            rng_state=tree.rng_state,
            phase=tree.phase,
            tool_journal=tool_journal,
            corrupt_tail_lines_ignored=corrupt_tail,
        )


# ---------------------------------------------------------------------------
# Deterministic Mock Token Sampler (for fast crash-recovery verification)
# ---------------------------------------------------------------------------

class DeterministicMockGenerator:
    """
    Synthetic token generator backed by StateTree + exact xorshift64* sampling.
    Computes logits purely from active KV + DeltaNet state so any state
    divergence immediately produces different tokens.
    """

    def __init__(self, vocab_size: int = 64, temperature: float = 0.8) -> None:
        self.vocab_size = vocab_size
        self.temperature = temperature

    def compute_logits(self, tree: StateTree) -> List[float]:
        # Derive deterministic logits from DeltaNet ssm_state + latest KV page
        ssm = tree.deltanet.ssm_state
        conv = tree.deltanet.conv_state
        kv_acc = 0.0
        if tree.pos > 0:
            last_page = tree.kv_pages[0][(tree.pos - 1) // tree.kv_page_tokens]
            off = ((tree.pos - 1) % tree.kv_page_tokens) * tree.kv_dim
            kv_acc = sum(last_page.k_data[off : off + tree.kv_dim]) - sum(
                last_page.v_data[off : off + tree.kv_dim]
            )

        logits: List[float] = []
        for v in range(self.vocab_size):
            s = ssm[v % len(ssm)]
            c = conv[v % len(conv)]
            val = 2.5 * math.sin(s * 3.1 + c * 1.7 + kv_acc * 0.4 + v * 0.29)
            logits.append(val)
        return logits

    def sample_next_token(self, tree: StateTree) -> int:
        logits = self.compute_logits(tree)
        if self.temperature <= 0.0:
            return max(range(len(logits)), key=lambda i: logits[i])
        max_l = max(logits)
        exps = [math.exp((x - max_l) / self.temperature) for x in logits]
        total = sum(exps)
        probs = [e / total for e in exps]

        tree.rng_state, r = rng_uniform(tree.rng_state)
        cdf = 0.0
        for idx, p in enumerate(probs):
            cdf += p
            if r <= cdf:
                return idx
        return len(probs) - 1
