"""
Unit tests for the Cognitive VM ('Smart Notebook') Engine Prototypes.

Covers:
  1. Multi-Slot Copy-on-Write StateTree (Idea A vs Idea B isolation, CoW page
     sharing, delete cleanup, atomic ASITREE1 save/load + CRC64 tamper check).
  2. Crash-Recoverable SessionWAL (simulated crash at token 17 + torn WAL tail,
     resuming to produce the exact same 40-token sequence & rng_state as an
     uninterrupted run, replaying only un-checkpointed tail tokens).
  3. GrammarGuardrail & Forced-Token Fast-Forward (50 adversarial/random logit
     trials -> 100% valid schema-compliant tool calls + fast-forward ratio).
  4. Adaptive Gear-Shifter (AsiStepPolicy Cruise/Careful/Branch-Verify) &
     Strict Verifiable Execution Receipts (.asireceipt.json 1-bit tamper check).

Fast synthetic tests (<1s total CPU). Run with:
    python -m unittest discover -s source/engine/experiments/cognitive_vm -p "test_*.py" -v
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

# Allow running directly or via unittest discover
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from adaptive_controller import (
    AdaptiveStepExecutor,
    AsiPrecisionGear,
    AsiStepPolicy,
    ExecutionReceipt,
    generate_receipt,
    load_receipt,
    save_receipt,
    verify_receipt,
)
from grammar_guardrail import BpeVocab, GrammarGuardrail, ToolSchema
from state_tree import (
    AsiGenPhase,
    DeterministicMockGenerator,
    SessionWAL,
    StateTree,
)


class TestStateTreeAndSessionWAL(unittest.TestCase):
    def test_branch_idea_a_vs_idea_b_zero_state_pollution(self) -> None:
        """Forking Idea A vs Idea B from a shared bookmark must share CoW KV
        pages initially and have zero cross-branch state pollution after writes."""
        tree = StateTree(n_dn_layers=4, n_fa_layers=2, kv_dim=8, kv_page_tokens=8, initial_rng_state=0xCAFEBABE)

        # Ingest a 20-token shared prompt (spans 3 KV pages per FA layer: 8+8+4)
        for tok in range(100, 120):
            tree.step_token(tok, phase=AsiGenPhase.PROMPT)

        bookmark_id = tree.fork(label="shared_prompt")
        bookmark_fp = tree.state_fingerprint()
        stats_after_fork = tree.memory_stats()
        self.assertGreater(stats_after_fork["shared_kv_pages"], 0)
        self.assertGreater(stats_after_fork["cow_savings_ratio"], 0.4)

        # Branch Idea A and generate 10 tokens
        idea_a_id = tree.branch(bookmark_id, label="idea_A")
        for tok in [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]:
            tree.step_token(tok, phase=AsiGenPhase.THINK)
        idea_a_final = tree.fork(label="idea_A_done")
        idea_a_fp = tree.state_fingerprint()
        self.assertGreater(tree.cow_copy_count, 0, "Expected CoW copy on partial page write")

        # Restore shared bookmark: must match original fingerprint bit-for-bit!
        tree.restore(bookmark_id)
        self.assertEqual(tree.state_fingerprint(), bookmark_fp)
        self.assertEqual(tree.pos, 20)

        # Branch Idea B and generate completely different tokens
        idea_b_id = tree.branch(bookmark_id, label="idea_B")
        for tok in [200, 201, 202, 203, 204, 205]:
            tree.step_token(tok, phase=AsiGenPhase.THINK)
        idea_b_final = tree.fork(label="idea_B_done")
        idea_b_fp = tree.state_fingerprint()

        self.assertNotEqual(idea_a_fp, idea_b_fp)

        # Switching back to Idea A must be 100% unpolluted by Idea B
        tree.restore(idea_a_final)
        self.assertEqual(tree.state_fingerprint(), idea_a_fp)
        self.assertEqual(tree.pos, 30)

        # Deleting Idea B slots frees their private pages without harming Idea A or bookmark
        phys_before = tree.memory_stats()["physical_kv_pages"]
        tree.delete(idea_b_final)
        tree.delete(idea_b_id)
        phys_after = tree.memory_stats()["physical_kv_pages"]
        self.assertLessEqual(phys_after, phys_before)

        tree.restore(bookmark_id)
        self.assertEqual(tree.state_fingerprint(), bookmark_fp)
        tree.restore(idea_a_final)
        self.assertEqual(tree.state_fingerprint(), idea_a_fp)

        # Clean up unused branch start slot
        tree.delete(idea_a_id)
        self.assertEqual(tree.state_fingerprint(), idea_a_fp)

    def test_save_and_load_file_and_tamper_detection(self) -> None:
        """Atomic ASITREE1 save/load round-trip + CRC-64 1-bit tamper rejection."""
        tree = StateTree(n_dn_layers=4, n_fa_layers=2, kv_dim=8, kv_page_tokens=8, initial_rng_state=0x11223344)
        for tok in range(1, 25):
            tree.step_token(tok, phase=AsiGenPhase.THINK)
        slot_id = tree.fork(label="snap")
        expected_fp = tree.state_fingerprint()
        key_hash = hashlib.sha256(b"session-key-1").digest()

        with tempfile.TemporaryDirectory() as tmpdir:
            snap_path = Path(tmpdir) / "slot.asitree1"
            tree.save_file(slot_id, snap_path, key_hash)

            # Load into a fresh StateTree
            tree2 = StateTree(n_dn_layers=4, n_fa_layers=2, kv_dim=8, kv_page_tokens=8)
            loaded_slot = tree2.load_file(snap_path, expected_key_hash=key_hash, label="restored")
            tree2.restore(loaded_slot)
            self.assertEqual(tree2.state_fingerprint(), expected_fp)

            # Wrong key_hash must fail
            wrong_key = hashlib.sha256(b"wrong-key").digest()
            with self.assertRaises(ValueError):
                tree2.load_file(snap_path, expected_key_hash=wrong_key)

            # 1-bit flip in payload must fail CRC-64
            raw = bytearray(snap_path.read_bytes())
            raw[-1] ^= 0x01
            tampered_path = Path(tmpdir) / "tampered.asitree1"
            tampered_path.write_bytes(raw)
            with self.assertRaises(ValueError):
                tree2.load_file(tampered_path, expected_key_hash=key_hash)

    def test_wal_crash_at_token_17_resumes_bit_exact(self) -> None:
        """Simulated crash at token 17 (with torn trailing WAL line) must
        reload checkpoint, replay only tail tokens, restore exact rng_state,
        and produce the exact same 40-token sequence as an uninterrupted run."""
        prompt_tokens = [3, 7, 11, 15, 19, 23]
        total_gen_tokens = 40
        crash_after = 17
        checkpoint_every = 10
        seed = 0xDEADBEEF12345678

        gen = DeterministicMockGenerator(vocab_size=64, temperature=0.85)

        # --- 1. Uninterrupted reference run ---
        ref_tree = StateTree(n_dn_layers=4, n_fa_layers=2, kv_dim=8, kv_page_tokens=8, initial_rng_state=seed)
        for pt in prompt_tokens:
            ref_tree.step_token(pt, phase=AsiGenPhase.PROMPT)
        ref_generated = []
        for step in range(total_gen_tokens):
            phase = AsiGenPhase.THINK if step < 20 else AsiGenPhase.ANSWER
            tok = gen.sample_next_token(ref_tree)
            ref_tree.step_token(tok, phase=phase)
            ref_generated.append(tok)
        ref_final_rng = ref_tree.rng_state
        ref_final_fp = ref_tree.state_fingerprint()

        # --- 2. Interrupted run that crashes at token 17 ---
        with tempfile.TemporaryDirectory() as tmpdir:
            wal = SessionWAL(tmpdir, session_id="sess_crash_17")
            live_tree = StateTree(n_dn_layers=4, n_fa_layers=2, kv_dim=8, kv_page_tokens=8, initial_rng_state=seed)
            for pt in prompt_tokens:
                live_tree.step_token(pt, phase=AsiGenPhase.PROMPT)
            wal.append_tokens(prompt_tokens, live_tree.rng_state, AsiGenPhase.PROMPT)
            wal.write_checkpoint(live_tree, label="after_prompt")

            pre_crash_generated = []
            for step in range(crash_after):
                phase = AsiGenPhase.THINK if step < 20 else AsiGenPhase.ANSWER
                tok = gen.sample_next_token(live_tree)
                live_tree.step_token(tok, phase=phase)
                pre_crash_generated.append(tok)
                wal.append_tokens([tok], live_tree.rng_state, phase)
                if (step + 1) % checkpoint_every == 0:
                    wal.write_checkpoint(live_tree, label=f"step_{step + 1}")

            # Simulate an abrupt power-loss torn write at the tail of the WAL
            with open(wal.wal_path, "a", encoding="utf-8") as f:
                f.write('deadbeef|{"kind":"tokens","token_ids":[99')  # truncated!

            # --- 3. Fresh process resumes from WAL ---
            resumed_tree = StateTree(n_dn_layers=4, n_fa_layers=2, kv_dim=8, kv_page_tokens=8, initial_rng_state=0)
            wal2 = SessionWAL(tmpdir, session_id="sess_crash_17")
            res = wal2.resume(resumed_tree)

            self.assertEqual(res.corrupt_tail_lines_ignored, 1)
            # Latest checkpoint was at prompt (6) + 10 generated = pos 16;
            # only the remaining 7 un-checkpointed tail tokens (10..16) should be replayed!
            self.assertEqual(res.checkpoint_pos, len(prompt_tokens) + 10)
            self.assertEqual(len(res.replayed_tokens), crash_after - 10)
            self.assertEqual(res.all_tokens, prompt_tokens + pre_crash_generated)

            # Continue generating remaining tokens (17..39)
            post_crash_generated = []
            for step in range(crash_after, total_gen_tokens):
                phase = AsiGenPhase.THINK if step < 20 else AsiGenPhase.ANSWER
                tok = gen.sample_next_token(resumed_tree)
                resumed_tree.step_token(tok, phase=phase)
                post_crash_generated.append(tok)
                wal2.append_tokens([tok], resumed_tree.rng_state, phase)

            full_resumed_generated = pre_crash_generated + post_crash_generated
            self.assertEqual(full_resumed_generated, ref_generated)
            self.assertEqual(resumed_tree.rng_state, ref_final_rng)
            self.assertEqual(resumed_tree.state_fingerprint(), ref_final_fp)


class TestGrammarGuardrailAndFastForward(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab = BpeVocab.build_realistic_tool_vocab()
        self.tools = [
            ToolSchema(
                name="get_weather",
                properties={
                    "city": {"type": "string", "maxLength": 10},
                    "units": {"enum": ["celsius", "fahrenheit"]},
                },
                required=("city", "units"),
            ),
            ToolSchema(
                name="search_notes",
                properties={
                    "query": {"type": "string", "maxLength": 10},
                    "limit": {"type": "integer"},
                },
                required=("query", "limit"),
            ),
            ToolSchema(
                name="read_file",
                properties={
                    "path": {"type": "string", "maxLength": 12},
                    "line": {"type": "integer"},
                },
                required=("path", "line"),
            ),
        ]
        self.guardrail = GrammarGuardrail(self.vocab, self.tools, wrap_xml=True)
        self.allowed_names = {t.name for t in self.tools}

    def test_adversarial_random_logits_produce_100pct_valid_schema_json(self) -> None:
        """Even under adversarial + random logits trying to emit garbage or
        unregistered tools, 50/50 runs must produce 100% valid JSON matching
        the exact loaded tool schemas."""
        rng = random.Random(2026)
        evil_ids = [
            self.vocab.str_to_id[s]
            for s in ("}}}", "unregistered_evil_tool", "DROP TABLE users;", "NaN", '{"broken": [}')
            if s in self.vocab.str_to_id
        ]

        total_tokens_all = 0
        total_ff_all = 0
        total_lm_head_all = 0

        for _trial in range(50):
            def adversarial_logits() -> list[float]:
                logits = [rng.uniform(-5.0, 5.0) for _ in range(self.vocab.vocab_size)]
                # Actively try to inject malformed JSON / unregistered tools!
                for eid in evil_ids:
                    logits[eid] = 100.0
                return logits

            _tids, text, telem = self.guardrail.generate_constrained(adversarial_logits)
            self.assertTrue(text.startswith("<tool_call>\n"))
            self.assertTrue(text.endswith("\n</tool_call>"))

            inner_json = text[len("<tool_call>\n") : -len("\n</tool_call>")]
            obj = json.loads(inner_json)  # Must parse cleanly every single time!
            self.assertIn(obj["name"], self.allowed_names)
            self.assertIsInstance(obj["arguments"], dict)

            if obj["name"] == "get_weather":
                self.assertEqual(set(obj["arguments"].keys()), {"city", "units"})
                self.assertIsInstance(obj["arguments"]["city"], str)
                self.assertIn(obj["arguments"]["units"], ("celsius", "fahrenheit"))
            elif obj["name"] == "search_notes":
                self.assertEqual(set(obj["arguments"].keys()), {"query", "limit"})
                self.assertIsInstance(obj["arguments"]["query"], str)
                self.assertIsInstance(obj["arguments"]["limit"], int)
            elif obj["name"] == "read_file":
                self.assertEqual(set(obj["arguments"].keys()), {"path", "line"})
                self.assertIsInstance(obj["arguments"]["path"], str)
                self.assertIsInstance(obj["arguments"]["line"], int)

            total_tokens_all += telem.total_tokens
            total_ff_all += telem.fast_forwarded_tokens
            total_lm_head_all += telem.lm_head_calls

        ff_ratio = total_ff_all / total_tokens_all
        self.assertEqual(total_ff_all + total_lm_head_all, total_tokens_all)
        # Significant fraction of <tool_call> tokens are fast-forwarded with 0 lm_head calls
        self.assertGreater(ff_ratio, 0.35, f"Expected >35% fast-forward ratio, got {ff_ratio:.2%}")

    def test_single_tool_fast_forward_savings_high(self) -> None:
        """With 1 loaded tool, tool name + all JSON boilerplate are fast-forwarded."""
        single_guard = GrammarGuardrail(self.vocab, [self.tools[0]], wrap_xml=True)
        # Realistic step-dependent logits choosing "Tokyo", closing '"', and "celsius"
        desired_seq = [
            self.vocab.str_to_id["Tokyo"],
            self.vocab.str_to_id['"'],
            self.vocab.str_to_id["celsius"],
        ]
        call_idx = [0]

        def guided_logits() -> list[float]:
            logits = [-2.0] * self.vocab.vocab_size
            idx = call_idx[0]
            call_idx[0] += 1
            if idx < len(desired_seq):
                logits[desired_seq[idx]] = 10.0
            return logits

        _tids, text, telem = single_guard.generate_constrained(guided_logits)
        inner = text[len("<tool_call>\n") : -len("\n</tool_call>")]
        obj = json.loads(inner)
        self.assertEqual(obj, {"name": "get_weather", "arguments": {"city": "Tokyo", "units": "celsius"}})
        # With BPE subwords, almost the entire call is fast-forwarded (>65%)!
        self.assertGreater(telem.fast_forward_ratio, 0.65)
        self.assertLessEqual(telem.lm_head_calls, 3)


class TestAdaptiveGearShifterAndReceipts(unittest.TestCase):
    def test_step_policy_cruise_careful_and_branch_verify(self) -> None:
        """Verify AsiStepPolicy shifts gears cleanly based on margin & entropy."""
        policy = AsiStepPolicy(
            margin_threshold=1.5,
            entropy_threshold=1.2,
            branch_verify_margin=0.25,
        )

        # High confidence: top1=8.0, top2=1.0 -> margin=7.0, low entropy -> CRUISE_E03
        cruise_t = policy.decide([8.0, 1.0, 0.0, -1.0], step_index=0, pos=10, phase=AsiGenPhase.ANSWER)
        self.assertEqual(cruise_t.selected_gear, AsiPrecisionGear.CRUISE_E03)
        self.assertFalse(cruise_t.escalated)

        # Moderate uncertainty: top1=2.0, top2=1.2 -> margin=0.8 < 1.5 -> CAREFUL_Q6K
        careful_t = policy.decide([2.0, 1.2, 0.0, -1.0], step_index=1, pos=11, phase=AsiGenPhase.THINK)
        self.assertEqual(careful_t.selected_gear, AsiPrecisionGear.CAREFUL_Q6K)
        self.assertTrue(careful_t.escalated)

        # High entropy even with decent margin: many near-equal logits -> CAREFUL_Q6K
        flat_tail = [3.0, 1.4] + [1.35] * 20
        ent_t = policy.decide(flat_tail, step_index=2, pos=12, phase=AsiGenPhase.THINK)
        self.assertGreater(ent_t.entropy, 1.2)
        self.assertEqual(ent_t.selected_gear, AsiPrecisionGear.CAREFUL_Q6K)

        # Extreme ambiguity: top1=2.05, top2=2.00 -> margin=0.05 < 0.25 -> BRANCH_VERIFY
        bv_t = policy.decide([2.05, 2.00, -2.0, -3.0], step_index=3, pos=13, phase=AsiGenPhase.THINK)
        self.assertEqual(bv_t.selected_gear, AsiPrecisionGear.BRANCH_VERIFY)
        self.assertTrue(bv_t.escalated)

    def test_adaptive_executor_branch_verify_with_state_tree(self) -> None:
        """Branch-and-verify forks StateTree, picks the higher-scoring Q6_K
        continuation, and deletes all temporary slots with zero leaks."""
        tree = StateTree(n_dn_layers=2, n_fa_layers=1, kv_dim=4, kv_page_tokens=8)
        tree.step_token(1, phase=AsiGenPhase.PROMPT)

        # Cruise logits have a tie between token 2 and token 3 at pos==1,
        # triggering BRANCH_VERIFY. Exact Q6_K lookahead strongly rewards
        # taking token 3 (gives high-confidence continuation).
        def cruise_logits(st: StateTree) -> list[float]:
            if st.pos == 1:
                return [0.0, 0.0, 2.02, 2.00, -1.0]  # margin 0.02 -> BRANCH_VERIFY
            return [0.0, 8.0, 0.0, 0.0, 0.0]  # high confidence -> CRUISE_E03

        def careful_logits(st: StateTree) -> list[float]:
            if st.pos == 1:
                return [0.0, 0.0, 2.02, 2.00, -1.0]
            # If branch chose token 3, continuation is super confident (high log_prob);
            # if branch chose token 2, continuation is flat/uncertain (low log_prob).
            if len(st.token_history) >= 2 and st.token_history[1] == 3:
                return [0.0, 9.0, 0.0, 0.0, 0.0]
            return [1.0, 1.0, 1.0, 1.0, 1.0]

        policy = AsiStepPolicy(margin_threshold=1.5, entropy_threshold=1.2, branch_verify_margin=0.25)
        executor = AdaptiveStepExecutor(policy, tree, cruise_logits, careful_logits, lookahead_steps=2)

        tok1, telem1 = executor.execute_step(step_index=0, phase=AsiGenPhase.THINK)
        self.assertEqual(telem1.selected_gear, AsiPrecisionGear.BRANCH_VERIFY)
        self.assertTrue(telem1.branch_verified)
        self.assertEqual(tok1, 3, "Branch-and-verify should pick token 3 over greedy token 2")
        self.assertEqual(len(tree.slots), 0, "All temporary branch slots must be cleaned up")

        tok2, telem2 = executor.execute_step(step_index=1, phase=AsiGenPhase.ANSWER)
        self.assertEqual(telem2.selected_gear, AsiPrecisionGear.CRUISE_E03)
        self.assertEqual(tok2, 1)

        summary = executor.summary()
        self.assertEqual(summary["branch_verify_steps"], 1)
        self.assertEqual(summary["cruise_e03_steps"], 1)

    def test_verifiable_execution_receipt_and_1bit_tamper_detection(self) -> None:
        """ExecutionReceipt must verify cleanly on deterministic replay and
        catch any 1-bit tamper across all 8 provenance fields + receipt seal."""
        base_kwargs = dict(
            cartridge_bytes_or_sha=b"ASI_CARTRIDGE_WEIGHTS_V2_SAMPLE",
            engine_bytes_or_sha=b"LILA_ASI_ENGINE_BINARY_E03_E04",
            prompt_token_ids=[101, 202, 303, 404],
            grammar_canonical='[{"name":"get_weather"}]',
            seed=0x9988776655443322,
            tool_observations=[{"tool": "get_weather", "result": {"temp_c": 21}}],
            output_token_ids=[55, 56, 57, 58, 59],
            numerics_version=2,
        )

        receipt = generate_receipt(**base_kwargs)
        replay_receipt = generate_receipt(**base_kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            rpath = Path(tmpdir) / "run_001.asireceipt.json"
            save_receipt(receipt, rpath)
            loaded = load_receipt(rpath)

        res_ok = verify_receipt(loaded, replay_receipt)
        self.assertTrue(res_ok.ok, f"Expected valid receipt, got mismatches: {res_ok.mismatches}")

        # 1-bit tamper checks on every single provenance input
        tamper_cases = [
            ("cartridge_sha256", {"cartridge_bytes_or_sha": b"ASI_CARTRIDGE_WEIGHTS_V2_SAMPLF"}),
            ("engine_sha256", {"engine_bytes_or_sha": b"LILA_ASI_ENGINE_BINARY_E03_E05"}),
            ("numerics_version", {"numerics_version": 3}),
            ("prompt_token_ids_sha256", {"prompt_token_ids": [101, 202, 303, 405]}),
            ("grammar_sha256", {"grammar_canonical": '[{"name":"get_weatheR"}]'}),
            ("seed", {"seed": 0x9988776655443323}),
            (
                "tool_observations_sha256",
                {"tool_observations": [{"tool": "get_weather", "result": {"temp_c": 22}}]},
            ),
            ("output_token_ids_sha256", {"output_token_ids": [55, 56, 57, 58, 60]}),
        ]
        for expected_field, override in tamper_cases:
            mod_kwargs = dict(base_kwargs)
            mod_kwargs.update(override)
            tampered_replay = generate_receipt(**mod_kwargs)
            res = verify_receipt(loaded, tampered_replay)
            self.assertFalse(res.ok, f"Tamper in {expected_field} was not caught!")
            self.assertIn(expected_field, res.mismatches)

        # Direct tamper of saved receipt JSON (changing seed without updating seal)
        tampered_dict = loaded.to_dict()
        tampered_dict["seed"] ^= 1
        tampered_loaded = ExecutionReceipt.from_dict(tampered_dict)
        res_seal = verify_receipt(tampered_loaded, replay_receipt)
        self.assertFalse(res_seal.ok)
        self.assertTrue(any("receipt_sha256" in m for m in res_seal.mismatches))


if __name__ == "__main__":
    unittest.main(verbosity=2)
