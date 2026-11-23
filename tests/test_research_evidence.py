"""Reject stale evidence without removing faster, output-changing C++ controls."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from engine.experiments import check_evidence as evidence


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value))


class ResearchEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.build = self.root / "candidate"
        self.build.mkdir()
        source = self.root / "engine/experiments/spec_verify/tests/model_parity.cpp"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"model validation source")
        artifacts = {}
        for name in ("liblila_asi_candidate.so", "liblila_asi_working.so", "test_spec_verify", "model_parity"):
            path = self.build / name
            path.write_bytes(name.encode())
            artifacts[name] = {"path": str(path), "sha256": digest(path)}
        self.asi = self.root / "model.asi"
        self.gguf = self.root / "model.gguf"
        self.asi.write_bytes(b"ASI weights")
        self.gguf.write_bytes(b"GGUF weights")
        working = self.root / "working.so"
        working.write_bytes(b"working")
        self.manifest = {"sanitizer_tests": True, "artifacts": artifacts,
                         "working_fingerprints": {"working.so": digest(working)}}
        self.manifest_path = self.build / "candidate_manifest.json"
        save(self.manifest_path, self.manifest)
        names = ("english_general", "french", "spanish", "yoruba", "arabic", "chinese",
                 "code", "strict_t1", "strict_t2", "sampled_english", "forced_cache_divergence")
        cases = [{"name": name, "bit_exact": True, "prefix_restore_parity": True,
                  "generated_ids": [1] * 64, "temperature": .7 if name == "sampled_english" else 0,
                  "diverge_step": 16 if name == "forced_cache_divergence" else -1} for name in names]
        self.parity = {"all_passed": True, "candidate_manifest": self.manifest,
                       "candidate_manifest_sha256": digest(self.manifest_path),
                       "parity_source_sha256": digest(source),
                       "parity_binary_sha256": digest(self.build / "model_parity"),
                       "asi_sha256": digest(self.asi), "gguf_sha256": digest(self.gguf),
                       "runs": [{"n_threads": n, "passed": True, "total_logits_compared": 1000,
                                 "cases": copy.deepcopy(cases)} for n in (1, 2)]}
        self.parity_path = self.build / "model_parity.json"
        save(self.parity_path, self.parity)

    def candidate(self):
        return evidence.candidate_evidence(self.build, self.root, self.asi, self.gguf)

    def test_matching_accuracy_evidence_is_accepted(self):
        self.assertEqual(self.candidate()["threads"], [1, 2])

    def test_rebuilt_candidate_cannot_reuse_old_passing_accuracy_evidence(self):
        path = self.build / "liblila_asi_candidate.so"
        path.write_bytes(b"new experiment")
        self.manifest["artifacts"][path.name]["sha256"] = digest(path)
        save(self.manifest_path, self.manifest)
        with self.assertRaisesRegex(RuntimeError, "Validated candidate manifest changed"):
            self.candidate()

    def test_changed_weights_cannot_reuse_old_accuracy_evidence(self):
        self.asi.write_bytes(b"another model")
        with self.assertRaisesRegex(RuntimeError, "Validated ASI model changed"):
            self.candidate()

    def test_failed_incomplete_or_short_accuracy_checks_are_rejected(self):
        bad_records = []
        failed = copy.deepcopy(self.parity)
        failed["all_passed"] = False
        bad_records.append(failed)
        missing_threads = copy.deepcopy(self.parity)
        missing_threads["runs"].pop()
        bad_records.append(missing_threads)
        missing_language = copy.deepcopy(self.parity)
        missing_language["runs"][0]["cases"].pop(0)
        bad_records.append(missing_language)
        short = copy.deepcopy(self.parity)
        short["runs"][0]["cases"][0]["generated_ids"] = [1]
        bad_records.append(short)
        for record in bad_records:
            with self.subTest(record=bad_records.index(record)):
                save(self.parity_path, record)
                with self.assertRaises(RuntimeError):
                    self.candidate()

    def cpp_fixture(self):
        worker = self.root / "worker"
        library = self.root / "libllama.so"
        manifest = self.root / "native_build_manifest.json"
        worker.write_bytes(b"worker executable")
        library.write_bytes(b"native C++ engine")
        manifest.write_text("{}")
        build = {"native_worker": str(worker), "native_worker_sha256": digest(worker),
                 "upstream_manifest_verified": True,
                 "native_build_manifest": {"path": str(manifest), "sha256": digest(manifest)},
                 "native_libraries": [{"path": str(library), "sha256": digest(library)}]}
        search = {"status": "complete", "builds": [build], "inputs": {"gguf_sha256": digest(self.gguf)},
                  "configurations": {}, "selections": {}}
        choices = []
        for objective in ("decode", "lookup", "prefill", "total"):
            profile = {"native_worker": str(worker), "environment": {},
                       "options": {"llama_lookup": {"type": "ngram-simple" if objective == "lookup" else "none"}}}
            exact = objective != "lookup"
            quality = "EXACT_GENERATED_IDS" if exact else "OUTPUT_IDENTITY_FAILED"
            selection = {**profile, "objective": objective, "configuration_id": objective,
                         "confirmation_n": 3, "exact_reference_ids": exact, "quality_status": quality,
                         "native_worker_sha256": digest(worker), "native_build_manifest_sha256": digest(manifest),
                         "gguf_sha256": digest(self.gguf)}
            search["configurations"][objective] = {"profile": profile, "confirmation": [{}, {}, {}],
                                                   "exact_reference_ids": exact, "quality_status": quality}
            search["selections"][objective] = {"selection": selection}
            path = self.root / ("best_" + objective + ".json")
            save(path, selection)
            choices.append(path)
        search_path = self.root / "search.json"
        save(search_path, search)
        return search_path, search, choices, library

    def test_faster_cpp_control_with_failed_identity_stays_in_the_comparison(self):
        path, _, choices, _ = self.cpp_fixture()
        proof = evidence.cpp_selections(path, choices)
        self.assertEqual(len(proof["controls"]), 4)
        self.assertFalse(proof["controls"][1]["exact_reference_ids"])

    def test_dynamic_library_change_is_detected_even_when_executable_is_unchanged(self):
        path, _, choices, library = self.cpp_fixture()
        library.write_bytes(b"another C++ library")
        with self.assertRaisesRegex(RuntimeError, r"Tuned C\+\+ library changed"):
            evidence.cpp_selections(path, choices)

    def test_cpp_settings_cannot_be_weakened_after_selection(self):
        path, _, choices, _ = self.cpp_fixture()
        selected = json.loads(choices[1].read_text())
        selected["options"]["llama_lookup"]["type"] = "none"
        save(choices[1], selected)
        with self.assertRaisesRegex(RuntimeError, "differ from their search record"):
            evidence.cpp_selections(path, choices)

    def test_unfinished_search_and_missing_speculative_control_are_rejected(self):
        path, search, choices, _ = self.cpp_fixture()
        with self.assertRaisesRegex(RuntimeError, "Keep generation, speculative"):
            evidence.cpp_selections(path, [p for p in choices if "lookup" not in p.name])
        search["status"] = "running"
        save(path, search)
        with self.assertRaisesRegex(RuntimeError, "must finish"):
            evidence.cpp_selections(path, choices)


if __name__ == "__main__":
    unittest.main()
