"""Contract tests for native trials, without model loads or Python bindings."""

import builtins
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from engine.tests import bench_strict_bar as bench


TOKENS = {"t1": [7, 8], "t2": [9], "long": [10, 11, 12]}


def trial_result(engine="asi", n_gen=2):
    return {
        "engine": engine,
        "native": True,
        "load_s": 0.3,
        "load_open_s": 0.2,
        "populate_s": 0.1,
        "t1_ttft": 0.1,
        "t1_dec": 12.0,
        "t2_ttft": 0.2,
        "t2_dec": 11.0,
        "long_prefill_tps": 40.0,
        "rss_mb": 620.0,
        "vm_hwm_mb": 625.0,
        "ru_minflt": 20,
        "ru_majflt": 0,
        "ru_nvcsw": 30,
        "ru_nivcsw": 3,
        "t2_eval_tokens": len(TOKENS["t2"]),
        "t2_pos_before": len(TOKENS["t1"]) + n_gen,
        "t1_first_tok": 13,
        "t2_first_tok": 14,
        "t1_generated_ids": [13] * (n_gen + 1),
        "t2_generated_ids": [14] * (n_gen + 1),
    }


class NativeWorkerProtocolTests(unittest.TestCase):
    def test_request_uses_json_stdin_and_a_single_executable_argument(self):
        request = {"op": "tokenize", "prompts": {"t1": "Ẹ káàárọ̀ 🌸"}}
        response = subprocess.CompletedProcess([], 0, json.dumps(TOKENS), "")
        with patch.object(bench, "_native_worker_path", return_value=Path("/tmp/worker with spaces")):
            with patch.object(bench.subprocess, "run", return_value=response) as run:
                self.assertEqual(bench._native_request(request), TOKENS)
        args, kwargs = run.call_args
        self.assertEqual(args[0], ["/tmp/worker with spaces"])
        self.assertEqual(json.loads(kwargs["input"]), request)
        self.assertIn("Ẹ káàárọ̀", kwargs["input"])
        self.assertTrue(kwargs["capture_output"])
        self.assertNotIn("shell", kwargs)

    def test_missing_worker_fails_without_a_python_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "absent-worker")
            with patch.object(bench.subprocess, "run") as run:
                with self.assertRaisesRegex(FileNotFoundError, "Native C\\+\\+ benchmark worker not found"):
                    bench._native_request({"op": "info"}, missing)
            run.assert_not_called()

    def test_existing_nonexecutable_worker_has_a_clear_error(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = Path(directory) / "worker"
            worker.write_text("fixture")
            worker.chmod(0o600)
            with self.assertRaisesRegex(PermissionError, "not executable"):
                bench._native_worker_path(str(worker))

    def test_worker_can_be_selected_from_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = Path(directory) / "worker"
            worker.write_text("fixture")
            worker.chmod(0o700)
            with patch.dict(bench.os.environ, {"LILA_NATIVE_BENCH_WORKER": str(worker)}):
                self.assertEqual(bench._native_worker_path(), worker.resolve())

    def test_native_failure_surfaces_the_native_diagnostic(self):
        response = subprocess.CompletedProcess([], 5, "", "model architecture unsupported")
        with patch.object(bench, "_native_worker_path", return_value=Path("/tmp/worker")):
            with patch.object(bench.subprocess, "run", return_value=response):
                with self.assertRaisesRegex(RuntimeError, "exit 5.*model architecture unsupported"):
                    bench._native_request({"op": "trial"})

    def test_native_response_must_be_one_json_object(self):
        for stdout in ("log line\n{}", "{}\n{}", "[1,2]", "not json"):
            with self.subTest(stdout=stdout):
                response = subprocess.CompletedProcess([], 0, stdout, "native diagnostic")
                with patch.object(bench, "_native_worker_path", return_value=Path("/tmp/worker")):
                    with patch.object(bench.subprocess, "run", return_value=response):
                        with self.assertRaises(RuntimeError):
                            bench._native_request({"op": "info"})

    def test_tokenization_happens_once_in_native_cpp(self):
        with patch.object(bench, "_native_request", return_value=TOKENS) as call:
            self.assertEqual(bench._tokenize_once("canonical.gguf", "worker"), TOKENS)
        call.assert_called_once_with(
            {
                "op": "tokenize",
                "model_path": "canonical.gguf",
                "prompts": {"t1": bench.T1_PROMPT, "t2": bench.T2_DELTA, "long": bench.LONG_PROMPT},
            },
            "worker",
        )

    def test_malformed_tokens_are_rejected_before_execution(self):
        for value in ([], [True], [-1], [2147483648], ["7"]):
            with self.subTest(value=value):
                tokens = {**TOKENS, "t1": value}
                with patch.object(bench, "_native_request") as call:
                    with self.assertRaises(ValueError):
                        bench._run_worker_subprocess(
                            "asi", "model.asi", "model.gguf", "asi.so", json.dumps(tokens),
                            128, 2, 32, 2,
                        )
                call.assert_not_called()


class NativeTrialTests(unittest.TestCase):
    def test_repacking_cannot_be_overridden_with_non_boolean_values(self):
        for value in ("off", 0, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "cpu_repack"):
                    bench._validate_llama_options({"cpu_repack": value})
        self.assertEqual(bench._validate_llama_options({"cpu_repack": False}), {"cpu_repack": False})

    def test_both_engines_receive_identical_tokens_and_explicit_settings(self):
        requests = []

        def execute(request, worker):
            requests.append(request)
            self.assertEqual(worker, "/tmp/native-worker")
            return trial_result(request["engine"])

        before = {"steal": 5, "iowait": 1, "user": 10, "system": 5, "total": 30}
        after = {"steal": 8, "iowait": 2, "user": 15, "system": 7, "total": 42}
        with patch.object(bench, "_native_request", side_effect=execute):
            with patch.object(bench, "_read_proc_stat_cpu", side_effect=[before, after, before, after]):
                for engine in ("asi", "llama"):
                    result = bench._run_worker_subprocess(
                        engine, "model.asi", "model.gguf", "asi.so", json.dumps(TOKENS),
                        128, 2, 32, 2, False,
                        native_worker="/tmp/native-worker", llama_flash_attn="on",
                    )
                    self.assertEqual(result["steal_jiffies"], 3)
                    self.assertEqual(result["total_jiffies"], 12)
                    self.assertEqual(result["t1_generated_ids"], [13, 13, 13])
        self.assertEqual(requests[0]["tokens"], requests[1]["tokens"])
        self.assertEqual(requests[0]["tokens"], TOKENS)
        self.assertEqual(requests[1]["flash_attn"], "on")
        self.assertEqual(requests[1]["n_threads"], 2)
        self.assertEqual(requests[1]["n_batch"], 32)
        self.assertFalse(requests[1]["prepopulate"])
        self.assertEqual(requests[1]["asi_lib_path"], str(Path("asi.so").resolve()))

    def test_small_context_and_nonpositive_sizes_fail_before_loading_models(self):
        for settings in ((3, 2, 32, 2), (128, 0, 32, 2), (128, 2, 0, 2), (128, 2, 32, 0)):
            with self.subTest(settings=settings):
                with patch.object(bench, "_native_request") as call:
                    with self.assertRaises(ValueError):
                        bench._run_worker_subprocess(
                            "llama", "model.asi", "model.gguf", "asi.so", json.dumps(TOKENS), *settings,
                        )
                call.assert_not_called()

    def test_invalid_native_results_cannot_enter_statistics(self):
        replacements = (
            {"native": False}, {"engine": "python"}, {"t1_dec": float("nan")},
            {"validation_only": True},
            {"t2_dec": 0.0}, {"ru_majflt": -1}, {"t2_eval_tokens": 3},
            {"t2_eval_tokens": True}, {"t2_pos_before": 0}, {"t2_pos_before": 4.0},
            {"t1_generated_ids": [13]}, {"t2_first_tok": 15},
        )
        for replacement in replacements:
            with self.subTest(replacement=replacement):
                with self.assertRaises(RuntimeError):
                    bench._validate_trial_result({**trial_result(), **replacement}, "asi", TOKENS, 2)

    def test_native_wrappers_keep_existing_call_signatures(self):
        with patch.object(bench, "_run_worker_subprocess", return_value={"fixture": True}) as call:
            bench.run_asi_trial("model.asi", "asi.so", [7, 8], [9], [10, 11, 12], 128, 2, 32, 2)
            self.assertEqual(call.call_args.args[0], "asi")
            bench.run_llama_trial("model.gguf", [7, 8], [9], [10, 11, 12], 128, 2, 32, 2)
            self.assertEqual(call.call_args.args[0], "llama")
            self.assertEqual(json.loads(call.call_args.args[4]), TOKENS)

    def test_harness_import_and_worker_mode_need_no_python_inference_package(self):
        original_import = builtins.__import__

        def block_binding(name, *args, **kwargs):
            if name == "llama_cpp" or name.startswith("llama_cpp."):
                raise AssertionError("Python inference dependency was imported")
            return original_import(name, *args, **kwargs)

        spec = importlib.util.spec_from_file_location("native_bench_without_binding", bench.__file__)
        module = importlib.util.module_from_spec(spec)
        with patch.object(builtins, "__import__", side_effect=block_binding):
            spec.loader.exec_module(module)
            args = ["bench", "--worker", "llama", "--tokens-json", json.dumps(TOKENS)]
            with patch.object(sys, "argv", args):
                with patch.object(module, "_run_worker_subprocess", return_value=trial_result("llama")) as worker:
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(module.main(), 0)
            self.assertEqual(worker.call_args.args[0], "llama")


class NativeOrchestrationTests(unittest.TestCase):
    def test_interleaving_alternates_order_and_preserves_raw_pair_schema(self):
        args = SimpleNamespace(
            asi="model.asi", gguf="model.gguf", lib="asi.so", n_ctx=128,
            n_threads=2, n_batch=32, n_gen=2, n=2, prepopulate=True,
            native_worker="native-worker", llama_flash_attn="off",
            run_provenance={"baseline_kind": "llama.cpp-cpp", "native_build": {"llama_commit": "abc"}},
        )
        calls = []

        def execute(engine, *values, **kwargs):
            calls.append((engine, values, kwargs))
            return trial_result(engine)

        passport = {"cpu_model": "fixture"}
        with patch.object(bench, "_run_worker_subprocess", side_effect=execute):
            with patch.object(bench, "_collect_hardware_passport", return_value=passport):
                with patch.object(bench, "_print_hardware_passport"):
                    with patch.object(bench, "_summarize_and_print", return_value=({}, "PASS", {}, {})):
                        with redirect_stdout(io.StringIO()):
                            report = bench._run_benchmark_for_threads(
                                args, 2, TOKENS, json.dumps(TOKENS), "asi-hash", "gguf-hash"
                            )
        self.assertEqual([entry[0] for entry in calls], ["asi", "llama", "asi", "llama", "llama", "asi"])
        self.assertEqual([pair["order"] for pair in report["pairs"]], [["asi", "llama"], ["llama", "asi"]])
        self.assertEqual(set(report["pairs"][0]), {"pair", "order", "asi", "llama"})
        self.assertEqual(report["config"]["n_pairs"], 2)
        self.assertEqual(report["config"]["baseline_kind"], "llama.cpp-cpp")
        self.assertEqual(report["config"]["generated_tokens_per_turn"], 3)
        self.assertIn("started_at_utc", report["config"])
        self.assertIn("completed_at_utc", report["config"])
        self.assertEqual(len(report["config"]["tokens_sha256"]), 64)
        for _, values, kwargs in calls:
            self.assertEqual(json.loads(values[3]), TOKENS)
            self.assertEqual(kwargs["native_worker"], "native-worker")

    def test_provenance_records_runtime_and_native_binary_hashes(self):
        args = SimpleNamespace(native_worker="worker", lib="asi.so")
        with patch.object(bench, "_native_worker_path", return_value=Path("/tmp/worker")):
            with patch.object(bench, "_sha256_file", side_effect=["worker-hash", "asi-hash"]):
                with patch.object(bench, "_native_request", return_value={"llama_commit": "123", "compiler": "fixture"}):
                    with patch.object(bench, "_source_provenance", return_value={"commit": "456", "dirty": True}):
                        result = bench._collect_run_provenance(args)
        self.assertEqual(result["native_worker_sha256"], "worker-hash")
        self.assertEqual(result["asi_runtime_sha256"], "asi-hash")
        self.assertEqual(result["native_build"]["llama_commit"], "123")
        self.assertTrue(result["source_git"]["dirty"])
        self.assertEqual(result["baseline_kind"], "llama.cpp-cpp")
        self.assertEqual(result["native_libraries"], [])

    def test_loaded_library_changes_are_visible_even_when_worker_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            worker = root / "bin" / "worker"
            worker.write_bytes(b"unchanged executable")
            worker.chmod(0o700)
            asi = root / "asi.so"
            asi.write_bytes(b"unchanged ASI runtime")
            library = root / "libllama.so"
            library.write_bytes(b"first upstream build")
            info = {"library_paths": [{"component": "llama", "path": str(library)}]}
            args = SimpleNamespace(native_worker=str(worker), lib=str(asi))
            with patch.object(bench, "_native_request", return_value=info):
                with patch.object(bench, "_source_provenance", return_value={"commit": "fixture", "dirty": False}):
                    first = bench._collect_run_provenance(args)
                    library.write_bytes(b"replacement upstream build")
                    second = bench._collect_run_provenance(args)
            self.assertEqual(first["native_worker_sha256"], second["native_worker_sha256"])
            self.assertEqual(first["asi_runtime_sha256"], second["asi_runtime_sha256"])
            self.assertNotEqual(first["native_libraries"][0]["sha256"], second["native_libraries"][0]["sha256"])
            self.assertEqual(first["native_libraries"][0]["path"], str(library))

    def test_missing_reported_loaded_library_fails_instead_of_trusting_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "missing-libllama.so")
            info = {"library_paths": [{"component": "llama", "path": missing}]}
            with patch.object(bench, "_native_worker_path", return_value=Path("/tmp/worker")):
                with patch.object(bench, "_native_request", return_value=info):
                    with self.assertRaisesRegex(RuntimeError, "Unable to fingerprint loaded native library llama"):
                        bench._collect_run_provenance(SimpleNamespace(native_worker="worker", lib="asi.so"))

    def test_manifest_and_selected_execution_environment_are_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            root, worker, info, manifest_data = self._manifest_bundle(Path(directory))
            asi = root / "asi.so"
            asi.write_bytes(b"runtime")
            manifest = root / "native_build_manifest.json"
            args = SimpleNamespace(native_worker=str(worker), lib=str(asi))
            with patch.dict(bench.os.environ, {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "LD_LIBRARY_PATH": "/tmp/fixture"}, clear=True):
                with patch.object(bench, "_native_request", return_value=info):
                    with patch.object(bench, "_source_provenance", return_value={}):
                        result = bench._collect_run_provenance(args)
            self.assertEqual(result["native_build_manifest"]["data"], manifest_data)
            self.assertEqual(result["native_build_manifest"]["sha256"], bench._sha256_file(str(manifest)))
            self.assertTrue(result["upstream_manifest_verified"])
            self.assertEqual(result["cpu_execution_env"], {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "LD_LIBRARY_PATH": "/tmp/fixture"})

    @staticmethod
    def _manifest_bundle(root):
        (root / "bin").mkdir()
        (root / "lib").mkdir()
        worker = root / "bin" / "worker"
        worker.write_bytes(b"worker")
        worker.chmod(0o700)
        artifacts = [{"relative_path": "bin/worker", "sha256": bench._sha256_file(str(worker))}]
        libraries = []
        for component in ("native_bench", "llama", "ggml_base", "ggml_backend", "ggml_cpu"):
            library = root / "lib" / (component + ".so")
            library.write_bytes(component.encode())
            libraries.append({"component": component, "path": str(library)})
            artifacts.append({"relative_path": str(library.relative_to(root)), "sha256": bench._sha256_file(str(library))})
        manifest_data = {"llama_cpp": {"revision": "fixture-pin", "clean": True}, "artifacts": artifacts}
        (root / "native_build_manifest.json").write_text(json.dumps(manifest_data))
        return root, worker, {"upstream_commit": "fixture-pin", "library_paths": libraries}, manifest_data

    def test_modified_loaded_library_is_rejected_against_the_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root, worker, info, _ = self._manifest_bundle(Path(directory))
            asi = root / "asi.so"
            asi.write_bytes(b"runtime")
            Path(info["library_paths"][1]["path"]).write_bytes(b"other upstream build")
            with patch.object(bench, "_native_request", return_value=info):
                with self.assertRaisesRegex(RuntimeError, "does not match the build manifest"):
                    bench._collect_run_provenance(SimpleNamespace(native_worker=str(worker), lib=str(asi)))

    def test_loader_override_is_rejected_even_with_unchanged_bundled_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root, worker, info, _ = self._manifest_bundle(Path(directory))
            asi = root / "asi.so"
            asi.write_bytes(b"runtime")
            replacement = root / "outside-libllama.so"
            replacement.write_bytes(b"loader override")
            info["library_paths"][1]["path"] = str(replacement)
            with patch.object(bench, "_native_request", return_value=info):
                with self.assertRaisesRegex(RuntimeError, "does not match the build manifest"):
                    bench._collect_run_provenance(SimpleNamespace(native_worker=str(worker), lib=str(asi)))

    def test_manifest_cannot_certify_a_different_upstream_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            root, worker, info, _ = self._manifest_bundle(Path(directory))
            asi = root / "asi.so"
            asi.write_bytes(b"runtime")
            info["upstream_commit"] = "other-pin"
            with patch.object(bench, "_native_request", return_value=info):
                with self.assertRaisesRegex(RuntimeError, "does not match the reported clean upstream revision"):
                    bench._collect_run_provenance(SimpleNamespace(native_worker=str(worker), lib=str(asi)))

    def test_blas_build_requires_the_loaded_vendor_library_to_be_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root, worker, info, _ = self._manifest_bundle(Path(directory))
            asi = root / "asi.so"
            asi.write_bytes(b"runtime")
            info["ggml_blas"] = True
            with patch.object(bench, "_native_request", return_value=info):
                with self.assertRaisesRegex(RuntimeError, "did not identify all libraries"):
                    bench._collect_run_provenance(SimpleNamespace(native_worker=str(worker), lib=str(asi)))

    def test_invalid_cli_counts_fail_before_native_or_model_loading(self):
        for option in ("--n", "--n-ctx", "--n-batch", "--n-gen"):
            with self.subTest(option=option):
                with patch.object(sys, "argv", ["bench", option, "0"]):
                    with patch.object(bench, "_collect_run_provenance") as collect:
                        with redirect_stderr(io.StringIO()):
                            with self.assertRaises(SystemExit):
                                bench.main()
                collect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
