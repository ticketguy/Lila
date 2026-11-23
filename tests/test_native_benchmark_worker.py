"""Exercise the compiled native C ABI and executable, without Python model bindings."""

import ctypes
import json
import subprocess
import unittest
from pathlib import Path


BUILD = Path(__file__).resolve().parents[1] / "engine" / "bench" / "build"
WORKER = BUILD / "bin" / "lila-bench-worker"
LIBRARY = BUILD / "lib" / "liblila_native_bench.so"


@unittest.skipUnless(LIBRARY.is_file() and WORKER.is_file(), "build the native benchmark first")
class CompiledNativeWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = ctypes.CDLL(str(LIBRARY))
        cls.library.lila_bench_abi_version.argtypes = []
        cls.library.lila_bench_abi_version.restype = ctypes.c_uint32
        cls.library.lila_bench_execute.argtypes = [
            ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_size_t,
        ]
        cls.library.lila_bench_execute.restype = ctypes.c_int
        cls.library.lila_bench_free_string.argtypes = [ctypes.c_void_p]
        cls.library.lila_bench_free_string.restype = None

    def execute(self, request):
        response = ctypes.c_void_p()
        error = ctypes.create_string_buffer(1024)
        code = self.library.lila_bench_execute(request, ctypes.byref(response), error, len(error))
        try:
            value = json.loads(ctypes.string_at(response.value)) if response.value else None
        finally:
            self.library.lila_bench_free_string(response)
        return code, value, error.value.decode("utf-8")

    def test_native_library_returns_owned_json_and_reports_loaded_upstream(self):
        self.assertEqual(self.library.lila_bench_abi_version(), 1)
        code, response, error = self.execute(b'{"op":"info"}')
        self.assertEqual((code, error), (0, ""))
        self.assertTrue(response["native"])
        self.assertEqual(response["baseline_kind"], "llama.cpp-cpp")
        paths = {entry["component"]: Path(entry["path"]) for entry in response["library_paths"]}
        self.assertIn("native_bench", paths)
        self.assertIn("llama", paths)
        self.assertIn("ggml_cpu", paths)
        self.assertTrue(all(path.is_absolute() and path.is_file() for path in paths.values()))

    def test_invalid_json_and_null_inputs_fail_without_crossing_c_abi(self):
        for request in (None, b"invalid json", b"[]", b'{"op":"unknown"}'):
            with self.subTest(request=request):
                code, response, error = self.execute(request)
                self.assertEqual(code, -1)
                self.assertIsNone(response)
                self.assertTrue(error)
        error = ctypes.create_string_buffer(4)
        code = self.library.lila_bench_execute(b'{"op":"info"}', None, error, len(error))
        self.assertEqual(code, -1)
        self.assertEqual(error.raw[-1], 0)

    def test_rejected_trial_does_not_need_a_model_or_leave_library_unusable(self):
        request = {
            "op": "trial", "engine": "llama", "n_ctx": 4, "n_threads": 2,
            "n_batch": 4, "n_gen": 3, "gguf_path": "/does/not/exist.gguf",
            "tokens": {"t1": [1], "t2": [2], "long": [3]},
        }
        code, response, error = self.execute(json.dumps(request).encode())
        self.assertEqual(code, -1)
        self.assertIsNone(response)
        self.assertIn("exceeds n_ctx", error)
        self.assertEqual(self.execute(b'{"op":"info"}')[0], 0)

    def test_executable_returns_one_json_object_and_diagnostics_on_stderr(self):
        good = subprocess.run([str(WORKER)], input='{"op":"info"}\n', capture_output=True, text=True)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertEqual(json.loads(good.stdout)["abi_version"], 1)
        bad = subprocess.run([str(WORKER)], input='{"op":"unknown"}\n', capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(bad.stdout, "")
        self.assertIn("Unknown operation", bad.stderr)

    def test_invalid_lookup_configuration_fails_before_loading_model(self):
        base = {"op": "trial", "engine": "llama", "n_ctx": 8, "n_threads": 2,
                "n_batch": 4, "n_gen": 1, "gguf_path": "/missing.gguf",
                "tokens": {"t1": [1], "t2": [2], "long": [3]}}
        for options, diagnostic in (
            ({"type": "invented"}, "Unsupported training-free"),
            ({"type": "none,ngram-simple"}, "Unsupported training-free"),
            ({"type": "ngram-simple,"}, "Unsupported training-free"),
            ({"type": "ngram-simple", "n_max": 8}, "one physical batch"),
            ({"type": "ngram-simple", "rollback": "unsafe"}, "rollback"),
        ):
            with self.subTest(options=options):
                code, response, error = self.execute(json.dumps({**base, "llama_lookup": options}).encode())
                self.assertEqual(code, -1)
                self.assertIsNone(response)
                self.assertIn(diagnostic, error)

    def test_invalid_cpu_tuning_settings_fail_before_loading_model(self):
        base = {"op": "trial", "engine": "llama", "n_ctx": 8, "n_threads": 2,
                "n_batch": 4, "n_gen": 1, "gguf_path": "/missing.gguf",
                "tokens": {"t1": [1], "t2": [2], "long": [3]}}
        for options in ({"cpu_poll": -1}, {"cpu_poll": 101}, {"cpu_ids": [-1]}, {"cpu_ids": []}):
            with self.subTest(options=options):
                code, response, error = self.execute(json.dumps({**base, **options}).encode())
                self.assertEqual(code, -1)
                self.assertIsNone(response)
                self.assertIn("cpu_", error)


if __name__ == "__main__":
    unittest.main()
