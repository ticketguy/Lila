import contextlib
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


BUILD_SCRIPT = Path(__file__).resolve().parents[1] / "engine" / "bench" / "build_native.py"
SPEC = importlib.util.spec_from_file_location("lila_native_build_test", BUILD_SCRIPT)
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)
REVISION = "d998c676ff463b1b8ad94ad7c0b905e281422fad"


def source_fixture(directory):
    source = Path(directory) / "llama.cpp"
    source.mkdir()
    (source / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.16)\n")
    (source / "include").mkdir()
    (source / "include" / "llama.h").write_text("/* fixture */\n")
    return source


class NativeSourceValidationTests(unittest.TestCase):
    def test_requires_a_full_upstream_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "lock.json"
            for repository, revision in (
                ("https://example.test/fork.git", REVISION),
                ("https://github.com/ggml-org/llama.cpp.git", "master"),
                ("https://github.com/ggml-org/llama.cpp.git", REVISION[:12]),
                ("https://github.com/ggml-org/llama.cpp.git", 123),
            ):
                lock.write_text(json.dumps({"repository": repository, "revision": revision}))
                with self.subTest(repository=repository, revision=revision):
                    with self.assertRaises(build.NativeBuildError):
                        build.load_lock(lock)

    def test_accepts_only_a_clean_matching_source_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            source = source_fixture(directory)
            with patch.object(build, "_git", side_effect=[str(source), REVISION, ""]):
                info = build.verify_source(source, REVISION)
            self.assertEqual(info["revision"], REVISION)
            self.assertTrue(info["clean"])

    def test_rejects_modified_or_wrong_revision_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            source = source_fixture(directory)
            cases = (
                [str(source), "a" * 40],
                [str(source), REVISION, " M src/llama.cpp"],
                [str(Path(directory))],
            )
            for replies in cases:
                with self.subTest(replies=replies):
                    with patch.object(build, "_git", side_effect=replies):
                        with self.assertRaises(build.NativeBuildError):
                            build.verify_source(source, REVISION)

    def test_fetch_does_not_overwrite_an_existing_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            source = source_fixture(directory)
            sentinel = source / "owner.txt"
            sentinel.write_text("preserve")
            with patch.object(build.subprocess, "run") as run:
                with self.assertRaises(build.NativeBuildError):
                    build.fetch_source(source, build.load_lock())
                run.assert_not_called()
            self.assertEqual(sentinel.read_text(), "preserve")

    def test_mismatched_existing_checkout_is_not_reset_even_with_fetch(self):
        with tempfile.TemporaryDirectory() as directory:
            source = source_fixture(directory)
            with patch.object(build, "verify_source", side_effect=build.NativeBuildError("mismatch")):
                with patch.object(build, "fetch_source") as fetch, patch.object(build.subprocess, "run") as run:
                    with contextlib.redirect_stderr(io.StringIO()):
                        result = build.main(["--source", str(source), "--fetch", "--build-dir", str(Path(directory) / "build")])
                    self.assertEqual(result, 1)
                    fetch.assert_not_called()
                    run.assert_not_called()

    def test_failed_fetch_leaves_no_published_checkout_and_can_be_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "upstream"

            def fake_git(command, **kwargs):
                if command[:2] == ["git", "init"]:
                    checkout = Path(command[2])
                    checkout.mkdir()
                    (checkout / "CMakeLists.txt").write_text("fixture")
                    (checkout / "include").mkdir()
                    (checkout / "include" / "llama.h").write_text("fixture")

            def fail_on_fetch(command, **kwargs):
                fake_git(command, **kwargs)
                if "fetch" in command:
                    raise build.subprocess.CalledProcessError(1, command, stderr="network unavailable")

            with patch.object(build.subprocess, "run", side_effect=fail_on_fetch):
                with patch.object(build, "verify_source") as verify:
                    with self.assertRaises(build.subprocess.CalledProcessError):
                        build.fetch_source(source, build.load_lock())
                    verify.assert_not_called()
            self.assertFalse(source.exists())
            self.assertEqual(list(Path(directory).glob(".llama-fetch-*")), [])

            def validate_staging(checkout, revision):
                self.assertEqual(revision, REVISION)
                self.assertFalse(source.exists())
                self.assertTrue((checkout / "include" / "llama.h").is_file())

            with patch.object(build.subprocess, "run", side_effect=fake_git):
                with patch.object(build, "verify_source", side_effect=validate_staging):
                    build.fetch_source(source, build.load_lock())
            self.assertEqual((source / "CMakeLists.txt").read_text(), "fixture")
            self.assertEqual(list(Path(directory).glob(".llama-fetch-*")), [])

    def test_invalid_fetched_source_is_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "upstream"
            with patch.object(build.subprocess, "run"):
                with patch.object(build, "verify_source", side_effect=build.NativeBuildError("invalid checkout")):
                    with self.assertRaises(build.NativeBuildError):
                        build.fetch_source(source, build.load_lock())
            self.assertFalse(source.exists())
            self.assertEqual(list(Path(directory).glob(".llama-fetch-*")), [])

    def test_source_created_during_fetch_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "upstream"

            def create_owner_directory(command, **kwargs):
                if "checkout" in command:
                    source.mkdir()
                    (source / "owner.txt").write_text("preserve")

            with patch.object(build.subprocess, "run", side_effect=create_owner_directory):
                with patch.object(build, "verify_source"):
                    with self.assertRaises(build.NativeBuildError):
                        build.fetch_source(source, build.load_lock())
            self.assertEqual((source / "owner.txt").read_text(), "preserve")
            self.assertEqual(list(Path(directory).glob(".llama-fetch-*")), [])


class NativeBuildManifestTests(unittest.TestCase):
    def fixture(self, directory):
        output = Path(directory) / "build"
        (output / "bin").mkdir(parents=True)
        (output / "lib").mkdir()
        (output / "bin" / "lila-bench-worker").write_bytes(b"worker")
        (output / "bin" / "llama-bench").write_bytes(b"upstream executable")
        (output / "bin" / "lila-upstream-speculative-simple").write_bytes(b"unmodified upstream validator")
        (output / "lib" / "liblila_native_bench.so").write_bytes(b"native bridge")
        (output / "lib" / "libllama.so").write_bytes(b"upstream library")
        (output / "lib" / "libggml-base.so").write_bytes(b"backend")
        (output / "CMakeCache.txt").write_text(
            "CMAKE_C_COMPILER:FILEPATH=/usr/bin/cc\n"
            "CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++\n"
            "GGML_CPU_REPACK:BOOL=ON\n"
            "CMAKE_BUILD_TYPE:STRING=Release\n"
        )
        return output

    def test_manifest_fingerprints_the_native_and_upstream_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.fixture(directory)
            with patch.object(build, "_version", return_value="fixture compiler"):
                path = build.write_manifest(output, {"revision": REVISION, "clean": True}, build.load_lock())
            data = json.loads(path.read_text())
            artifacts = {entry["relative_path"]: entry for entry in data["artifacts"]}
            self.assertEqual(data["baseline_kind"], "llama.cpp-cpp")
            self.assertEqual(data["llama_cpp"]["revision"], REVISION)
            self.assertEqual(data["cmake_settings"]["GGML_CPU_REPACK"], "ON")
            self.assertEqual(artifacts["lib/libllama.so"]["sha256"], hashlib.sha256(b"upstream library").hexdigest())
            self.assertIn("lib/libggml-base.so", artifacts)
            self.assertIn("bin/llama-bench", artifacts)
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_missing_native_library_cannot_produce_a_success_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.fixture(directory)
            (output / "lib" / "liblila_native_bench.so").unlink()
            with self.assertRaises(build.NativeBuildError):
                build.write_manifest(output, {"revision": REVISION, "clean": True}, build.load_lock())
            self.assertFalse((output / "native_build_manifest.json").exists())

    def test_build_passes_the_exact_pin_and_native_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            source = source_fixture(directory)
            output = Path(directory) / "build"
            with patch.object(build, "verify_source", return_value={"revision": REVISION, "clean": True}):
                with patch.object(build.shutil, "which", return_value="/usr/bin/cmake"):
                    with patch.object(build.subprocess, "run") as run:
                        with patch.object(build, "write_manifest", return_value=output / "native_build_manifest.json"):
                            with contextlib.redirect_stdout(io.StringIO()):
                                result = build.main(["--source", str(source), "--build-dir", str(output), "--jobs", "2"])
            self.assertEqual(result, 0)
            configure, compile_command = [call.args[0] for call in run.call_args_list]
            self.assertIn(f"-DLILA_LLAMA_CPP_COMMIT={REVISION}", configure)
            self.assertIn("-DGGML_CPU_REPACK=ON", configure)
            self.assertIn("-DGGML_CUDA=OFF", configure)
            self.assertEqual(compile_command[compile_command.index("--target") + 1:], list(build.TARGETS))

    def test_existing_cached_checkout_is_reused_without_fetch(self):
        with tempfile.TemporaryDirectory() as directory:
            source = source_fixture(directory)
            output = Path(directory) / "build"
            output.mkdir()
            (output / "CMakeCache.txt").write_text(f"LLAMA_CPP_SOURCE:PATH={source}\n")
            with patch.object(build, "verify_source", return_value={"revision": REVISION, "clean": True}) as verify:
                with patch.object(build, "fetch_source") as fetch:
                    with patch.object(build.shutil, "which", return_value="/usr/bin/cmake"):
                        with patch.object(build.subprocess, "run") as run:
                            with patch.object(build, "write_manifest", return_value=output / "manifest.json"):
                                with contextlib.redirect_stdout(io.StringIO()):
                                    result = build.main(["--build-dir", str(output), "--fetch"])
            self.assertEqual(result, 0)
            fetch.assert_not_called()
            self.assertEqual(verify.call_count, 2)
            for call in verify.call_args_list:
                self.assertEqual(call.args, (source.resolve(), REVISION))
            self.assertIn(f"-DLLAMA_CPP_SOURCE={source}", run.call_args_list[0].args[0])
            self.assertFalse((output / "source").exists())

    def test_absent_cached_source_uses_canonical_default(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "build"
            output.mkdir()
            (output / "CMakeCache.txt").write_text(f"LLAMA_CPP_SOURCE:PATH={Path(directory) / 'absent'}\n")
            self.assertEqual(build.select_source(None, output), output / "source" / "llama.cpp")


if __name__ == "__main__":
    unittest.main()
