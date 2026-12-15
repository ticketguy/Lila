"""Tests for WorkspaceEnvironment, standalone file_patch/rollback_file_backup tools,
ServiceHealthProbeVerifier default wiring, and CapabilityRegistry promotion/snapshot methods.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import unittest

from src.harness.capabilities import (
    CapabilityManifest,
    CapabilityRegistry,
    build_legacy_capability_registry,
)
from src.harness.capability_learning import CapabilityPromotionService
from src.harness.system_tools import (
    _file_write,
    record_file_read_access,
    register_all_system_tools,
)
from src.harness.tools import ToolRegistry
from src.harness.verification import (
    IndependentVerifierRegistry,
    ServiceHealthProbeVerifier,
    VerificationStatus,
)
from src.harness.workspace import EnvironmentModel, WorkspaceEnvironment


class _OkHealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


class WorkspaceEnvironmentTests(unittest.TestCase):
    def test_environment_snapshot_and_run_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with WorkspaceEnvironment(tmp) as env:
                snap = env.environment_snapshot()
                self.assertIsInstance(snap, EnvironmentModel)
                self.assertEqual(snap.workspace_root, str(Path(tmp).resolve()))
                self.assertFalse(snap.staging_active)
                self.assertEqual(snap.selected_backend, "fail-closed")
                self.assertIn("os_name", snap.to_dict())

                outcome = env.run_command([sys.executable, "-c", "print('workspace-ok')"])
                self.assertEqual(outcome.state, "succeeded")
                self.assertIn("workspace-ok", outcome.stdout)

                # Fail-closed when sandbox-required without an approved strong backend
                blocked = env.run_command(
                    [sys.executable, "-c", "print('nope')"],
                    execution_backend="sandbox-required",
                )
                self.assertEqual(blocked.state, "failed")
                self.assertEqual(blocked.reason_code, "sandbox.unavailable_or_unapproved")

    def test_stage_commit_and_rollback_patch_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "hello.txt"
            target.write_text("v1\n", encoding="utf-8")

            with WorkspaceEnvironment(root) as env:
                # Stage an edit without mutating primary
                env.stage_patch("hello.txt", "v2\n")
                self.assertTrue(env.environment_snapshot().staging_active)
                self.assertEqual(target.read_text(encoding="utf-8"), "v1\n")
                self.assertIn("-v1", env.staged_diff())
                self.assertIn("+v2", env.staged_diff())

                # Rollback uncommitted staged edit
                env.rollback_patch()
                self.assertFalse(env.environment_snapshot().staging_active)
                self.assertEqual(target.read_text(encoding="utf-8"), "v1\n")

                # Stage again and commit
                env.stage_patch("hello.txt", "v2\n")
                promoted = env.commit_patch(owner_approved=True)
                self.assertEqual(promoted, ("hello.txt",))
                self.assertFalse(env.environment_snapshot().staging_active)
                self.assertEqual(target.read_text(encoding="utf-8"), "v2\n")

                # Rollback committed patch
                restored = env.rollback_patch()
                self.assertEqual(restored, ("hello.txt",))
                self.assertEqual(target.read_text(encoding="utf-8"), "v1\n")


class SystemToolsRegistrationTests(unittest.TestCase):
    def test_file_patch_and_rollback_file_backup_registered_as_tools(self) -> None:
        registry = ToolRegistry()
        register_all_system_tools(registry=registry)

        patch_tool = registry.get("file_patch")
        rollback_tool = registry.get("rollback_file_backup")
        self.assertIsNotNone(patch_tool)
        self.assertIsNotNone(rollback_tool)

        # Ensure legacy capability projection covers newly registered tools
        cap_registry = build_legacy_capability_registry(registry)
        self.assertIsNotNone(cap_registry.get("org.lila.capability.files.patch", "0.0.0-legacy"))
        self.assertIsNotNone(cap_registry.get("org.lila.capability.files.rollback-backup", "0.0.0-legacy"))

        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "mod.py"
            sample.write_text("x = 1\n", encoding="utf-8")
            record_file_read_access(str(sample))

            res = patch_tool.execute(path=str(sample), target="x = 1", replacement="x = 2")
            self.assertTrue(res.success, res.error)
            self.assertEqual(sample.read_text(encoding="utf-8"), "x = 2\n")

            # _file_write SEARCH/REPLACE block still works
            sr_res = _file_write(
                str(sample),
                "<<<<<<< SEARCH\nx = 2\n=======\nx = 3\n>>>>>>> REPLACE",
            )
            self.assertTrue(sr_res.success, sr_res.error)
            self.assertEqual(sample.read_text(encoding="utf-8"), "x = 3\n")

            # Rollback via standalone tool restores previous backup
            rb_res = rollback_tool.execute(path=str(sample))
            self.assertTrue(rb_res.success, rb_res.error)
            self.assertEqual(sample.read_text(encoding="utf-8"), "x = 2\n")


class VerificationWiringTests(unittest.TestCase):
    def test_service_health_probe_verifier_wired_into_default_verifiers(self) -> None:
        registry = IndependentVerifierRegistry()
        self.assertIsInstance(
            registry.default_verifiers.get("service_health"),
            ServiceHealthProbeVerifier,
        )

        server = ThreadingHTTPServer(("127.0.0.1", 0), _OkHealthHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            ev = registry.verify(
                "service_health_probe",
                {"health_url": f"http://127.0.0.1:{port}/health"},
                reported_success=True,
            )
            self.assertEqual(ev.status, VerificationStatus.VERIFIED)
            self.assertEqual(ev.verifier_id, ServiceHealthProbeVerifier.verifier_id)
        finally:
            server.shutdown()
            server.server_close()

        ev_no_url = registry.verify("service_health_probe", {}, reported_success=True)
        self.assertEqual(ev_no_url.status, VerificationStatus.UNVERIFIED)


class CapabilityRegistryAndManifestTests(unittest.TestCase):
    def test_optional_output_contract_and_promotion_snapshot_methods(self) -> None:
        manifest = CapabilityManifest(
            capability_id="org.lila.capability.test.optional-output",
            contract_version="1.0.0",
            display_name="test_optional_output",
            summary="Manifest without explicit output_contract",
            input_arguments=(),
            availability_observations={
                "registered_observation": True,
                "legacy_prompt_visible": True,
                "legacy_risk_label": "low",
                "legacy_permission_label": "auto",
                "daemon_without_approval_callback": "not_approval_gated",
            },
            legacy_provenance={
                "provider_module": "tests",
                "provider_digest_status": "unverified",
                "provider_integrity_digest": None,
                "legacy_tool_name": "test_optional_output",
            },
        )
        self.assertEqual(manifest.output_contract["kind"], "observed_legacy_tool_result")

        registry = CapabilityRegistry()
        registry.register(manifest)
        saved_snapshot = registry.snapshot()

        # Direct (digest, metadata) API
        registry.record_promoted_digest("sha256-abc", {"capability_id": "cap.alpha", "version": 2})
        self.assertEqual(registry.promoted_digests["cap.alpha"]["digest"], "sha256-abc")

        # Manifest snapshot restore
        registry.restore_catalog_snapshot(saved_snapshot)
        self.assertIs(registry.get(manifest.capability_id, "1.0.0"), manifest)

        # Integration with CapabilityPromotionService
        with tempfile.TemporaryDirectory() as tmp:
            svc = CapabilityPromotionService(
                initial_catalog={"cap.base": "sha-v1"},
                storage_dir=tmp,
                capability_registry=registry,
            )
            cand = svc.submit_candidate(
                capability_id="cap.new",
                version="1.0.0",
                source_code="def run():\n    return 1\n",
                test_code="assert run() == 1\n",
                provenance={"origin": "unit_test"},
            )
            evaluated = svc.evaluate_candidate("cap.new")
            self.assertEqual(evaluated.status.value, "verified")
            svc.promote("cap.new", owner_approved=True, post_promote_smoke_ok=True)
            self.assertEqual(registry.promoted_digests["cap.new"]["digest"], cand.source_digest)

            svc.rollback(target_version=1)
            self.assertNotIn("cap.new", registry.promoted_digests)
            self.assertEqual(registry.promoted_digests["cap.base"]["digest"], "sha-v1")


if __name__ == "__main__":
    unittest.main()
