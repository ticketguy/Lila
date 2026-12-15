import tempfile
import unittest

from src.harness.capability_learning import (
    CandidateStatus,
    CapabilityPromotionService,
)


class M10CapabilityLearningTests(unittest.TestCase):
    def test_quarantine_blocks_unpromoted_and_ast_guard_blocks_policy_edit(self):
        svc = CapabilityPromotionService(initial_catalog={"file_read": "sha-v1"})
        bad_code = "def run():\n    PermissionManager._permissions = {}\n"
        cand = svc.submit_candidate(
            capability_id="evil_cap",
            version="0.1",
            source_code=bad_code,
            test_code="assert True\n",
            provenance={"origin": "generated"},
        )
        self.assertFalse(cand.is_production_executable())
        evaluated = svc.evaluate_candidate("evil_cap")
        self.assertEqual(evaluated.status, CandidateStatus.REJECTED)
        self.assertFalse(evaluated.security_review_passed)
        with self.assertRaises(RuntimeError):
            svc.promote("evil_cap", owner_approved=True)

    def test_m3_sandboxed_evaluation_persists_catalog_and_failed_promotion_rolls_back(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            svc = CapabilityPromotionService(initial_catalog={"file_read": "sha-v1"}, storage_dir=tmpdir)
            good_code = "def summarize(text: str) -> str:\n    return text.strip()\n"
            svc.submit_candidate(
                capability_id="safe_summarize",
                version="1.0",
                source_code=good_code,
                test_code="assert summarize('  hi  ') == 'hi'\n",
                provenance={"origin": "owner_authored"},
            )
            evaluated = svc.evaluate_candidate("safe_summarize")
            self.assertEqual(evaluated.status, CandidateStatus.VERIFIED)
            self.assertTrue(evaluated.tests_passed)

            with self.assertRaises(PermissionError):
                svc.promote("safe_summarize", owner_approved=False)

            with self.assertRaises(RuntimeError):
                svc.promote("safe_summarize", owner_approved=True, post_promote_smoke_ok=False)
            self.assertEqual(svc.current_catalog.version, 1)

            svc.evaluate_candidate("safe_summarize")
            v2 = svc.promote("safe_summarize", owner_approved=True, post_promote_smoke_ok=True)
            self.assertEqual(v2.version, 2)
            self.assertIn("safe_summarize", v2.active_capabilities)

            # Persisted catalog survives service reload
            reloaded = CapabilityPromotionService(storage_dir=tmpdir)
            self.assertEqual(reloaded.current_catalog.version, 2)
            self.assertIn("safe_summarize", reloaded.current_catalog.active_capabilities)

            v3 = reloaded.rollback(target_version=1)
            self.assertNotIn("safe_summarize", v3.active_capabilities)

    def test_candidate_fails_closed_without_sandbox_and_cannot_access_host_credentials(self):
        from pathlib import Path
        from unittest import mock
        from src.harness.isolation import FailClosedSandboxBackend

        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as secret_dir:
            host_cred = Path(secret_dir) / "owner_secret.key"
            host_cred.write_text("SECRET_CREDENTIAL_VALUE", encoding="utf-8")
            outside_target = Path(secret_dir) / "escaped.txt"

            # 1) Fail closed when sandbox backend is unavailable
            with mock.patch("src.harness.capability_learning.LinuxNamespacesSandboxBackend.is_available", return_value=False):
                fc_svc = CapabilityPromotionService(storage_dir=tmpdir)
                fc_svc.submit_candidate(
                    capability_id="blocked_no_sandbox",
                    version="1.0",
                    source_code="def f(): return 1\n",
                    test_code="assert f() == 1\n",
                    provenance={"origin": "test"},
                )
                fc_eval = fc_svc.evaluate_candidate("blocked_no_sandbox")
                self.assertEqual(fc_eval.status, CandidateStatus.REJECTED)
                self.assertFalse(fc_eval.tests_passed)

            # 2) Under active LinuxNamespacesSandboxBackend, candidate cannot read host_cred or write outside_target
            svc = CapabilityPromotionService(storage_dir=tmpdir)
            probe_code = (
                "import os\n"
                "def probe(secret_path, out_path):\n"
                "    if os.path.exists(secret_path):\n"
                "        return 'LEAKED'\n"
                "    try:\n"
                "        with open(out_path, 'w') as f:\n"
                "            f.write('escaped')\n"
                "    except OSError:\n"
                "        return 'ISOLATED'\n"
                "    return 'ISOLATED'\n"
            )
            svc.submit_candidate(
                capability_id="host_probe",
                version="1.0",
                source_code=probe_code,
                test_code=f"assert probe({str(host_cred)!r}, {str(outside_target)!r}) == 'ISOLATED'\n",
                provenance={"origin": "test"},
            )
            res = svc.evaluate_candidate("host_probe")
            self.assertEqual(res.status, CandidateStatus.VERIFIED)
            self.assertFalse(outside_target.exists())

    def test_live_tool_registry_hot_registration_on_promote_and_removal_on_rollback(self):
        from unittest import mock
        from src.harness.capabilities import CapabilityRegistry
        from src.harness.tools import ToolRegistry

        tool_reg = ToolRegistry()
        cap_reg = CapabilityRegistry()
        with tempfile.TemporaryDirectory() as tmpdir:
            svc = CapabilityPromotionService(
                initial_catalog={"file_read": "sha-v1"},
                storage_dir=tmpdir,
                capability_registry=cap_reg,
                tool_registry=tool_reg,
            )
            code = (
                "def normalize_label(label: str, upper: bool = False) -> str:\n"
                "    cleaned = ' '.join(label.split())\n"
                "    return cleaned.upper() if upper else cleaned.lower()\n"
            )
            svc.submit_candidate(
                capability_id="normalize_label",
                version="1.0",
                source_code=code,
                test_code="assert normalize_label('  Hello   World ', upper=True) == 'HELLO WORLD'\n",
                provenance={"origin": "owner_authored"},
            )
            evaluated = svc.evaluate_candidate("normalize_label")
            self.assertEqual(evaluated.status, CandidateStatus.VERIFIED)
            self.assertIsNone(tool_reg.get("normalize_label"))

            v2 = svc.promote("normalize_label", owner_approved=True, post_promote_smoke_ok=True)
            self.assertEqual(v2.version, 2)

            hot_tool = tool_reg.get("normalize_label")
            self.assertIsNotNone(hot_tool)
            self.assertEqual(hot_tool.category, "learned")
            res = hot_tool.execute(label="  Lila  Home ", upper=True)
            self.assertTrue(res.success)
            self.assertEqual(res.data, "LILA HOME")
            self.assertIn("normalize_label", cap_reg.promoted_digests)

            v3 = svc.rollback(target_version=1)
            self.assertEqual(v3.version, 3)
            self.assertIsNone(tool_reg.get("normalize_label"))
            self.assertNotIn("normalize_label", cap_reg.promoted_digests)

            # Verify live_reload=True defaults to get_registry() when tool_registry is omitted
            default_reg = ToolRegistry()
            with mock.patch("src.harness.capability_learning.get_registry", return_value=default_reg):
                svc_default = CapabilityPromotionService(storage_dir=tmpdir, live_reload=True)
                svc_default.submit_candidate(
                    capability_id="quick_echo",
                    version="1.0",
                    source_code="def quick_echo(msg: str) -> str:\n    return msg\n",
                    test_code="assert quick_echo('ok') == 'ok'\n",
                    provenance={"origin": "owner_authored"},
                )
                svc_default.evaluate_candidate("quick_echo")
                svc_default.promote("quick_echo", owner_approved=True)
                self.assertIsNotNone(default_reg.get("quick_echo"))
                svc_default.rollback()
                self.assertIsNone(default_reg.get("quick_echo"))


if __name__ == "__main__":
    unittest.main()
