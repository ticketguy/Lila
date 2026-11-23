import os
import unittest
from unittest.mock import patch

from engine.experiments import compare_native as compare


class NativeExperimentComparisonTests(unittest.TestCase):
    def test_three_profile_positions_are_balanced_at_n15(self):
        names = ["working", "candidate", "llama_cpp"]
        orders = compare.balanced_orders(names, 15)
        self.assertEqual(len(orders), 15)
        for name in names:
            for position in range(3):
                self.assertEqual(sum(order[position] == name for order in orders), 5)
        self.assertEqual(len({tuple(order) for order in orders}), 6)

    def test_profile_environment_does_not_leak_after_failure(self):
        with patch.dict(os.environ, {"LILA_ASI_SPECULATIVE": "original"}):
            self.assertNotIn("LILA_EXPERIMENT_TEST_ENV", os.environ)
            with self.assertRaises(RuntimeError):
                with compare.child_environment({"LILA_ASI_SPECULATIVE": "0", "LILA_EXPERIMENT_TEST_ENV": "set"}):
                    self.assertEqual(os.environ["LILA_ASI_SPECULATIVE"], "0")
                    raise RuntimeError("trial failure")
            self.assertEqual(os.environ["LILA_ASI_SPECULATIVE"], "original")
            self.assertNotIn("LILA_EXPERIMENT_TEST_ENV", os.environ)

    def test_paired_gains_use_block_ratios_and_direction(self):
        higher = compare.paired_gain_interval([12, 24, 36], [10, 20, 30], "higher", 100)
        lower = compare.paired_gain_interval([10, 20, 30], [12, 24, 36], "lower", 100)
        self.assertAlmostEqual(higher["median_pct"], 20)
        self.assertEqual(higher["median_pct"], lower["median_pct"])
        self.assertAlmostEqual(higher["ci95_lo_pct"], 20)

    def test_adoption_is_rejected_when_one_path_can_regress(self):
        values = {key: {"paired_gain": {"ci95_lo_pct": 1}, "mwu_p": .01}
                  for key in (*compare.bench.PRIMARY_METRICS, "rss_mb")}
        values["t2_dec"]["paired_gain"]["ci95_lo_pct"] = -.01
        result = compare.conservative_adoption_gate(values, 15, True)
        self.assertEqual(result["decision"], "RETAIN_WORKING")
        self.assertIn("t2_dec", result["metrics_without_proven_nonregression"])
        values["t2_dec"]["paired_gain"]["ci95_lo_pct"] = 1
        self.assertEqual(compare.conservative_adoption_gate(values, 15, False)["decision"], "RETAIN_WORKING")
        self.assertEqual(compare.conservative_adoption_gate(values, 3, True)["decision"], "RETAIN_WORKING")

    def test_cpp_options_cannot_override_model_or_tokens(self):
        options = {"n_threads": 4, "n_threads_batch": 4, "backend_sampling": True,
                   "llama_lookup": {"type": "ngram-simple", "n_max": 3, "ngram_n": 4}}
        self.assertEqual(compare.bench._validate_llama_options(options), options)
        for key in ("gguf_path", "engine", "tokens", "n_gen", "n_ctx"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare.bench._validate_llama_options({**options, key: "override"})


if __name__ == "__main__":
    unittest.main()
