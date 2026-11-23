"""Keep failed/output-changing or unconfirmed configurations out of selection."""
import unittest

from engine.bench import tune_native


def sample(t1, t2, prefill):
    return {"t1_dec_s": t1, "t2_dec_s": t2, "long_prefill_s": prefill,
            "t1_ttft": 1, "t2_ttft": 1}


class NativeTuningSelectionTests(unittest.TestCase):
    def test_confirmation_uses_all_measurements_and_rejects_unsafe_results(self):
        rows = [
            {"name": "failed", "eligible": False, "screening": [sample(.01, .01, .01)],
             "confirmation": [sample(.01, .01, .01)]},
            {"name": "lucky_screen", "eligible": True, "screening": [sample(.1, .1, .1)],
             "confirmation": [sample(3, 3, 10), sample(1, 1, 10), sample(3, 3, 10)]},
            {"name": "confirmed", "eligible": True, "screening": [sample(1, 1, 10)],
             "confirmation": [sample(2, 2, 10), sample(2, 2, 10), sample(2, 2, 10)]},
            {"name": "not_confirmed", "eligible": True, "screening": [sample(.01, .01, .01)]},
        ]
        ranked = tune_native.ranked(rows, "decode", confirmed=True)
        self.assertEqual([row["name"] for row in ranked], ["confirmed", "lucky_screen"])

    def test_distinct_builds_and_lookup_settings_never_share_a_configuration_id(self):
        base = {"label": "one", "native_worker": "/native/worker", "options": {"n_threads": 2}, "environment": {}}
        renamed = {**base, "label": "two"}
        self.assertEqual(tune_native.identity(base), tune_native.identity(renamed))
        different_build = {**base, "native_worker": "/blas/worker"}
        lookup = tune_native.changed(base, "lookup", llama_lookup={"type": "ngram-simple"})
        self.assertEqual(len({tune_native.identity(row) for row in (base, different_build, lookup)}), 3)


if __name__ == "__main__":
    unittest.main()
