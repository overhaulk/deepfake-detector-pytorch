from collections import Counter
import json
import unittest
from ensemble_detector import EVALUATION
import numpy as np
from forensic_detector import meets_target, scores


class ForensicDecisionTests(unittest.TestCase):
    def test_both_accuracy_requirements(self):
        self.assertTrue(meets_target(40 / 48, 113 / 144))
        self.assertFalse(meets_target(39 / 48, 113 / 144))
        self.assertFalse(meets_target(40 / 48, 112 / 144))
        self.assertFalse(meets_target(0.83, 1.0))
        self.assertTrue(meets_target(0.84, 0.78))

    def test_mix_uses_fake_probability(self):
        x = np.zeros((2, 2))
        raw = np.array([0.2, 0.8])
        rule = dict(coef=[0, 0], intercept=0.0, mix=0.5)
        np.testing.assert_allclose(scores(rule, x, raw), [0.35, 0.65])

    def test_replication_manifest_is_disjoint_and_balanced(self):
        original = json.loads((EVALUATION / "frame-manifest.json").read_text())
        repeat = json.loads((EVALUATION / "replication-manifest.json").read_text())
        for field in ("archive", "sha256"):
            self.assertTrue({r[field] for r in original}.isdisjoint(r[field] for r in repeat))
        counts = Counter(r["archive"] for r in repeat)
        self.assertEqual(len(counts), 36)
        self.assertEqual(set(counts.values()), {3})
        self.assertEqual(Counter(r["file"].split("/")[1] for r in repeat), {"real":54, "fake":54})
