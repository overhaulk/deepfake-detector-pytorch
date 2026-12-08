import unittest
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
