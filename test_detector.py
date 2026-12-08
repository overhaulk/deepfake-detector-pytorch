from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from detector import encoder, features, predict
from train_detector import pool_scores, report


class DetectorTests(unittest.TestCase):
    def test_pooling_weights_archives_equally(self):
        paths = [Path("7_0.png"), Path("7_1.png"), Path("2_0.png")]
        labels, scores = pool_scores(paths, [1, 1, 0], [0.5, 0.9, 0.2])
        np.testing.assert_array_equal(labels, [1, 0])
        np.testing.assert_allclose(scores, [0.7, 0.2])

    def test_accuracy_and_fake_positive_mapping(self):
        m = report(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.5, 0.1]), 0.5)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (2, 1, 0, 1))
        self.assertEqual(m["accuracy"], 0.75)

    def test_checkpoint_reloads_without_pretrained_download(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"sample.png"
            Image.new("RGB", (64, 64), "#c08981").save(path)
            net = encoder(pretrained=False)
            vec = torch.from_numpy(features(net, [path])[0]).double()
            coef = torch.linspace(0, 0.01, vec.numel(), dtype=torch.float64)
            checkpoint = Path(tmp)/"model.pt"
            torch.save(dict(format_version=1, encoder=net.state_dict(), coef=coef,
                            intercept=-0.2, threshold=0.6), checkpoint)
            pred = predict(checkpoint, path)
            expected = torch.sigmoid(vec @ coef - 0.2).item()
            self.assertAlmostEqual(pred["fake_score"], expected, places=6)
            self.assertEqual(pred["label"], "fake" if expected >= 0.6 else "real")
