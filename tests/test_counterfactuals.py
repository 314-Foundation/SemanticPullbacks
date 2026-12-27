import unittest

import numpy as np
import torch
from torch import nn

import evaluate_counterfactuals as cf
from lib.dataset import IMAGENETTE_TO_IMAGENET, ImagenetToImagenetteHead, wrap_imagenet_model
from lib.surrogates import soften_module_inplace_


class CounterfactualTests(unittest.TestCase):
    def test_head(self):
        backbone = nn.Sequential(nn.Flatten(), nn.Linear(12, 1000))
        full = wrap_imagenet_model(backbone)
        small = wrap_imagenet_model(backbone, imagenette_head=True)
        self.assertIsInstance(small[-1], ImagenetToImagenetteHead)
        images = torch.randn(2, 3, 2, 2)
        self.assertEqual(full(images).shape, (2, 1000))
        torch.testing.assert_close(small(images), full(images)[:, IMAGENETTE_TO_IMAGENET])

    def test_targets(self):
        labels = torch.arange(10).repeat(20)
        logits = {}
        for pred in (1, 3, 8):
            logits[pred] = torch.zeros(len(labels), 10)
            logits[pred][:, pred] = 1
        targets = cf.sample_targets(labels, logits, torch.Generator().manual_seed(7))
        self.assertEqual(set(targets.tolist()), set(range(10)) - {1, 3, 8})
        self.assertTrue((targets != labels).all())
        with self.assertRaises(ValueError):
            cf.sample_targets(labels, {"a": torch.zeros(len(labels), 1000)}, torch.Generator())

    def test_clipped_radius(self):
        x = torch.tensor([[[[0.95, 0.]]], [[[-0.8, 0.]]]])
        direction = torch.tensor([[[[1., 0.25]]], [[[-1., -0.5]]]])
        y = cf.at_radius(x, direction, 0.7)
        self.assertTrue((y.abs() <= 1).all())
        torch.testing.assert_close(cf.l2(y - x), torch.full((2,), 0.7))
        with self.assertRaises(ValueError):
            cf.at_radius(x, direction, 3)

    def test_paired_transfer(self):
        torch.manual_seed(7)
        models = {}
        for name in ("a", "b", "c"):
            model = nn.Sequential(
                nn.Conv2d(3, 4, 1), nn.ReLU(), nn.Flatten(), nn.Linear(256, 10)
            ).eval()
            soften_module_inplace_(model, standard_backward=True)
            models[name] = model
        df = cf.evaluate_batch(
            models, torch.rand(3, 3, 8, 8) * 2 - 1, torch.tensor([1, 2, 3]),
            3, 1, [0.1, 3], torch.Generator().manual_seed(7), 3,
        )
        self.assertTrue(all(m[1].standard_backward for m in models.values()))
        self.assertEqual(len(df), 36)
        np.testing.assert_allclose(df.alpha, np.minimum(1, df.eps))
        self.assertTrue((df.groupby("sample").target.nunique() == 1).all())
        self.assertTrue((df.target != df.label).all() and (df.target != df.prediction).all())
        np.testing.assert_allclose(df.l2, df.eps, atol=1e-5)
        np.testing.assert_allclose(
            df.transfer_mean, df[["transfer_a", "transfer_b", "transfer_c"]].mean(axis=1)
        )
        summary = cf.summarize(df, 314)
        self.assertTrue((summary.n == 3).all())
        self.assertEqual(set(summary.eps), {0.1, 3})
