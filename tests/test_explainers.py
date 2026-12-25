import unittest

import numpy as np
import torch
from torch import nn

from lib.baseline_explainers import upsample_rise_masks
from lib.evaluator import QuantusEvaluator, default_explainers
from lib.surrogates import soften_module_inplace_


class ExplainerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(4, 5, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(5, 2),
        ).eval()
        self.x = torch.randn(2, 3, 9, 11)
        self.y = torch.tensor([0, 1])
        self.methods = default_explainers(["GradCAM", "GuidedBackprop", "Occlusion", "RISE"])

    def explain(self, name, **options):
        fn, defaults = self.methods[name]
        return fn(self.model, self.x, self.y, **{**defaults, **options})

    def test_matches_captum(self):
        for name, options in [
            ("GradCAM", dict(relu_attributions=False)),
            ("GradCAM", dict(attribute_to_layer_input=True)),
            ("GuidedBackprop", {}),
            ("Occlusion", dict(window=(4, 4), stride=(3, 3), batch_size=6)),
            ("Occlusion", dict(use_softmax=True, baseline=-1.0)),
        ]:
            with self.subTest(name=name, options=options):
                actual = self.explain(name, **options)
                reference = self.explain(name, backend="captum", **options)
                self.assertGreater(np.abs(reference).max(), 0)
                np.testing.assert_allclose(actual, reference, atol=1e-7, rtol=1e-5)

    def test_inplace_relu_and_cleanup(self):
        expected = self.explain("GradCAM", relu_attributions=False)
        guided = self.explain("GuidedBackprop")
        self.model[4].inplace = True
        np.testing.assert_allclose(self.explain("GradCAM", relu_attributions=False), expected)
        np.testing.assert_allclose(self.explain("GuidedBackprop"), guided)
        self.assertNotIn("forward", vars(self.model[4]))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_surrogate_modes(self):
        expected = self.explain("GradCAM", layer="0", relu_attributions=False)
        soften_module_inplace_(self.model, standard_backward=False)
        actual = self.explain("GradCAM", layer="0", relu_attributions=False)
        np.testing.assert_allclose(actual, expected)
        self.assertFalse(self.model[1].standard_backward)
        with self.assertRaises(ValueError):
            self.explain("GradCAM", layer="7")
        self.assertFalse(self.model[4].standard_backward)
        self.assertFalse(self.model[7]._forward_hooks)

    def test_rise_crops(self):
        grids = torch.rand(2, 1, 3, 3)
        dy, dx = torch.tensor([0, 2]), torch.tensor([3, 1])
        masks = upsample_rise_masks(grids, dy, dx, (9, 11))
        up = nn.functional.interpolate(
            grids, size=(12, 16), mode="bilinear", align_corners=False
        )
        torch.testing.assert_close(masks[0], up[0, :, :9, 3:14])
        torch.testing.assert_close(masks[1], up[1, :, 2:11, 1:12])

    def test_requires_relu(self):
        self.model[1] = self.model[4] = nn.GELU()
        with self.assertRaisesRegex(ValueError, "ReLU"):
            self.explain("GuidedBackprop")

    def test_rise(self):
        opts = dict(n_masks=17, s=3)
        first = self.explain("RISE", batch_size=4, **opts)
        np.testing.assert_allclose(first, self.explain("RISE", **opts), atol=1e-6)
        probs = self.model(self.x).softmax(1)[torch.arange(2), self.y].detach().numpy()
        expected = np.broadcast_to(probs[:, None, None, None], first.shape)
        np.testing.assert_allclose(self.explain("RISE", p1=1, **opts), expected, atol=1e-6)

    def test_evaluator(self):
        self.methods["RISE"][1]["n_masks"] = 8
        ev = QuantusEvaluator(self.model, {}, self.methods, device="cpu")
        ev.precompute_attributions(self.x, self.y)
        for name, values in ev.attributions.items():
            channels = 3 if name == "GuidedBackprop" else 1
            self.assertEqual(values.shape, (2, channels, 9, 11))
            self.assertTrue(np.isfinite(values).all())
