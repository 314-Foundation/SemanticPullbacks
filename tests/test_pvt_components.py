import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from timm.models.pvt_v2 import PyramidVisionTransformerV2
from torch.utils.data import DataLoader, TensorDataset

import evaluate_pvt_components as pvt
from lib.dataset import wrap_imagenet_model
from lib.evaluator import default_explainers
from lib.surrogates import SurrogateGELU, SurrogateLayerNorm, SurrogatePVTAttention


class PVTComponentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = wrap_imagenet_model(
            PyramidVisionTransformerV2(
                depths=(1, 1, 1, 1),
                embed_dims=(4, 8, 16, 32),
                num_classes=1000,
            )
        ).eval()

    def test_isolated_backward(self):
        x = torch.randn(2, 3, 64, 64)
        y = torch.tensor([0, 1])
        fn, kwargs = default_explainers(["Gradient"])["Gradient"]
        original = self.model(x).detach()
        gradient = fn(self.model, x.numpy(), y.numpy(), device="cpu", **kwargs)
        pvt.prepare_model(self.model)
        expected = {
            "PB-All": {SurrogateGELU, SurrogateLayerNorm, SurrogatePVTAttention},
            "PB-GELU": {SurrogateGELU},
            "PB-LayerNorm": {SurrogateLayerNorm},
            "PB-Attention": {SurrogatePVTAttention},
            "Gradient": set(),
        }
        for name, enabled in expected.items():
            with self.subTest(name=name):
                pvt.select_components(self.model, name)
                torch.testing.assert_close(
                    self.model(x), original, atol=1e-5, rtol=1e-5
                )
                attr = fn(self.model, x.numpy(), y.numpy(), device="cpu", **kwargs)
                for module in self.model.modules():
                    if isinstance(module, pvt.SurrogateModule):
                        self.assertEqual(
                            module.standard_backward, type(module) not in enabled
                        )
                if enabled:
                    self.assertFalse(np.allclose(attr, gradient))
                else:
                    np.testing.assert_allclose(attr, gradient, atol=1e-6, rtol=1e-4)

    def test_paired_evaluation(self):
        dataset = TensorDataset(torch.randn(2, 3, 224, 224), torch.arange(2))
        dataset.targets = dataset.tensors[1]
        setup = ("cpu", DataLoader(dataset, batch_size=2), self.model)
        with (
            TemporaryDirectory() as tmp,
            patch.object(pvt, "setup_notebook", return_value=setup),
        ):
            args = Namespace(
                batch_size=2,
                n_batches=1,
                seed=314,
                dataset="imagenet",
                test_mode=True,
                output_file=str(Path(tmp) / "scores"),
            )
            pvt.main(args)
            scores = pd.read_pickle(Path(tmp) / "scores.pkl")
            self.assertEqual(list(scores.index), list(pvt.CONFIGS))
            self.assertEqual(
                set(scores.columns),
                {"faithfulness_correlation", "random_logit", "focus"},
            )
            paired = pd.read_csv(Path(tmp) / "scores_paired_explainers.csv")
            self.assertEqual(len(paired), 12)
            self.assertTrue((paired.paired_count == 2).all())
