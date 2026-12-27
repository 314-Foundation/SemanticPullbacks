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

    def test_gelu_defaults_and_temperature_sweeps(self):
        import evaluate_ablations
        import evaluate_ablations_focus
        from lib.defaults import get_default_kwargs

        temperatures = get_default_kwargs()[0]
        self.assertEqual(temperatures[torch.nn.GELU], 0.5)
        for script in (evaluate_ablations, evaluate_ablations_focus):
            variants = script.build_ablations(self.model, temperatures)
            gelu = [v for v in variants if v.parameter == "tau_gelu"]
            self.assertEqual([v.value for v in gelu], [1.0, 2.0])
            self.assertTrue(all(v.default_value == 0.5 for v in gelu))
        pvt.prepare_model(self.model)
        for module in self.model.modules():
            if isinstance(module, SurrogateGELU):
                self.assertEqual(module.temperature, 0.5)
            if isinstance(module, SurrogatePVTAttention):
                self.assertEqual(module.temperature, 1.0)
        model = torch.nn.Sequential(torch.nn.GELU())
        pvt.soften_module_inplace_(model)
        self.assertEqual(model[0].temperature, 0.5)
        pvt.soften_module_inplace_(model, temperatures={torch.nn.GELU: 1.0})
        self.assertEqual(model[0].temperature, 1.0)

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
            "PB-GELU+LayerNorm": {SurrogateGELU, SurrogateLayerNorm},
            "PB-GELU+Attention": {SurrogateGELU, SurrogatePVTAttention},
            "PB-LayerNorm+Attention": {SurrogateLayerNorm, SurrogatePVTAttention},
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

    def test_ascent_rules_and_full_pullback(self):
        pvt.prepare_model(self.model)
        x = torch.randn(2, 3, 64, 64)
        y = torch.tensor([0, 1])
        adapters = default_explainers(["GradientAscent", "PullbackAscent"])
        ga, options = adapters["GradientAscent"]
        pa, pa_options = adapters["PullbackAscent"]
        reference = pa(self.model, x, y, device="cpu", **pa_options)
        self.assertEqual(len(set(pvt.ASCENT_CONFIGS.values())), 8)
        for name, enabled in pvt.ASCENT_CONFIGS.items():
            pvt.select_components(self.model, name)
            calls = []

            def check_flags(model, inputs):
                calls.append(1)
                for module in model.modules():
                    if isinstance(module, pvt.SurrogateModule):
                        self.assertEqual(module.standard_backward,
                                         pvt.extract_base_class(module) not in enabled)

            with self.model.register_forward_pre_hook(check_flags):
                attr = ga(self.model, x, y, device="cpu", **options)
            self.assertEqual(len(calls), options["steps"])
            if name == "PA-All":
                np.testing.assert_allclose(attr, reference, atol=1e-5, rtol=1e-5)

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
                ascent=False,
                add_pairs=None,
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

            args.add_pairs = Path(tmp) / "scores.pkl"
            with self.assertRaisesRegex(ValueError, "separate output"):
                pvt.main(args)
            args.output_file = str(Path(tmp) / "extended")
            with patch.object(pvt, "select_components", wraps=pvt.select_components) as select:
                pvt.main(args)
            self.assertEqual([call.args[1] for call in select.call_args_list], list(pvt.PAIR_CONFIGS))
            extended = pd.read_pickle(Path(tmp) / "extended.pkl")
            self.assertEqual(list(extended.index), list(pvt.ALL_CONFIGS))
            pd.testing.assert_frame_equal(extended.loc[scores.index], scores)
            paired = pd.read_csv(Path(tmp) / "extended_paired_explainers.csv")
            self.assertEqual(len(paired), 21)
            self.assertTrue((paired.paired_count == 2).all())

            args.add_pairs = None
            args.ascent = True
            args.output_file = str(Path(tmp) / "ascent")
            pvt.main(args)
            ascent = pd.read_pickle(Path(tmp) / "ascent.pkl")
            self.assertEqual(list(ascent.index), list(pvt.ASCENT_CONFIGS))
            paired = pd.read_csv(Path(tmp) / "ascent_paired_explainers.csv")
            self.assertEqual(len(paired), 21)
            self.assertEqual(set(paired.gradient_explainer), {"GradientAscent"})
            self.assertTrue((paired.paired_count == 2).all())
