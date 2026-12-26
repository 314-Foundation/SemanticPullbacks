import unittest

import numpy as np
import torch
from torch import nn

import evaluate_counterfactuals as cf
from lib.defaults import get_default_kwargs
from lib.evaluator import default_explainers
from lib.surrogates import soften_module_inplace_


class CounterfactualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.models = {}
        for name in ("a", "b", "c"):
            model = nn.Sequential(
                nn.Conv2d(3, 4, 1), nn.ReLU(), nn.Flatten(), nn.Linear(256, 8)
            ).eval()
            soften_module_inplace_(model, standard_backward=True)
            self.models[name] = model
        self.x = torch.rand(3, 3, 8, 8) * 2 - 1
        self.y = torch.tensor([1, 2, 3])

    def test_snapshots_match_existing_explainers(self):
        model = self.models["a"]
        snapshots = cf.generate(model, self.x, self.y, [1, 5, 10], 2, eps=3)
        self.assertTrue(model[1].standard_backward)
        self.assertEqual(list(snapshots), [1, 5, 10])
        for k, pair in snapshots.items():
            options = {**get_default_kwargs()[1], "steps": k, "alpha": 2, "eps": 3}
            for name, (fn, kw) in default_explainers(cf.METHODS, options).items():
                delta = fn(model, self.x, self.y, device="cpu", **kw)
                expected = (self.x + torch.from_numpy(delta)).clamp(-1, 1)
                torch.testing.assert_close(pair[name], expected)
                self.assertTrue((cf.l2(pair[name] - self.x) <= 3.00001).all())

    def test_paired_transfer(self):
        df = cf.evaluate_batch(
            self.models,
            self.x,
            self.y,
            [1, 2],
            1,
            1.5,
            torch.Generator().manual_seed(7),
            3,
        )
        self.assertEqual(len(df), 3 * 3 * 2 * 2)
        self.assertTrue((df.groupby("sample").target.nunique() == 1).all())
        self.assertTrue((df.target != df.label).all())
        self.assertTrue((df.target != df.prediction).all())
        self.assertTrue((df.eps == 1.5).all())
        self.assertTrue((df.l2 <= df.eps + 1e-5).all())
        np.testing.assert_allclose(
            df.transfer_mean,
            df[["transfer_a", "transfer_b", "transfer_c"]].mean(axis=1),
        )
        summary = cf.summarize(df, 314)
        self.assertTrue((summary.n == 3).all())
        self.assertEqual(len(summary), 3 * 2 * 6)

    def test_zero_budget(self):
        pair = cf.generate(self.models["a"], self.x, self.y, [3], alpha=2, eps=0)[3]
        for result in pair.values():
            torch.testing.assert_close(result, self.x)

    def test_targeted_metrics(self):
        model = nn.Sequential(nn.Flatten(), nn.Linear(2, 2, bias=False))
        with torch.no_grad():
            model[1].weight.copy_(torch.eye(2))
        x = torch.tensor([[[[1.0, 0.0]]]])
        scores = cf.score(
            {"a": model, "b": model}, "a", x, 1 - x, torch.tensor([1]), model(x)
        )
        for key in ["success", "logit_gain", "transfer_b", "transfer_mean"]:
            self.assertEqual(scores[key].item(), 1.0)
        np.testing.assert_allclose(scores["l2"], np.sqrt(2))
