import unittest

import numpy as np
import torch
from torch import nn

import evaluate_counterfactuals as cf
from lib.surrogates import soften_module_inplace_


class CounterfactualTests(unittest.TestCase):
    def setUp(self):
        # Along x: class 0, then class 1, then target 2 above 0.6.
        self.model = nn.Sequential(nn.Flatten(), nn.Linear(1, 3)).eval()
        with torch.no_grad():
            self.model[1].weight.copy_(torch.tensor([[-1.0], [0.0], [1.0]]))
            self.model[1].bias.copy_(torch.tensor([0.1, 0.0, -0.6]))
        self.x = torch.tensor([0.0, 0.4, -0.9]).view(-1, 1, 1, 1)
        self.y = torch.tensor([2, 2, 2])

    def test_targeted_first_hit_and_timeout(self):
        for method in cf.METHODS:
            hit, steps, success = cf.ascend(self.model, method, self.x, self.y, 0.25, 4)
            self.assertEqual(steps.tolist(), [3, 1, 4])
            self.assertEqual(success.tolist(), [True, True, False])
            torch.testing.assert_close(hit.flatten(), torch.tensor([0.75, 0.65, 0.1]))

    def test_continuation_interpolates_and_respects_cap(self):
        first = cf.ascend(self.model, cf.METHODS[0], self.x, self.y, 0.25, 4)
        match, steps, ok = cf.ascend(
            self.model,
            cf.METHODS[0],
            self.x,
            self.y,
            0.25,
            4,
            resume=first,
            radius=torch.tensor([0.89, 0.25, 1.3]),
        )
        torch.testing.assert_close(match.flatten(), torch.tensor([0.89, 0.65, 0.1]))
        self.assertEqual(steps.tolist(), [4, 1, 4])
        self.assertEqual(ok.tolist(), [True, True, False])
        torch.testing.assert_close(first[0].flatten(), torch.tensor([0.75, 0.65, 0.1]))

    def test_transfer_requires_same_target(self):
        models = {"a": self.model, "b": self.model}
        clean = {m: model(self.x) for m, model in models.items()}
        scores = cf.score(
            models, "a", self.x, torch.full_like(self.x, 0.5), self.y, clean
        )
        np.testing.assert_array_equal(scores["transfer_b"], [0, 0, 0])
        np.testing.assert_allclose(scores["gain_mean"], [0.5, 0.1, 1.4], atol=1e-6)

    def test_paired_transfer(self):
        torch.manual_seed(7)
        models = {}
        for name in ("a", "b", "c"):
            model = nn.Sequential(
                nn.Conv2d(3, 4, 1), nn.ReLU(), nn.Flatten(), nn.Linear(256, 8)
            ).eval()
            soften_module_inplace_(model, standard_backward=True)
            models[name] = model
        df = cf.evaluate_batch(
            models,
            torch.rand(3, 3, 8, 8) * 2 - 1,
            torch.tensor([1, 2, 3]),
            10,
            1,
            torch.Generator().manual_seed(7),
            3,
        )
        self.assertTrue(all(m[1].standard_backward for m in models.values()))
        self.assertEqual(len(df), 18)
        self.assertTrue((df.groupby("sample").target.nunique() == 1).all())
        self.assertTrue(
            (df.target != df.label).all() and (df.target != df.prediction).all()
        )
        paired = df[df.matched]
        self.assertGreater(len(paired), 0)
        np.testing.assert_allclose(paired.matched_l2, paired.budget, atol=1e-5)
        np.testing.assert_allclose(
            paired.transfer_mean,
            paired[["transfer_a", "transfer_b", "transfer_c"]].mean(axis=1),
        )
        summary = cf.summarize(df, 314)
        self.assertTrue((summary[summary.stage == "all"].n == 3).all())

    def test_no_hits(self):
        df = cf.evaluate_batch(
            {"a": self.model},
            self.x[:1],
            torch.tensor([1]),
            1,
            0.25,
            torch.Generator(),
            0,
        )
        summary = cf.summarize(df, 314)
        self.assertEqual(summary.iloc[0].ga_mean, 0)
        self.assertTrue((summary[summary.stage != "all"].n == 0).all())
