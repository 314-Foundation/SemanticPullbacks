"""Evaluate a selected PVT pullback ascent variant on a saved Imagenette epsilon sweep."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import evaluate_counterfactuals as cf
from evaluate_pvt_components import select_components
from lib.results import _bootstrap_mean_ci

SOURCE = "pvt_v2_b1"
OUTPUT_NAMES = {
    "PA-LayerNorm+Attention": "ln_attention",
    "PA-LayerNorm": "layernorm",
    "PA-Attention": "attention",
}
ROOT = Path("results/rebuttal/split_1000")
REFERENCE = ROOT / "counterfactuals_eps_imagenette_10_20_40_80_120_160.pkl"
RADII = [10, 20, 40, 80, 120, 160]
BATCH = 20


def load_reference(path):
    data = pd.read_pickle(path)
    if (data.attrs.get("dataset") != "imagenette" or data.attrs.get("seed") != 314
            or data.attrs.get("models") != cf.DEFAULT_MODELS):
        raise ValueError("Expected the original three-model Imagenette run, seed 314")
    expected = pd.MultiIndex.from_product(
        [range(1000), cf.DEFAULT_MODELS, cf.METHODS, RADII],
        names=["sample", "source", "method", "eps"],
    )
    keys = data.set_index(expected.names).index
    if not keys.is_unique or not keys.sort_values().equals(expected.sort_values()):
        raise ValueError("Expected the complete 1000-image, six-radius sweep")
    if not ((data.steps == 10) & (data.alpha == np.minimum(20, data.eps))).all():
        raise ValueError("Incompatible step count or alpha")
    samples = data.groupby("sample")[["label", "target"]]
    preds = data.groupby(["sample", "source"]).prediction
    if (samples.nunique(dropna=False).ne(1).any().any()
            or preds.nunique(dropna=False).ne(1).any()
            or not data.target.isin(range(10)).all()
            or (data.target == data.label).any() or (data.target == data.prediction).any()):
        raise ValueError("Inconsistent labels, targets or clean predictions")
    return data[data.source == SOURCE].copy(), samples.first().join(preds.first().unstack())


def evaluate(models, images, labels, ref, method):
    if not np.array_equal(labels.cpu().numpy(), ref.label.values):
        raise ValueError(f"Image label mismatch at batch starting with {ref.index[0]}")
    with torch.no_grad():
        clean = {name: model(images) for name, model in models.items()}
        for name, logits in clean.items():
            if not np.array_equal(logits.argmax(1).cpu().numpy(), ref[name].values):
                raise ValueError(f"Clean prediction mismatch for {name} at sample batch {ref.index[0]}")
    targets = torch.tensor(ref.target.to_numpy(), device=images.device, dtype=torch.long)
    model = models[SOURCE]
    select_components(model, method)
    _, options, _, _ = cf.get_default_kwargs()
    options.update(steps=10, eps=None, clip_margin=None)
    frames = []
    previous_alpha = None
    for radius in RADII:
        alpha = min(20, radius)
        if alpha != previous_alpha:
            # GradientAscentDiff preserves the selected backward rules across all steps.
            options["alpha"] = alpha
            direction = cf.GradientAscentDiff(model, **options).attribute(images, targets).detach()
            previous_alpha = alpha
        changed = cf.at_radius(images, direction, radius)
        metrics = cf.score(models, SOURCE, images, changed, targets, clean)
        frames.append(pd.DataFrame(dict(
            source=SOURCE, method=method, steps=10, alpha=alpha, eps=radius,
            sample=ref.index.to_numpy(), label=ref.label.values, target=ref.target.values,
            prediction=ref[SOURCE].values, **metrics,
        )))
    return pd.concat(frames, ignore_index=True)


def summarize(base, results, method):
    rng = np.random.default_rng(314)
    rows = []
    combined = pd.concat([base, results], ignore_index=True)
    combined["all_success"] = combined.success * (combined.transfer_mean == 1)
    metrics = ["success", "l2", "logit_gain", "transfer_resnet50", "transfer_vgg11_bn",
               "transfer_mean", "all_success", "gain_resnet50", "gain_vgg11_bn", "gain_mean"]
    for radius, group in combined.groupby("eps"):
        for metric in metrics:
            paired = group.pivot(index="sample", columns="method", values=metric)
            if not np.isfinite(paired.values).all():
                raise ValueError(f"Incomplete pairs for {metric} at epsilon {radius}")
            for other in cf.METHODS:
                delta = (paired[method] - paired[other]).to_numpy(dtype=float)
                low, high = _bootstrap_mean_ci(delta, rng)
                rows.append(dict(eps=radius, metric=metric, reference=other, n=len(delta),
                                 reference_mean=paired[other].mean(), variant_mean=paired[method].mean(),
                                 variant_minus_reference=delta.mean(), ci95_low=low, ci95_high=high))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--method", choices=OUTPUT_NAMES, default="PA-LayerNorm+Attention")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / f"counterfactuals_pvt_{OUTPUT_NAMES[args.method]}.pkl"
    summary = output.with_name(output.stem + "_summary.csv")
    if output.suffix != ".pkl" or output.exists() or summary.exists():
        raise ValueError("Choose an unused .pkl output path")
    base, ref = load_reference(args.reference)
    cf.seed_everything(314)
    device = cf.setup_device()
    dataset = cf.get_imagenette(imagenette_labels=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH, shuffle=True,
                                         generator=torch.Generator().manual_seed(314))
    if len(dataset) < len(ref):
        raise ValueError("Missing validation examples")
    models = {}
    temperatures = cf.get_default_kwargs()[0]
    for name in cf.DEFAULT_MODELS:
        model = cf.setup_model(device, model_name=name, model_source=cf.BACKBONES[name],
                               imagenette_head=True)
        cf.soften_module_inplace_(model, temperatures=temperatures, standard_backward=True)
        models[name] = model
    frames = []
    for i, (x, y) in enumerate(islice(loader, len(ref) // BATCH)):
        batch = ref.iloc[i * BATCH:(i + 1) * BATCH]
        frames.append(evaluate(models, x.to(device), y.to(device), batch, args.method))
        results = pd.concat(frames, ignore_index=True)
        results.attrs.update(seed=314, dataset="imagenette", models=cf.DEFAULT_MODELS,
                             eps=RADII, num_classes=10, reference=str(args.reference))
        cf.save_checkpoint(results, output)
        print(f"Saved {(i + 1) * BATCH}/{len(ref)} images to {output}", flush=True)
    summarize(base, results, args.method).to_csv(summary, index=False)
    print(f"Saved paired comparisons to {summary}")


if __name__ == "__main__":
    main()
