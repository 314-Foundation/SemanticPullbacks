"""Paired targeted Imagenette counterfactuals at fixed L2 radii."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate_ablations import seed_everything
from lib.checkpoint import save_checkpoint
from lib.attributions import GradientAscentDiff, PullbackAscentDiff
from lib.dataset import get_imagenette
from lib.defaults import get_default_kwargs
from lib.results import _bootstrap_mean_ci
from lib.setup import setup_device, setup_model
from lib.surrogates import soften_module_inplace_


DEFAULT_MODELS = ["resnet50", "vgg11_bn", "pvt_v2_b1"]
BACKBONES = {
    "mobilenet_v3_small": "torchvision",
    "pvt_v2_b0": "timm",
    "resnet18": "torchvision",
    "resnet50": "torchvision",
    "vgg11_bn": "torchvision",
    "pvt_v2_b1": "timm",
}
METHODS = ("GradientAscent", "PullbackAscent")


def sample_targets(labels, clean_logits, generator):
    """Sample a shared target in 0..9 excluding truth and all clean predictions."""
    excluded = [labels.cpu()]
    for logits in clean_logits.values():
        if logits.shape != (len(labels), 10):
            raise ValueError("Expected the ten-class Imagenette head")
        excluded.append(logits.argmax(1).cpu())
    targets = []
    for row in torch.stack(excluded, dim=1).tolist():
        choices = sorted(set(range(10)).difference(row))
        if not choices:
            raise ValueError("No eligible target left")
        targets.append(choices[torch.randint(len(choices), (), generator=generator).item()])
    return torch.tensor(targets, device=labels.device)


def l2(delta):
    return delta.flatten(1).norm(dim=1)


@torch.no_grad()
def at_radius(images, direction, eps):
    """Solve ||clip(x + scale * d) - x|| = eps separately for each image."""
    norm = l2(direction)
    if not torch.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("Cannot rescale a zero or non-finite ascent direction")
    unit = direction / norm[:, None, None, None]

    def candidate(scale):
        return (images + scale[:, None, None, None] * unit).clamp(-1, 1)

    goal = torch.full_like(norm, eps)
    lo = torch.zeros_like(norm)
    hi = goal.clone()
    for _ in range(24):
        below = l2(candidate(hi) - images) < goal
        if not below.any():
            break
        hi = torch.where(below, 2 * hi, hi)
    else:
        raise ValueError(f"Unreachable L2 radius {eps} after clipping")
    for _ in range(24):
        mid = (lo + hi) / 2
        below = l2(candidate(mid) - images) < goal
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    result = candidate(hi)
    torch.testing.assert_close(l2(result - images), goal, rtol=1e-5, atol=1e-4)
    return result


@torch.no_grad()
def score(models, source, images, cf, targets, clean):
    scores = {"l2": l2(cf - images)}
    transfers, gains = [], []
    for name, model in models.items():
        logits = model(cf)
        success = logits.argmax(1).eq(targets).float()
        gain = (logits - clean[name]).gather(1, targets[:, None]).flatten()
        if name == source:
            scores.update(success=success, logit_gain=gain)
        else:
            scores[f"transfer_{name}"] = success
            scores[f"gain_{name}"] = gain
            transfers.append(success)
            gains.append(gain)
    if transfers:
        scores["transfer_mean"] = torch.stack(transfers).mean(0)
        scores["gain_mean"] = torch.stack(gains).mean(0)
    return {key: value.cpu().numpy() for key, value in scores.items()}


def evaluate_batch(models, images, labels, steps, alpha, eps, generator, offset):
    with torch.no_grad():
        clean = {name: model(images) for name, model in models.items()}
    targets = sample_targets(labels, clean, generator)
    _, options, _, _ = get_default_kwargs()
    # Same unconstrained K-step ascent as the visual comparison notebook.
    options.update(steps=steps, eps=None, clip_margin=None)
    frames = []
    for source, model in models.items():
        for method, explainer in zip(METHODS, (GradientAscentDiff, PullbackAscentDiff)):
            # Reuse the ascent direction for all radii sharing a step size.
            previous_alpha = None
            for radius in sorted(eps):
                step_size = min(alpha, radius)
                if step_size != previous_alpha:
                    options["alpha"] = step_size
                    attack = explainer(model, **options)
                    direction = attack.attribute(images, targets).detach()
                    previous_alpha = step_size
                cf = at_radius(images, direction, radius)
                metrics = score(models, source, images, cf, targets, clean)
                frames.append(pd.DataFrame({
                    "source": source, "method": method, "steps": steps,
                    "alpha": step_size, "eps": radius,
                    "sample": np.arange(offset, offset + len(images)),
                    "label": labels.cpu().numpy(), "target": targets.cpu().numpy(),
                    "prediction": clean[source].argmax(1).cpu().numpy(),
                    **metrics,
                }))
    return pd.concat(frames, ignore_index=True)


def summarize(df, seed):
    """Paired differences on all samples, including unsuccessful source predictions."""
    rng = np.random.default_rng(seed)
    rows = []
    keys = ["source", "alpha", "steps", "eps"]
    for values, group in df.groupby(keys):
        source = values[0]
        metrics = ["success", "l2", "logit_gain"]
        others = [name for name in df.source.unique() if name != source]
        if others:
            metrics += [f"{kind}_{name}" for kind in ("transfer", "gain")
                        for name in [*others, "mean"]]
        for metric in metrics:
            pair = group.pivot(index="sample", columns="method", values=metric)
            ga, pa = (pair[m].to_numpy(dtype=float) for m in METHODS)
            delta = pa - ga
            if not np.isfinite(delta).all():
                raise ValueError(f"Incomplete {values} {metric} pairs")
            low, high = _bootstrap_mean_ci(delta, rng)
            rows.append(dict(
                **dict(zip(keys, values)), metric=metric, n=len(delta),
                ga_mean=ga.mean(), pa_mean=pa.mean(), pa_minus_ga=delta.mean(),
                ci95_low=low, ci95_high=high,
            ))
    return pd.DataFrame(rows)


def main(args):
    if (
        min(args.batch_size, args.n_batches, args.steps) < 1
        or not np.isfinite(args.alpha)
        or args.alpha <= 0
    ):
        raise ValueError("Batch size, batch count, steps and alpha must be positive.")
    if len(set(args.eps)) != len(args.eps) or any(
        not np.isfinite(e) or e <= 0 for e in args.eps
    ):
        raise ValueError("Provide unique positive finite L2 radii.")
    seed_everything(args.seed)
    device = setup_device()
    print(f"Device: {device}", flush=True)
    generator = torch.Generator().manual_seed(args.seed)
    try:
        dataset = get_imagenette(imagenette_labels=True)
    except RuntimeError:
        dataset = get_imagenette(download=True, imagenette_labels=True)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    if args.n_batches > len(loader):
        raise ValueError("Dataset has fewer batches than requested.")
    models = {}
    temperatures, _, _, _ = get_default_kwargs()
    for name in args.models:
        model = setup_model(
            device, model_name=name, model_source=BACKBONES[name], imagenette_head=True
        )
        soften_module_inplace_(model, temperatures=temperatures, standard_backward=True)
        models[name] = model

    path = Path(args.output_file + ".pkl")
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    offset = 0
    for i, (images, labels) in enumerate(islice(loader, args.n_batches), 1):
        batch = evaluate_batch(
            models,
            images.to(device),
            labels.to(device),
            args.steps,
            args.alpha,
            args.eps,
            generator,
            offset,
        )
        frames.append(batch)
        offset += len(images)
        results = pd.concat(frames, ignore_index=True)
        results.attrs.update(seed=args.seed, dataset=args.dataset, models=args.models, eps=args.eps, num_classes=10)
        save_checkpoint(results, path)
        print(
            f"Saved batch {i}/{args.n_batches} ({offset} images) to {path}", flush=True
        )

    summary_path = Path(args.output_file + "_summary.csv")
    summarize(results, args.seed).to_csv(summary_path, index=False)
    print(f"Saved paired comparisons to {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_file", required=True, help="Output prefix without extension"
    )
    parser.add_argument(
        "--dataset", choices=["imagenette"], default="imagenette"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(BACKBONES),
        default=DEFAULT_MODELS,
        help="Each selected model generates and evaluates counterfactuals.",
    )
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--n_batches", type=int, default=50)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--eps", nargs="+", type=float, default=[10, 20, 40, 80, 120, 160])
    parser.add_argument("--alpha", type=float, default=20, help="Step size cap. Each radius uses min(alpha, eps).")
    parser.add_argument("--seed", type=int, default=314)
    main(parser.parse_args())
