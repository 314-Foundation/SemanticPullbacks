"""Paired targeted counterfactual evaluation on ImageNet classifiers."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate_ablations import seed_everything
from lib.checkpoint import save_checkpoint
from lib.defaults import get_default_kwargs
from lib.pga import PGA
from lib.results import _bootstrap_mean_ci
from lib.setup import setup_dataloader, setup_device, setup_model
from lib.surrogates import set_module_standard_backward_, soften_module_inplace_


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
    """Use one target per image across all sources, methods and steps."""
    weights = torch.ones(next(iter(clean_logits.values())).shape, device="cpu")
    weights.scatter_(1, labels.cpu()[:, None], 0)
    for logits in clean_logits.values():
        weights.scatter_(1, logits.argmax(1, keepdim=True).cpu(), 0)
    return (
        torch.multinomial(weights, 1, generator=generator).flatten().to(labels.device)
    )


def generate(model, images, targets, steps, alpha, eps):
    """Collect clipped snapshots without clipping the ongoing ascent trajectory."""
    _, options, _, _ = get_default_kwargs()
    options.update(steps=max(steps), alpha=alpha, eps=eps, pnorm=2, clip_margin=None)
    attack = PGA(model, **options)
    attack.set_mode_targeted_by_label(quiet=True)
    snapshots = {}
    try:
        for method in METHODS:
            set_module_standard_backward_(
                model, standard_backward=method == "GradientAscent"
            )

            def collect(k, current):
                if k in steps:
                    snapshots.setdefault(k, {})[method] = current.clamp(-1, 1)

            # PGA projects every step around the original image, not the last iterate.
            attack(images, targets, on_step=collect)
    finally:
        set_module_standard_backward_(model, standard_backward=True)
    return snapshots


def l2(delta):
    return delta.flatten(1).norm(dim=1)


@torch.no_grad()
def score(models, source, images, cf, targets, original):
    logits = models[source](cf)
    scores = {
        "success": logits.argmax(1).eq(targets).float(),
        "logit_gain": (logits - original).gather(1, targets[:, None]).flatten(),
        "l2": l2(cf - images),
    }
    transfers = []
    for name, model in models.items():
        if name != source:
            success = model(cf).argmax(1).eq(targets).float()
            scores[f"transfer_{name}"] = success
            transfers.append(success)
    if transfers:
        scores["transfer_mean"] = torch.stack(transfers).mean(0)
    return {key: value.cpu().numpy() for key, value in scores.items()}


def evaluate_batch(models, images, labels, steps, alpha, eps, generator, offset):
    with torch.no_grad():
        clean = {name: model(images) for name, model in models.items()}
    targets = sample_targets(labels, clean, generator)
    frames = []
    for source, model in models.items():
        snapshots = generate(model, images, targets, steps, alpha, eps)
        for k, candidates in snapshots.items():
            for method, cf in candidates.items():
                metrics = score(models, source, images, cf, targets, clean[source])
                frames.append(
                    pd.DataFrame(
                        {
                            "source": source,
                            "method": method,
                            "steps": k,
                            "alpha": alpha,
                            "eps": eps,
                            "sample": np.arange(offset, offset + len(images)),
                            "label": labels.cpu().numpy(),
                            "target": targets.cpu().numpy(),
                            "prediction": clean[source].argmax(1).cpu().numpy(),
                            **metrics,
                        }
                    )
                )
        del snapshots
    return pd.concat(frames, ignore_index=True)


def summarize(df, seed):
    """Paired bootstrap over images. Positive differences mean PA exceeds GA."""
    rng = np.random.default_rng(seed)
    rows = []
    for (source, eps, alpha, k), group in df.groupby(
        ["source", "eps", "alpha", "steps"]
    ):
        for metric in group.columns:
            if metric not in (
                "success",
                "logit_gain",
                "l2",
            ) and not metric.startswith("transfer_"):
                continue
            if metric == f"transfer_{source}":
                continue
            pair = group.pivot(index="sample", columns="method", values=metric)
            ga, pa = (pair[name].to_numpy(dtype=float) for name in METHODS)
            if not np.isfinite(pair.to_numpy()).all():
                raise ValueError(
                    f"Incomplete or non-finite scores for {source}, eps={eps}, K={k}, {metric}"
                )
            delta = pa - ga
            low, high = _bootstrap_mean_ci(delta, rng)
            rows.append(
                dict(
                    source=source,
                    eps=eps,
                    alpha=alpha,
                    steps=k,
                    metric=metric,
                    n=len(delta),
                    ga_mean=ga.mean(),
                    pa_mean=pa.mean(),
                    pa_minus_ga=delta.mean(),
                    ci95_low=low,
                    ci95_high=high,
                )
            )
    return pd.DataFrame(rows)


def main(args):
    if min(args.batch_size, args.n_batches, *args.steps) < 1 or args.alpha <= 0:
        raise ValueError("Batch size, batch count, steps and alpha must be positive.")
    if not np.isfinite(args.eps) or args.eps < 0:
        raise ValueError("eps must be finite and non-negative.")
    seed_everything(args.seed)
    device = setup_device()
    print(f"Device: {device}", flush=True)
    generator = torch.Generator().manual_seed(args.seed)
    loader = setup_dataloader(
        dataset=args.dataset, batch_size=args.batch_size, seed=args.seed
    )
    if args.n_batches > len(loader):
        raise ValueError("Dataset has fewer batches than requested.")
    models = {}
    temperatures, _, _, _ = get_default_kwargs()
    for name in args.models:
        model = setup_model(device, model_name=name, model_source=BACKBONES[name])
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
        results.attrs.update(seed=args.seed, dataset=args.dataset, models=args.models)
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
        "--dataset", choices=["imagenet", "imagenette"], default="imagenet"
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
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--alpha", type=float, default=20)
    parser.add_argument("--seed", type=int, default=314)
    parser.add_argument(
        "--eps",
        "--epsilon",
        type=float,
        default=20,
        help="L2 radius around each original image in [-1, 1] space.",
    )
    main(parser.parse_args())
