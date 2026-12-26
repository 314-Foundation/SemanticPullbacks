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


def l2(delta):
    return delta.flatten(1).norm(dim=1)


def interpolate_radius(start, end, clean, radius):
    """Intersect the clipped step segment with the desired L2 sphere."""
    # start is inside, end is on or outside. Solve in float32 even on MPS.
    d = (end - start).flatten(1)
    v = (start - clean).flatten(1)
    a = d.square().sum(1)
    b = (v * d).sum(1)
    c = v.square().sum(1) - radius.square()
    t = ((b.square() - a * c).clamp_min(0).sqrt() - b) / a.clamp_min(1e-20)
    return torch.lerp(start, end, t.clamp(0, 1).view(-1, 1, 1, 1))


def ascend(
    model, method, clean, targets, alpha, max_steps, *, resume=None, radius=None
):
    """Stop each sample at first targeted top-1 hit or, on continuation, first L2 crossing."""
    if resume is None:
        current = clean.clone()
        steps = torch.zeros_like(targets)
        reached = torch.zeros_like(targets, dtype=torch.bool)
    else:
        hit, counts, _ = resume
        current, steps = hit.clone(), counts.clone()
        reached = l2(current - clean) >= radius - 1e-6
    _, options, _, _ = get_default_kwargs()
    options.update(steps=1, alpha=alpha, eps=None, pnorm=2, clip_margin=0.0)
    attack = PGA(model, **options)
    attack.set_mode_targeted_by_label(quiet=True)
    try:
        set_module_standard_backward_(model, standard_backward=method == METHODS[0])
        while True:
            active = torch.where(~reached & (steps < max_steps))[0]
            if active.numel() == 0:
                break
            before = current[active]
            after = attack(before, targets[active]).detach()
            if not torch.isfinite(after).all():
                raise FloatingPointError(f"Non-finite {method} iterate")
            steps[active] += 1
            if radius is None:
                with torch.no_grad():
                    done = model(after).argmax(1).eq(targets[active])
            else:
                done = l2(after - clean[active]) >= radius[active]
                idx = active[done]
                if idx.numel():
                    after[done] = interpolate_radius(
                        before[done], after[done], clean[idx], radius[idx]
                    )
                    torch.testing.assert_close(
                        l2(after[done] - clean[idx]), radius[idx], rtol=1e-5, atol=1e-4
                    )
            current[active] = after
            reached[active] = done
    finally:
        set_module_standard_backward_(model, standard_backward=True)
    return current, steps, reached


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


def evaluate_batch(models, images, labels, max_steps, alpha, generator, offset):
    with torch.no_grad():
        clean = {name: model(images) for name, model in models.items()}
    targets = sample_targets(labels, clean, generator)
    frames = []
    for source, model in models.items():
        first = {
            m: ascend(model, m, images, targets, alpha, max_steps) for m in METHODS
        }
        ga, pa = first.values()
        paired = ga[2] & pa[2]
        budget = torch.maximum(l2(ga[0] - images), l2(pa[0] - images))
        # Unpaired samples require no continuation and have no matched scores.
        radius = torch.where(paired, budget, 0.0)
        matched = {
            m: ascend(
                model,
                m,
                images,
                targets,
                alpha,
                max_steps,
                resume=first[m],
                radius=radius,
            )
            for m in METHODS
        }
        valid = paired & matched[METHODS[0]][2] & matched[METHODS[1]][2]
        for method in METHODS:
            cf, steps, hit = first[method]
            frame = pd.DataFrame(
                {
                    "source": source,
                    "method": method,
                    "alpha": alpha,
                    "max_steps": max_steps,
                    "sample": np.arange(offset, offset + len(images)),
                    "label": labels.cpu().numpy(),
                    "target": targets.cpu().numpy(),
                    "prediction": clean[source].argmax(1).cpu().numpy(),
                    "steps": steps.cpu().numpy(),
                    "success": hit.cpu().numpy(),
                    "paired": paired.cpu().numpy(),
                    "matched": valid.cpu().numpy(),
                    "budget": budget.masked_fill(~paired, float("nan")).cpu().numpy(),
                }
            )
            # Keep the same schema even if an entire batch times out.
            for prefix, candidate, mask in (
                ("", cf, hit),
                ("matched_", matched[method][0], valid),
            ):
                columns = ["l2", "logit_gain"]
                if prefix:
                    columns.append("success")
                if len(models) > 1:
                    columns.extend(
                        f"{metric}_{name}"
                        for name in [*models, "mean"]
                        if name != source
                        for metric in ("transfer", "gain")
                    )
                for column in columns:
                    frame[prefix + column] = np.nan
                idx = torch.where(mask)[0]
                if not idx.numel():
                    continue
                metrics = score(
                    models,
                    source,
                    images[idx],
                    candidate[idx],
                    targets[idx],
                    {name: x[idx] for name, x in clean.items()},
                )
                if not prefix:
                    # The stop condition already determined success at first flip.
                    metrics.pop("success")
                for key, values in metrics.items():
                    frame.loc[idx.cpu().numpy(), prefix + key] = values
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarize(df, seed):
    """Use all images for success, double hits for flip comparisons and matched pairs for transfer."""
    rng = np.random.default_rng(seed)
    rows = []
    for (source, alpha, limit), group in df.groupby(["source", "alpha", "max_steps"]):
        others = [name for name in df.source.unique() if name != source]
        metrics = ["l2", "logit_gain"]
        if others:
            metrics += [
                f"{kind}_{name}"
                for kind in ("transfer", "gain")
                for name in [*others, "mean"]
            ]
        for stage, subset, names in [
            ("all", group, ["success"]),
            ("flip", group[group.paired], ["steps", *metrics]),
            ("matched", group[group.matched], ["success", *metrics]),
        ]:
            for metric in names:
                col = "matched_" + metric if stage == "matched" else metric
                if subset.empty:
                    ga = pa = np.array([])
                else:
                    pair = subset.pivot(index="sample", columns="method", values=col)
                    ga, pa = (pair[m].to_numpy(dtype=float) for m in METHODS)
                    if not np.isfinite(ga - pa).all():
                        raise ValueError(f"Incomplete {source} {stage} {metric} pairs")
                delta = pa - ga
                low, high = _bootstrap_mean_ci(delta, rng)
                rows.append(
                    dict(
                        source=source,
                        alpha=alpha,
                        max_steps=limit,
                        stage=stage,
                        metric=metric,
                        n=len(delta),
                        ga_mean=ga.mean() if len(ga) else np.nan,
                        pa_mean=pa.mean() if len(pa) else np.nan,
                        pa_minus_ga=delta.mean() if len(delta) else np.nan,
                        ci95_low=low,
                        ci95_high=high,
                    )
                )
    return pd.DataFrame(rows)


def main(args):
    if (
        min(args.batch_size, args.n_batches, args.max_steps) < 1
        or not np.isfinite(args.alpha)
        or args.alpha <= 0
    ):
        raise ValueError("Batch size, batch count, steps and alpha must be positive.")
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
            args.max_steps,
            args.alpha,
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
    parser.add_argument("--max_steps", "--max-steps", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=2)
    parser.add_argument("--seed", type=int, default=314)
    main(parser.parse_args())
