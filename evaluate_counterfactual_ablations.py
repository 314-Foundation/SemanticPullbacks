"""Matched ImageNette counterfactual ablations on ResNet50, VGG11-BN and PVT-v2-B1."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import evaluate_counterfactuals as cf
from evaluate_counterfactuals_pvt_pair import BATCH, RADII, REFERENCE, load_reference
from evaluate_ablations import TAU_ABLATIONS, ALPHA_ABLATIONS, K_ABLATIONS
from lib.surrogates import extract_base_class


def clean_logits(models, images, labels, ref):
    if not np.array_equal(labels.cpu().numpy(), ref.label.values):
        raise ValueError(f"Dataset order mismatch at batch starting at {ref.index[0]}")
    with torch.no_grad():
        clean = {name: model(images) for name, model in models.items()}
    for name, logits in clean.items():
        if not np.array_equal(logits.argmax(1).cpu().numpy(), ref[name].values):
            raise ValueError(f"Clean predictions differ for {name} at batch {ref.index[0]}")
    return clean


def evaluate(models, source, images, ref, clean, name, temperatures, steps, alpha, cache):
    model = models[source]
    targets = torch.tensor(ref.target.to_numpy(), device=images.device, dtype=torch.long)
    _, options, _, _ = cf.get_default_kwargs()
    options.update(steps=steps, eps=None, clip_margin=None)
    frames = []
    cf.soften_module_inplace_(model, temperatures=temperatures, standard_backward=True)
    for radius in RADII:
        step = min(alpha, radius)
        key = (tuple(temperatures.items()), steps, step)
        if key not in cache:
            options["alpha"] = step
            attack = cf.PullbackAscentDiff(model, **options)
            cache[key] = attack.attribute(images, targets).detach()
        changed = cf.at_radius(images, cache[key], radius)
        scores = cf.score(models, source, images, changed, targets, clean)
        frames.append(pd.DataFrame(dict(
            source=source, method=name, steps=steps, alpha_cap=alpha, alpha=step, eps=radius,
            sample=ref.index.to_numpy(), label=ref.label.values, target=ref.target.values,
            prediction=ref[source].values, **scores,
        )))
    result = pd.concat(frames, ignore_index=True)
    result["all_success"] = result.success * (result.transfer_mean == 1)
    return result


def variants(model):
    defaults = cf.get_default_kwargs()[0]
    yield "PA-default", defaults, 10, 20
    present = {extract_base_class(m) for m in model.modules()}
    for param, classes, values in TAU_ABLATIONS:
        active = present.intersection(classes)
        if not active:
            continue
        for val in values:
            if all(defaults[c] == val for c in active):
                continue
            yield f"{param}={val:g}", defaults | dict.fromkeys(active, val), 10, 20
    for k in K_ABLATIONS:
        if k != 10:
            yield f"K={k}", defaults, k, 20
    for alpha in ALPHA_ABLATIONS:
        if alpha != 20:
            yield f"alpha={alpha}", defaults, 10, alpha


def summarize(frame, folder):
    cols = ["success", "transfer_mean", "all_success", "l2", "logit_gain", "gain_mean"]
    cols += sorted(c for c in frame if c.startswith(("transfer_", "gain_")) and c not in cols)
    means = frame.groupby(["source", "method", "steps", "alpha_cap", "eps", "alpha"])[cols].mean()
    means.to_csv(folder / "summary.csv")
    rng = np.random.default_rng(314)
    rows = []
    for (source, eps), group in frame.groupby(["source", "eps"]):
        for metric in ("transfer_mean", "all_success", "success"):
            scores = group.pivot(index="sample", columns="method", values=metric).astype(float)
            if not np.isfinite(scores.values).all():
                raise ValueError(f"Incomplete comparisons: {source}, {eps}, {metric}")
            delta = scores.subtract(scores["PA-default"], axis=0)
            n = len(scores)
            # Resample matched image rows across all variants.
            weights = rng.multinomial(n, np.full(n, 1 / n), size=10000)
            lo, hi = np.quantile(weights @ delta.values / n, [.025, .975], axis=0)
            del weights
            for i, method in enumerate(scores):
                if method != "PA-default":
                    rows.append(dict(source=source, eps=eps, method=method, metric=metric,
                                     n=n, minus_default=delta[method].mean(),
                                     ci95_low=lo[i], ci95_high=hi[i]))
    pd.DataFrame(rows).to_csv(folder / "paired_vs_default.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N reference images")
    parser.add_argument("--sources", nargs="+", choices=cf.DEFAULT_MODELS, default=cf.DEFAULT_MODELS)
    parser.add_argument("--out", type=Path, default=Path("results/rebuttal/cf_ablations"))
    args = parser.parse_args()
    stop = args.offset + args.samples
    if args.samples < 1 or args.offset < 0 or stop > 1000 or len(set(args.sources)) != len(args.sources):
        parser.error("Choose unique sources and a nonempty subset of reference images 0..999.")
    folder = args.out / f"samples_{args.offset}_{stop}"
    folder.mkdir(parents=True, exist_ok=True)
    _, reference = load_reference(REFERENCE)
    saved = pd.read_pickle(REFERENCE)
    cf.seed_everything(314)
    device = cf.setup_device()
    dataset = cf.get_imagenette(imagenette_labels=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH, shuffle=True,
                                         generator=torch.Generator().manual_seed(314))
    models = {}
    for name in cf.DEFAULT_MODELS:
        model = cf.setup_model(device, model_name=name, model_source=cf.BACKBONES[name],
                               imagenette_head=True)
        cf.soften_module_inplace_(model, temperatures=cf.get_default_kwargs()[0], standard_backward=True)
        models[name] = model
    settings = {s: list(variants(models[s])) for s in args.sources}
    files = []
    for source, jobs in settings.items():
        print(source, [j[0] for j in jobs], flush=True)
        dest = folder / source
        dest.mkdir(exist_ok=True)
        config = dest / "settings.txt"
        signature = "\n".join(f"{n} K={k} alpha_cap={a} " + str({c.__name__:t for c,t in temps.items()})
                              for n,temps,k,a in jobs)
        if config.exists() and config.read_text() != signature:
            raise ValueError(f"Incompatible settings for {source}. Use a fresh --out.")
        config.write_text(signature)
    for i, (x, y) in enumerate(islice(loader, (stop + BATCH - 1) // BATCH)):
        start = i * BATCH
        end = min(start + BATCH, stop)
        if end <= args.offset:
            continue
        left = max(start, args.offset)
        ref = reference.iloc[left:end]
        x = x[left-start:end-start].to(device)
        y = y[left-start:end-start].to(device)
        clean = clean_logits(models, x, y, ref)
        for source, jobs in settings.items():
            file = folder / source / f"{left}_{end}.pkl"
            files.append(file)
            if file.exists():
                print("Reusing", file, flush=True)
                continue
            ga = saved[(saved.source == source) & (saved.method == "GradientAscent")
                       & saved["sample"].between(left, end - 1)].copy()
            ga["all_success"] = ga.success * (ga.transfer_mean == 1)
            ga["alpha_cap"] = 20
            frames = [ga]
            cache = {}
            for job in jobs:
                frames.append(evaluate(models, source, x, ref, clean, *job, cache))
            cf.save_checkpoint(pd.concat(frames, ignore_index=True), file)
            print("Saved", file, flush=True)
    results = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    for source, jobs in settings.items():
        part = results[results.source == source]
        expected = pd.MultiIndex.from_product(
            [range(args.offset, stop), RADII, ["GradientAscent"] + [j[0] for j in jobs]]
        )
        if not part.set_index(["sample", "eps", "method"]).index.sort_values().equals(expected.sort_values()):
            raise ValueError(f"Incompatible checkpoints for {source}. Use a fresh --out.")
        for col in ("target", "label"):
            if not part[col].eq(part["sample"].map(reference[col])).all():
                raise ValueError(f"Inconsistent {col} for {source}")
    suffix = "all" if set(args.sources) == set(cf.DEFAULT_MODELS) else "_".join(args.sources)
    report = folder / suffix
    report.mkdir(exist_ok=True)
    cf.save_checkpoint(results, report / "scores.pkl")
    summarize(results, report)
    print("Saved results and paired comparisons in", report)


if __name__ == "__main__":
    main()

