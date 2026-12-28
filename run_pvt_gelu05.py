"""Recompute the missing PVT results for GELU 0.5, Attention 1. Run from repo root."""
import argparse
import traceback
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import quantus
import timm
import torch
from torch import nn

import evaluate_ablations as ab
import evaluate_counterfactual_ablations as ca
import evaluate_pvt_components as pc
from lib.checkpoint import save_checkpoint
from lib.defaults import get_default_kwargs
from lib.evaluator import QuantusEvaluator, default_explainers, default_metrics
from lib.results import SHORT_METRICS_MAP, load_results_pickle, paired_explainer_differences
from lib.surrogates import PVTAttention, soften_module_inplace_

ROOT = Path("results/rebuttal")
MODEL, SEED, BATCH, N = "pvt_v2_b1", 314, 20, 1000
TEMPS = {nn.GELU: 0.5, nn.LayerNorm: None, PVTAttention: 1.0}
METRICS = list(SHORT_METRICS_MAP)
ALL = {"PB-All": "SoftPullback", "PA-All": "PullbackAscent"}


def jobs(model):
    for name in (*pc.ALL_CONFIGS, *pc.ASCENT_CONFIGS):
        if "GELU" in name:
            yield name, "Gradient" if name.startswith("PB") else "GradientAscent", None
    specs = [ab.Ablation("tau_gelu", 0.25, TEMPS[nn.GELU], tuple(ALL.values()), {nn.GELU: 0.25})]
    specs.extend(spec for spec in ab.build_ablations(model, TEMPS)
                 if spec.parameter in ("K", "alpha", "tau_attention"))
    for spec in specs:
        for name in spec.explainers:
            yield f"{name}_{ab.ablation_label(spec)}", name, spec
    for name in ("SmoothPullback", "FusionPullback"):
        yield name, name, None


def check_scores(frame):
    for metric in frame:
        for values in frame[metric]:
            if np.shape(values) != (N,):
                raise ValueError(f"Expected {N} scores for {metric}, got {np.shape(values)}")


def run_metrics(model, device, batches, mosaics, job, out):
    key, name, spec = job
    temps, options, _, _ = get_default_kwargs()
    temps.update(TEMPS)
    if spec:
        temps.update(spec.temperature_updates or {})
        options.update(spec.pga_updates)
    soften_module_inplace_(model, temperatures=temps, standard_backward=True)
    if key in pc.ALL_CONFIGS or key in pc.ASCENT_CONFIGS:
        # Use the gradient adapter so ascent does not re-enable every component.
        pc.select_components(model, key)
    explainers = {key: default_explainers([name], pga_kwargs_counterfactual=options)[name]}
    for phase in ("quantus", "focus"):
        path = out / "jobs" / f"{key}_{phase}.pkl"
        if path.exists():
            check_scores(load_results_pickle(path))
            continue
        print(key, phase, flush=True)
        ab.seed_everything(SEED)

        def checkpoint(partial):
            save_checkpoint(QuantusEvaluator.as_dataframe(partial), path.with_suffix(".partial"))

        if phase == "quantus":
            # Match evaluate_quantus for the main table and evaluate_ablations elsewhere.
            main_table = name in ("SmoothPullback", "FusionPullback")
            metrics = default_metrics() if main_table else default_metrics(random_logit_seed=SEED)
            evaluator = QuantusEvaluator(model, metrics, explainers, device=device)
            result = evaluator.evaluate_loader(batches, len(batches), on_batch=checkpoint)
        else:
            focus = quantus.Focus(abs=False, normalise=False, return_aggregate=False, disable_warnings=True)
            result = pc.evaluate_focus_batches(model, mosaics, explainers, focus, device, on_batch=checkpoint)
        check_scores(QuantusEvaluator.as_dataframe(result))
        path.with_suffix(".partial").replace(path)


def report(frame, path, control=None):
    frame = frame[METRICS]
    check_scores(frame)
    save_checkpoint(frame, path)
    frame.apply(lambda col: col.map(np.mean)).to_csv(path.with_suffix(".csv"))
    pairs = None if control is None else [
        (name, control, f"{name} - {control}") for name in frame.index if name != control
    ]
    paired_explainer_differences(path, show=False, **({} if pairs is None else {"pairs": pairs}))


def assemble(out, plan):
    def scores(key):
        frames = [load_results_pickle(out / "jobs" / f"{key}_{p}.pkl") for p in ("quantus", "focus")]
        return pd.concat(frames, axis=1).loc[key, METRICS]

    # Reuse the complete old GELU sweep, relabelling 0.5 as the new default.
    stem = "results/ablations/quantus_pvt_20_50_ablations"
    keys = ["model_name", "parameter", "value", "default_value", "is_default", "explainer"]
    old = load_results_pickle(stem + ".pkl").merge(
        load_results_pickle(stem + "_focus.pkl"), on=keys, validate="one_to_one"
    )
    sweep = old[old.parameter.isin(["default", "tau_gelu"])].copy()
    default = sweep.value.eq(0.5)
    sweep.loc[sweep.is_default, "value"] = 1.0
    sweep["is_default"] = default
    sweep["parameter"] = "tau_gelu"
    sweep["default_value"] = ["default" if flag else 0.5 for flag in default]
    sweep.loc[default, ["parameter", "value"]] = "default"
    rows = [sweep]
    for key, name, spec in plan:
        if spec:
            rows.append(ab.format_results({m: {name: v} for m, v in scores(key).items()}, spec, MODEL))
    table = pd.concat(rows, ignore_index=True)
    if len(table) != 19 or table.duplicated(["parameter", "value", "explainer"]).any():
        raise ValueError("Incomplete or duplicated PVT ablations")
    check_scores(table[METRICS])
    save_checkpoint(table, out / "ablations.pkl")
    table.set_index(keys)[METRICS].apply(lambda col: col.map(np.mean)).to_csv(out / "ablations.csv")
    base = sweep[default].set_index("explainer")[METRICS]
    for suffix, control in [("extended", "Gradient"), ("ascent", "GradientAscent")]:
        filename = f"pvt_components_{suffix}.pkl"
        frame = load_results_pickle(ROOT / "split_1000" / filename)
        for key in frame.index:
            if key in ALL:
                frame.loc[key] = base.loc[ALL[key]]
            elif "GELU" in key:
                frame.loc[key] = scores(key)
        report(frame, out / filename, control)

    main = load_results_pickle("results/quantus_pvt_it_nips_20_50_pvt_v2_b1.pkl")
    focus = load_results_pickle("results/focus/quantus_pvt_focus_model_name=pvt_v2_b1.pkl")
    main["focus"] = focus.groupby("explainer").score.agg(list)
    main = main.loc[focus.explainer.unique()].copy()
    for name in ALL.values():
        main.loc[name] = base.loc[name]
    for name in ("SmoothPullback", "FusionPullback"):
        main.loc[name] = scores(name)
    report(main, out / "main.pkl")


def imagenet(out, dry):
    if dry:
        model = timm.create_model(MODEL, pretrained=False)
    else:
        ab.seed_everything(SEED)
        device, loader, model = pc.setup_notebook(
            batch_size=BATCH, model_name=MODEL, model_source="timm", seed=SEED, dataset="imagenet"
        )
    plan = list(jobs(model))
    if len(plan) != 21:
        raise ValueError(f"Expected 21 jobs, got {len(plan)}")
    if dry:
        print(*[key for key, _, _ in plan], sep="\n")
        return
    pc.prepare_model(model)
    batches = ab.take_batches(loader, N // BATCH)
    mosaics = pc.take_focus_batches(loader.dataset, N // BATCH, BATCH, SEED)
    failed = []
    for job in plan:
        try:
            run_metrics(model, device, batches, mosaics, job, out)
        except Exception:
            failed.append(job[0])
            traceback.print_exc()
            torch.cuda.empty_cache()
    if failed:
        raise RuntimeError(f"Failed jobs: {failed}")
    assemble(out, plan)


def counterfactuals(out, dry):
    cf = ca.cf
    old, ref = ca.load_reference(ca.REFERENCE)
    if dry:
        print(f"ImageNette: compute samples 0..{N-1}, K=10, alpha cap=20")
        return
    if (out / "paired_vs_default.csv").exists() and (out / "scores.pkl").exists():
        print("Reusing completed counterfactuals", out)
        return
    temps = get_default_kwargs()[0] | TEMPS
    ab.seed_everything(SEED)
    device = cf.setup_device()
    loader = torch.utils.data.DataLoader(
        cf.get_imagenette(imagenette_labels=True), batch_size=BATCH, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    models = {}
    for name in cf.DEFAULT_MODELS:
        model = cf.setup_model(device, model_name=name, model_source=cf.BACKBONES[name], imagenette_head=True)
        soften_module_inplace_(model, temperatures=temps, standard_backward=True)
        models[name] = model
    frames = []
    for i, (x, y) in enumerate(islice(loader, N // BATCH)):
        start = i * BATCH
        path = out / "batches" / f"{start}_{start+BATCH}.pkl"
        if not path.exists():
            print("ImageNette", start, flush=True)
            r = ref.iloc[start:start+BATCH]
            x = x.to(device)
            clean = ca.clean_logits(models, x, y, r)
            save_checkpoint(ca.evaluate(models, MODEL, x, r, clean, "PA-default", temps, 10, 20, {}), path)
        frames.append(load_results_pickle(path))
    new = pd.concat(frames, ignore_index=True)
    ga = old[old.method == "GradientAscent"].copy()
    keys = ["sample", "eps", "label", "target", "prediction", "source", "steps", "alpha"]
    if not new.set_index(keys).index.sort_values().equals(ga.set_index(keys).index.sort_values()):
        raise ValueError("Counterfactuals do not match the reference")
    if not np.allclose(new.l2, new.eps, atol=1e-4, rtol=0):
        raise ValueError("Unexpected L2 radius")
    ga["alpha_cap"] = 20
    ga["all_success"] = ga.success * (ga.transfer_mean == 1)
    results = pd.concat([ga, new], ignore_index=True)
    save_checkpoint(results, out / "scores.pkl")
    ca.summarize(results, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", choices=["cf", "imagenet"])
    parser.add_argument("--out", type=Path, default=ROOT / "pvt_gelu05_attn1")
    args = parser.parse_args()
    failed = []
    for name, run in [("cf", counterfactuals), ("imagenet", imagenet)]:
        if args.only and args.only != name:
            continue
        try:
            # Keep full runs separate from old checkpoints that reused the pilot.
            run(args.out / ("cf_1000" if name == "cf" else name), args.dry_run)
        except Exception:
            traceback.print_exc()
            failed.append(name)
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"Failed: {failed}")
