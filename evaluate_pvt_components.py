"""Isolate pullback rules for single-pass attribution or ascent on timm PVT-v2-B1."""

import argparse
from pathlib import Path

import pandas as pd
import quantus
import torch
from torch import nn

from evaluate_ablations import seed_everything, take_batches
from evaluate_ablations_focus import evaluate_focus_batches, take_focus_batches
from lib.checkpoint import save_checkpoint
from lib.evaluator import QuantusEvaluator, default_explainers, default_metrics
from lib.results import load_results_pickle, paired_explainer_differences
from lib.setup import setup_notebook
from lib.surrogates import (
    PVTAttention,
    SurrogateModule,
    extract_base_class,
    soften_module_inplace_,
)


TEMPERATURES = {nn.GELU: 1.0, nn.LayerNorm: None, PVTAttention: 1.0}
CONFIGS = {
    "Gradient": (),
    "PB-GELU": (nn.GELU,),
    "PB-LayerNorm": (nn.LayerNorm,),
    "PB-Attention": (PVTAttention,),
    "PB-All": tuple(TEMPERATURES),
}
PAIR_CONFIGS = {
    "PB-GELU+LayerNorm": (nn.GELU, nn.LayerNorm),
    "PB-GELU+Attention": (nn.GELU, PVTAttention),
    "PB-LayerNorm+Attention": (nn.LayerNorm, PVTAttention),
}
ALL_CONFIGS = {**CONFIGS, **PAIR_CONFIGS}
ASCENT_CONFIGS = {
    ("GradientAscent" if name == "Gradient" else name.replace("PB-", "PA-")): enabled
    for name, enabled in ALL_CONFIGS.items()
}


def prepare_model(model):
    # Keep the same forward implementation across arms, including the control.
    soften_module_inplace_(
        model,
        temperatures=TEMPERATURES,
        standard_backward=True,
        fill_default_temperatures=False,
    )
    present = {
        extract_base_class(m) for m in model.modules() if isinstance(m, SurrogateModule)
    }
    missing = TEMPERATURES.keys() - present
    if missing:
        raise ValueError(f"Missing PVT components: {[cls.__name__ for cls in missing]}")


def select_components(model, name):
    # Set every flag on each switch, including norms inside attention blocks.
    enabled = ASCENT_CONFIGS[name] if name in ASCENT_CONFIGS else ALL_CONFIGS[name]
    for module in model.modules():
        if isinstance(module, SurrogateModule):
            module.standard_backward = extract_base_class(module) not in enabled


def load_baseline(path, args, metrics):
    # Scores are paired by position. Check the original runner arguments when available.
    done = path.with_name("pvt.done")
    if done.exists():
        expected = (
            f"evaluate_pvt_components.py --dataset {args.dataset} "
            f"--batch_size {args.batch_size} --seed {args.seed} --n_batches {args.n_batches}"
        )
        if done.read_text().strip() != expected:
            raise ValueError(f"Run arguments do not match {done}")
    scores = load_results_pickle(path)
    if not scores.index.is_unique or set(scores.index) != set(CONFIGS):
        raise ValueError("Expected the five original PVT configurations")
    if set(scores.columns) != {*metrics, "focus"}:
        raise ValueError("Baseline metrics do not match the selected evaluation mode")
    count = args.batch_size * args.n_batches
    for column in scores:
        if not all(hasattr(values, "__len__") and len(values) == count for values in scores[column]):
            raise ValueError(f"Expected {count} scores per configuration for {column}")
    return scores


def main(args):
    if args.batch_size < 1 or args.n_batches < 1:
        raise ValueError("batch_size and n_batches must be positive.")
    output = Path(args.output_file + ".pkl")
    metric_names = (
        ["faithfulness_correlation", "random_logit"] if args.test_mode else None
    )
    rows = []
    configs = CONFIGS
    control_name = "Gradient"
    if args.ascent:
        if output.exists() and "GradientAscent" not in load_results_pickle(output).index:
            raise ValueError("Choose a separate output file for ascent results")
        configs = ASCENT_CONFIGS
        control_name = "GradientAscent"
    elif args.add_pairs:
        if args.add_pairs.resolve() == output.resolve():
            raise ValueError("Choose a separate output file to preserve the baseline")
        metrics = default_metrics(metric_names, random_logit_seed=args.seed)
        rows.append(load_baseline(args.add_pairs, args, metrics))
        configs = PAIR_CONFIGS
    seed_everything(args.seed)
    device, loader, model = setup_notebook(
        batch_size=args.batch_size,
        model_name="pvt_v2_b1",
        model_source="timm",
        seed=args.seed,
        dataset=args.dataset,
    )
    batches = take_batches(loader, args.n_batches)
    if len(batches) != args.n_batches:
        raise ValueError("Dataset has fewer batches than requested.")
    mosaics = take_focus_batches(
        loader.dataset, args.n_batches, args.batch_size, args.seed
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    probe = batches[0][0].to(device)
    model.eval()
    with torch.no_grad():
        original = model(probe)
        prepare_model(model)
        control = model(probe)
        print(
            "Max logit change after installing PVT modules:",
            (control - original).abs().max().item(),
        )
        torch.testing.assert_close(control, original, rtol=1e-3, atol=1e-3)

    # GradientAscent uses the selected rules throughout the trajectory.
    # PullbackAscent would enable every component and then reset the flags.
    adapter = default_explainers([control_name])[control_name]
    for name in configs:
        print(f"Evaluating {name}", flush=True)
        select_components(model, name)
        with torch.no_grad():
            torch.testing.assert_close(model(probe), control, rtol=1e-5, atol=1e-5)
        seed_everything(args.seed)
        explainers = {name: adapter}
        evaluator = QuantusEvaluator(
            model,
            default_metrics(metric_names, random_logit_seed=args.seed),
            explainers,
            device=device,
        )
        def checkpoint(partial):
            current = evaluator.as_dataframe(partial)
            save_checkpoint(pd.concat([*rows, current]), output)

        scores = evaluator.evaluate_loader(
            batches, n_batches=args.n_batches, on_batch=checkpoint
        )
        focus = quantus.Focus(
            abs=False,
            normalise=False,
            return_aggregate=False,
            disable_warnings=True,
        )
        focus_scores = evaluate_focus_batches(
            model, mosaics, explainers, focus, device,
            on_batch=lambda partial: checkpoint({**scores, **partial}),
        )
        scores.update(focus_scores)
        rows.append(evaluator.as_dataframe(scores))
        print(f"Saved {name} to {output}", flush=True)

    pairs = [
        (name, control_name, f"{name} - {control_name}")
        for name in (ALL_CONFIGS if args.add_pairs else configs)
        if name != control_name
    ]
    paired_explainer_differences(
        output, pairs=pairs, bootstrap_seed=args.seed, show=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_file", required=True, help="Output path without .pkl")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--ascent", action="store_true",
        help="Evaluate GradientAscent and seven PullbackAscent variants in a separate run.",
    )
    mode.add_argument(
        "--add-pairs", type=Path, metavar="BASELINE.pkl",
        help="Evaluate only the three pairs and include the five saved configurations. "
             "Use the same dataset, seed, batch size and batch count as the original run.",
    )
    parser.add_argument(
        "--dataset", choices=["imagenet", "imagenette"], default="imagenet"
    )
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--n_batches", type=int, default=50)
    parser.add_argument("--seed", type=int, default=314)
    parser.add_argument(
        "--test_mode",
        action="store_true",
        help="Use only Faithfulness Correlation, Random Logit and Focus.",
    )
    main(parser.parse_args())
