"""Isolate single-pass pullback rules on timm PVT-v2-B1."""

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
from lib.results import paired_explainer_differences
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
    enabled = CONFIGS[name]
    for module in model.modules():
        if isinstance(module, SurrogateModule):
            module.standard_backward = extract_base_class(module) not in enabled


def main(args):
    if args.batch_size < 1 or args.n_batches < 1:
        raise ValueError("batch_size and n_batches must be positive.")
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
    output = Path(args.output_file + ".pkl")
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

    # The same signed gradient adapter respects the selected backward rules
    # during precomputation and Quantus re-explanations. SoftPullback would
    # switch all components on and reset them after every call.
    adapter = default_explainers(["Gradient"])["Gradient"]
    metric_names = (
        ["faithfulness_correlation", "random_logit"] if args.test_mode else None
    )
    rows = []
    for name in CONFIGS:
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
        (name, "Gradient", f"{name} - Gradient")
        for name in CONFIGS
        if name != "Gradient"
    ]
    paired_explainer_differences(
        output, pairs=pairs, bootstrap_seed=args.seed, show=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_file", required=True, help="Output path without .pkl")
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
