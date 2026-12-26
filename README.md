# Semantic Pullbacks

This repository contains the source code for the paper *Pulling Back the
Curtain on Deep Networks*.

The repository includes the Semantic Pullback attribution implementations,
model and dataset utilities, quantitative evaluation code, and notebooks for
reproducing the qualitative examples from the paper. The main implementation
is in `lib/`: attribution methods are defined in `lib/attributions.py`, the
surrogate backward rules in `lib/surrogates.py`, and the evaluation pipeline in
`lib/evaluator.py`. Loading, summarising, and comparing saved results is
implemented in `lib/results.py`.

## Installation

Install compatible versions of PyTorch (`torch`) and `torchvision` for your
platform, then install the remaining dependencies. Both PyTorch packages are
commented out in `requirements.txt` so that you can select the appropriate build:

```bash
pip install -r requirements.txt
```

## Data and execution

Run the commands below from the repository root.

- **ImageNet:** provide the validation images under `../data/imagenet/val`,
  with one subdirectory per class in ImageFolder format. The class ordering
  must match the ImageNet labels expected by the pretrained models.
- **Imagenette:** the loader downloads the validation dataset into `../data`
  when needed and maps its labels to ImageNet class IDs.

The code selects CUDA when available, then Apple MPS, otherwise CPU. Pretrained
model weights may be downloaded on first use.

| Architecture | `--model_name` | `--model_source` |
| --- | --- | --- |
| ResNet | `resnet50` | `torchvision` |
| VGG | `vgg11_bn` | `torchvision` |
| PVT | `pvt_v2_b1` | `timm` |

## Main quantitative evaluation

Evaluate 1000 ImageNet validation images (50 batches of 20):

```bash
python evaluate_quantus.py --output_file results/quantus --dataset imagenet --model_name resnet50 --model_source torchvision --batch_size 20 --n_batches 50
```

For a small smoke test on Imagenette:

```bash
python evaluate_quantus.py --output_file results/quantus_test --dataset imagenette --model_name resnet50 --batch_size 2 --n_batches 1 --test_mode
```

Without explicit batch settings, this script evaluates only 20 images
(`--batch_size 10 --n_batches 2`). `--test_mode` selects fewer explainers and
metrics; it does not change the number of examples.

The script computes attribution maps for the configured explainers, evaluates
the quantitative metrics used in the main comparison, and saves the results as
a pandas pickle file named `<output_file>_model_name=<model_name>.pkl`.
Pass `--output_file` without an extension and ensure its parent directory exists.

The notebooks in `notebooks/` provide smaller interactive examples, explainer
comparisons, counterfactuals, and feature accentuations. Figures generated from
these experiments are stored in `media/`. Use `notebooks/verify_results.ipynb`
to inspect the saved results and reproduce the summary tables.

### Optional comparison methods

Both `evaluate_quantus.py` and `evaluate_focus.py` accept `--explainers` to
select the complete list for a run. In Quantus this overrides the explainer
list from `--test_mode` while keeping its smaller metric set.

```bash
python evaluate_quantus.py --output_file results/comparison --dataset imagenette --model_name resnet50 --batch_size 2 --n_batches 1 --test_mode --explainers Gradient SoftPullback GradCAM GuidedBackprop Occlusion
```

- `GradCAM` uses ResNet's last residual block (`layer4[-1]`), VGG's last
  ReLU before pooling (`features[-2]`), or PVT-v2's final spatial stage
  (`stages[-1]`). Other models default to the last registered Conv2d.
  The map is rectified and upsampled bilinearly. Override `layer` in Python
  with a module or its path in the wrapped model (e.g. `"1.layer4.2.conv3"`).
- `GuidedBackprop` gates gradients at nn.ReLU modules. Omit it for GELU-only
  architectures such as PVT. Functional ReLUs are unsupported.
- Both evaluation scripts run `Occlusion` with 32×32 windows, stride 16 and
  a zero baseline (169 masked images per 224×224 input). The score is the
  target logit drop.
- `RISE` uses 4000 random 7×7 grids, keep probability 0.5 and softmax scores.
  It reuses the same masks for a given seed across metric calls.

The last two methods can be expensive, especially with MaxSensitivity.
Run the small synthetic CPU tests with `python -m unittest discover -s tests`.

## Additional experiments

### Targeted counterfactuals

Compare GradientAscent (GA) and PullbackAscent (PA) on the same 1000 ImageNet
validation images under a shared L2 budget. Run from the repository root:

```bash
python evaluate_counterfactuals.py --output_file results/counterfactuals/imagenet --batch_size 20 --n_batches 50 --steps 1 5 10 --alpha 20 --eps 20 --seed 314
```

By default, ResNet-50, VGG11-BN and PVT-v2-B1 stay on the selected device.
Each model generates counterfactuals evaluated by all selected classifiers.
Pass a single model to skip transfer. For a small MPS transfer test:

```bash
python evaluate_counterfactuals.py --dataset imagenette --models mobilenet_v3_small resnet18 --steps 1 5 --eps 20 --batch_size 2 --n_batches 1 --output_file results/cf_smoke
```

Each image gets one random ImageNet target excluding its label and every
selected model's original top-1 prediction. For each method and source,
PGA takes L2-normalized steps of length `--alpha` and projects onto the L2
ball of radius `--eps` around the original image after every step. Both
parameters use input coordinates in [-1, 1]. Each requested snapshot is
clipped to this range for scoring without changing the next ascent step.

- `logit_gain` is the change in the source model's target logit.
- `success` is the fraction of all examples classified as the target.
- `l2` reports the actual perturbation norm after clipping, which may be
  smaller than the shared upper bound.
- `transfer_<model>` measures target success on a different classifier over
  **all** examples, including source failures. `transfer_mean` averages the
  other classifiers per image.

The script saves per-image scores to `<output_file>.pkl` after each batch.
The final `<output_file>_summary.csv` reports GA and PA means and paired
PA − GA differences with 95% bootstrap intervals over images. Use a separate
prefix for each run. A new run starts from the first batch.

### PVT-v2-B1 component ablation

Run the five single-backward variants on the same 1000 ImageNet validation
images and 1000 Focus mosaics:

```bash
python evaluate_pvt_components.py --output_file results/ablations/pvt_components --batch_size 20 --n_batches 50 --seed 314
```

`Gradient` uses standard backward everywhere. `PB-GELU`, `PB-LayerNorm`
and `PB-Attention` each switch on one family of pullback rules across all
stages. `PB-All` activates all three. LayerNorm includes the norms inside
attention modules. GELU and attention use temperature 1 throughout.
The script checks first-batch logits against the original model and the
standard-backward control, and resets random seeds before each run.

The script saves per-example scores in `<output_file>.pkl` after each
configuration. The `_paired_explainers.csv` and `_paired_explainers_table.csv`
files report differences from Gradient and 95% paired bootstrap intervals.
For a quick check, use a separate output prefix and add
`--dataset imagenette --batch_size 2 --n_batches 1 --test_mode` to run only
Faithfulness Correlation, Random Logit and Focus.

### Hyperparameter ablations

Run one-at-a-time hyperparameter ablations on ImageNet with:

```bash
python evaluate_ablations.py --output_file results/quantus_ablations --model_name resnet50 --model_source torchvision --batch_size 20 --n_batches 50
```

The script evaluates `PullbackAscent` and `SoftPullback` for the temperature
ablations. The `K` and `alpha` ablations apply only to `PullbackAscent`. It also
runs one explicit default configuration for each explainer. Results are
checkpointed after every configuration in a single pickle file whose rows
identify the varied parameter, its value, and the explainer.

Use `--only_ablation default`, an exact label such as `--only_ablation K=1`,
or a 1-based index to run a single configuration. `--test_mode` reduces the
metric set. Without explicit batch settings, this script uses 10 batches of
20 images. Temperature ablations are skipped when the model has no matching
modules.

### Focus localisation

Evaluate localisation with Quantus Focus mosaics using:

```bash
python evaluate_focus.py --output_file results/focus/quantus_focus --dataset imagenet --n_mosaics 1000 --model_name resnet50 --model_source torchvision
```

`--n_mosaics` sets the total number of mosaics independently of the evaluation
batch size. For every mosaic, the script samples one target class and two
distractor classes that differ from the target, repeats the same target image
in two randomly chosen quadrants, and places one distractor image in each
remaining quadrant. Each source image is resized to `112x112` before the four
tiles are combined into a `224x224` model input.

Focus uses the spatial relevance maps from GradCAM, Occlusion and RISE
directly. For the other methods, including GuidedBackprop, the script uses
the element-wise input-attribution product. Quantus Focus runs with
`abs=False` and `normalise=False` and measures the share of positive relevance
located in the two target quadrants, so the score remains in `[0, 1]`.

For a visual smoke test, run `notebooks/focus.ipynb`. It prints the target
classes, quadrant positions, and Focus scores, and displays the mosaics, target
masks, and relevance maps.

The script saves per-mosaic results to `<output_file>_model_name=<model_name>.pkl`
and a mean/std/count summary to the corresponding `_summary.csv` file.

### Focus hyperparameter ablations

Run the complete Focus sweep across ResNet, VGG, and PVT with:

```bash
python evaluate_ablations_focus.py
```

This runs all applicable temperature, `K`, and `alpha` ablations, plus the
default configuration, for each architecture. Defaults are 50 batches of 20
mosaics: **1000 mosaics per configuration**. Within each architecture, all
configurations reuse the same mosaics. Only Focus is evaluated.

Results are checkpointed after each configuration, separately for each model,
under `results/focus/`, using the filename pattern
`ablations_focus_model_name=<model_name>_n_batches=50_metric=focus.pkl`.
Use `--output_file` to change the output prefix.

For a two-mosaic test of one configuration on ResNet:

```bash
python evaluate_ablations_focus.py --output_file results/focus/ablations_test --model_name resnet50 --batch_size 2 --n_batches 1 --only_ablation default
```

Use `--only_ablation K=1` to test that ablation. Use different output prefixes
for separate runs that should be retained. `--model_name` restricts the sweep
to one architecture; its source is inferred for the three models listed above.
An explicit `--model_source` is supported only with a single model.

## Inspecting and comparing saved results

Start with [rebuttal.ipynb](notebooks/rebuttal.ipynb) for new experiments.
The default `RUN = []` reads results without loading models or rewriting files.

1. Choose `PROFILE = "smoke"` (two Imagenette images) or `"full"` (1000
   ImageNet images). The job list shows filenames under `results/rebuttal/<profile>/`.
2. Set `RUN = ["cf"]` for counterfactuals, `["pvt"]` for the component ablation,
   or pick a baseline job from the list. For example, `focus_cam.resnet18`
   runs Grad-CAM and Guided Backprop in the smoke profile. Occlusion runs
   separately. Each job uses the kernel's Python and writes its own log.
3. Reset `RUN = []` and refresh the results cells. To review a RunPod run
   locally, copy the output folder with its pickles and CSVs, keeping the
   filenames and timestamps, and select the same profile.

Existing pickles are skipped, including **partial** checkpoints. Choose a new
`OUT` directory to restart or change settings. To run a job outside Jupyter,
print its command with `print(shlex.join(jobs["pvt"][0]))` on the target machine.

Run `notebooks/verify_results.ipynb` to create the comparison tables and paired
analyses from the saved files. Its input paths are explicit in the cells;
update them when analysing a new evaluation run.

The reusable helpers in `lib/results.py` include:

- `process_df`: select and rename metrics and explainers, and format means
  with standard deviations or bootstrap confidence intervals.
- `merge_with_priority`: replace a metric using regenerated results, as used
  for Faith.Corr in the PVT and ResNet comparisons.
- `add_focus_to_df`: add Focus summaries from per-mosaic results.
- `summarize_ablations_pickle`: export ablation summaries to `_summary.csv`.
- `paired_explainer_differences`: compute per-example pullback-minus-gradient
  differences for the four explainer pairs, with 95% percentile bootstrap CIs
  (10,000 resamples and seed 314 by default).

For example:

```python
from lib.results import paired_explainer_differences

paired, table, csv_path = paired_explainer_differences(
    "results/quantus_resnet_it_nips_20_50_resnet50.pkl",
    metric_overrides={
        "faithfulness_correlation": "results/quantus_resnet_fc_nips_20_50_resnet50.pkl",
    },
    show=False,
)
```

Paired comparisons require score arrays for the same examples in the same
order. Non-finite values are removed jointly within each pair. The function
writes `<input_stem>_paired_explainers.csv` and returns the detailed dataframe,
a display table, and the CSV path. `show=False` disables notebook display.

The notebook also writes `results/pvt_df_20_50.csv`,
`results/resnet_df_20_50.csv`, and `results/vgg_df_20_50.csv`, plus ablation
summaries and paired-comparison CSVs.

## Targeted accentuations

Use `notebooks/targeted_accentuations.ipynb` to compare accentuations across
PVT, ResNet, and VGG. Configure `METHOD`, `K`, `alpha`, `N_EXAMPLES`, and:

```python
TARGET_MODE = "fixed"       # Common target_class for all images.
# TARGET_MODE = "true_label"  # Each image's ground-truth dataset label.
target_class = 497

MODEL_LAYOUT = "columns"   # Original images, PVT, ResNet, VGG as columns.
# MODEL_LAYOUT = "rows"     # Original images and models as separate rows.
```

After changing the target mode or optimisation settings, rerun the configuration
and subsequent cells to recompute results. To change only the layout, update
`MODEL_LAYOUT` and rerun the final plotting cell; no model recomputation is needed.
Figures are saved under `media/targeted_accentuations/`, with the target and
layout recorded in the filename.
