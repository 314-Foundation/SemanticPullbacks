"""Run ImageNet rebuttal jobs and Imagenette counterfactuals. Retry failed jobs with the same command."""

import argparse
import logging
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent
CF_EPS = (10, 20, 40, 80, 120, 160)
CF_PREFIX = "counterfactuals_eps_imagenette_" + "_".join(map(str, CF_EPS))
MODELS = ("resnet50", "vgg11_bn", "pvt_v2_b1")


def _full_jobs(samples, batch_size):
    batches = ["--n_batches", str(samples // batch_size)]
    yield "pvt", "evaluate_pvt_components.py", "pvt_components", batches
    yield (
        "cf_eps",
        "evaluate_counterfactuals.py",
        CF_PREFIX,
        [
            *batches,
            "--steps", "10",
            "--alpha", "20",
            "--eps", *map(str, CF_EPS),
            "--models",
            *MODELS,
        ],
    )
    for model in MODELS:
        source = "timm" if model.startswith("pvt") else "torchvision"
        cam = ["GradCAM"] if source == "timm" else ["GradCAM", "GuidedBackprop"]
        for group, methods in (("cam", cam), ("occlusion", ["Occlusion"])):
            for kind, count in (
                ("quantus", batches),
                ("focus", ["--n_mosaics", str(samples)]),
            ):
                prefix = f"{kind}_{group}"
                yield (
                    f"{prefix}.{model}",
                    f"evaluate_{kind}.py",
                    prefix,
                    [
                        "--model_name",
                        model,
                        "--model_source",
                        source,
                        "--explainers",
                        *methods,
                        *count,
                    ],
                )


def jobs(samples, batch_size, profile="full"):
    """Keep the original full run and partition only Occlusion's Quantus metrics."""
    if profile not in ("full", "fast", "slow"):
        raise ValueError(f"Unknown profile: {profile}")
    for job in _full_jobs(samples, batch_size):
        key, script, prefix, args = job
        if profile == "full":
            yield job
        elif prefix == "quantus_occlusion":
            option = "--skip-max-sensitivity" if profile == "fast" else "--only-max-sensitivity"
            yield f"{key}_{profile}", script, f"{prefix}_{profile}", [*args, option]
        elif profile == "fast":
            yield job


def output_name(samples, batch_size, profile):
    name = "full" if profile == "full" else "split"
    suffix = f"_bs{batch_size}" if batch_size != 20 else ""
    return f"{name}_{samples}{suffix}"


def common_args(key, batch_size, seed, dataset="imagenet"):
    if key == "cf_eps":
        dataset = "imagenette"
    return ["--dataset", dataset, "--batch_size", str(batch_size), "--seed", str(seed)]


def run_job(out, common, key, script, prefix, args):
    stem = prefix
    if "--model_name" in args:
        stem += "_model_name=" + args[args.index("--model_name") + 1]
    result = out / f"{stem}.pkl"
    run_id = prefix if key == "cf_eps" else key
    done = out / f"{run_id}.done"
    signature = shlex.join([script, *common, *args])
    if done.exists() and done.read_text().strip() != signature:
        raise ValueError("Incompatible run settings. Use a fresh --out directory.")
    if done.exists() and result.is_file():
        logging.info("SKIP %s", key)
        return

    # Keep partial attempts separate from the notebook's completed results.
    work = Path(mkdtemp(prefix=f"{key}-", dir=out / "attempts"))
    log = out / f"{key}.log"
    cmd = [
        sys.executable,
        "-u",
        script,
        "--output_file",
        str(work / prefix),
        *common,
        *args,
    ]
    logging.info("START %s | log %s | checkpoints %s", key, log, work)
    with log.open("a") as stream:
        print("\n$", shlex.join(cmd), file=stream, flush=True)
        subprocess.run(
            cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True
        )

    checkpoint = work / result.name
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise RuntimeError(f"Missing result: {checkpoint}")
    # Preserve pre-existing results, including runs made from the notebook.
    for path in [*work.glob("*.csv"), checkpoint]:
        dest = out / path.name
        if dest.exists():
            shutil.copy2(dest, work / ("previous_" + path.name))
        path.replace(dest)
    done.write_text(signature + "\n")
    logging.info("DONE %s", key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--profile", choices=["full", "fast", "slow"], default="full",
        help="fast excludes Occlusion MaxSensitivity, slow runs only that metric. "
        "Both use split_N. The original full run uses full_N.",
    )
    args = parser.parse_args()
    if args.samples < 1 or args.batch_size < 1 or args.samples % args.batch_size:
        parser.error("Use positive values and a sample count divisible by batch size.")
    name = output_name(args.samples, args.batch_size, args.profile)
    out = (args.out or ROOT / "results" / "rebuttal" / name).resolve()
    (out / "attempts").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(out / "run.log"), logging.StreamHandler()],
    )
    failed = []
    for job in jobs(args.samples, args.batch_size, args.profile):
        try:
            run_job(out, common_args(job[0], args.batch_size, 314), *job)
        except Exception:
            failed.append(job[0])
            logging.exception("FAILED %s | see %s/%s.log", job[0], out, job[0])
    if failed:
        logging.error("Failed jobs: %s", ", ".join(failed))
        return 1
    logging.info("All jobs complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
