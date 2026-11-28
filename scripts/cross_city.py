#!/usr/bin/env python3
"""Run the ReAM leave-one-city-out protocol and report equal-weight task F1."""
import argparse
from contextlib import ExitStack
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory

from cross_city_manifest import CITIES, SOURCES, build_manifest

SCRIPTS = Path(__file__).resolve().parent
GRID = tuple(product((0.1, 0.2, 0.5, 1.0), (0.5, 1.0, 2.0)))
SEEDS = (13, 29, 47, 71, 101)


def run_script(name, *args):
    subprocess.run([sys.executable, str(SCRIPTS / name), *map(str, args)], check=True)


def validation_f1(checkpoint):
    import torch

    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    score = float(state["best_valid_f1"])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Invalid validation F1 {score} in {checkpoint}")
    return score


def run_fold(split, fold, config, seeds, fusion):
    """Select a single configuration per fold using pooled training-city validation F1."""
    fold.mkdir(parents=True, exist_ok=False)
    scores = []
    best = None
    best_score = -1.0
    with TemporaryDirectory(dir=fold) as work, ExitStack() as cleanup:
        work = Path(work)
        train, valid = work / "train.jsonl", work / "valid.jsonl"
        run_script("merge_jsonl.py", *split["train"], "--output", train)
        run_script("merge_jsonl.py", *split["valid"], "--output", valid)
        for beta, temperature in GRID:
            trial = TemporaryDirectory(dir=work)
            cleanup.callback(trial.cleanup)
            valid_scores = {}
            for seed in seeds:
                model = Path(trial.name) / f"seed_{seed}"
                run_script("train.py", "--train", train, "--valid", valid, "--config", config,
                           "--fusion", fusion, "--seed", seed, "--beta", beta,
                           "--temperature", temperature, "--output", model)
                valid_scores[seed] = validation_f1(model / "best.pt")
            score = mean(valid_scores.values())
            scores.append({"beta": beta, "temperature": temperature, "valid_f1": valid_scores,
                           "mean_valid_f1": score})
            if score > best_score:  # Equal scores retain the first pair in GRID order.
                if best is not None:
                    best.cleanup()
                best, best_score, selected = trial, score, scores[-1]
            else:
                trial.cleanup()

        models = fold / "models"
        Path(best.name).rename(models)

    test_f1 = {}
    for seed in seeds:
        model = models / f"seed_{seed}"
        result = model / "test_metrics.json"
        run_script("evaluate.py", "--data", split["test"], "--checkpoint", model / "best.pt",
                   "--output", result)
        test_f1[seed] = json.loads(result.read_text(encoding="utf-8"))["metrics"]["f1"]
    return {"grid": scores, "beta": selected["beta"], "temperature": selected["temperature"],
            "test_f1": summarize(test_f1)}


def summarize(by_seed):
    values = list(by_seed.values())
    return {"by_seed": by_seed, "mean": mean(values), "sample_sd": stdev(values) if len(values) > 1 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path, help="Prepared data laid out as SOURCE/CITY/SPLIT.jsonl")
    parser.add_argument("output", type=Path, nargs="?", default=Path("outputs/cross_city"))
    parser.add_argument("--config", type=Path, default=SCRIPTS.parent / "configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--fusion", choices=("reliability", "attention"), default="reliability")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    manifest = build_manifest(args.data_root.resolve())
    for name, split in manifest.items():
        if (args.output / name).exists():
            parser.error(f"fold output already exists: {args.output / name}")
        for path in (*split["train"], *split["valid"], split["test"]):
            if not Path(path).is_file():
                parser.error(f"missing split: {path}")
    tasks = {name: run_fold(split, args.output / name, args.config, args.seeds, args.fusion)
             for name, split in manifest.items()}
    cities = {}
    for city in CITIES:
        task_scores = [tasks[f"{source}/{city}"]["test_f1"]["by_seed"] for source in SOURCES]
        cities[city] = summarize({seed: mean(scores[seed] for scores in task_scores) for seed in args.seeds})
    overall = summarize({seed: mean(city["by_seed"][seed] for city in cities.values()) for seed in args.seeds})
    report = {"fusion": args.fusion, "seeds": args.seeds, "tasks": tasks, "city_macro_f1": cities,
              "overall_macro_f1": overall}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
