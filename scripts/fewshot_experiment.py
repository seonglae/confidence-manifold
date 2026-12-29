#!/usr/bin/env python
"""
Label efficiency experiment: AUC of the centroid detector by number of labeled answers.

Usage:
    python scripts/fewshot_experiment.py --model qwen2-7b --layer 20
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

from confidence_manifold import Extractor, fewshot_evaluation, load_dataset, load_model
from confidence_manifold.data import to_arrays

MODELS = {
    "gpt2": "gpt2",
    "gpt2-medium": "gpt2-medium",
    "gpt2-large": "gpt2-large",
    "qwen2-1.5b": "Qwen/Qwen2-1.5B-Instruct",
    "qwen2-7b": "Qwen/Qwen2-7B-Instruct",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "llama-1b": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3b": "meta-llama/Llama-3.2-3B-Instruct",
    "gemma-2b": "google/gemma-2-2b-it",
}


def run_experiment(
    model_name: str,
    layer: int | None = None,
    dataset_name: str = "truthfulqa",
    max_samples: int = 817,
    output_dir: str = "experiments",
):
    """Run label efficiency experiment."""
    model_path = MODELS.get(model_name, model_name)
    model, tokenizer = load_model(model_path)
    extractor = Extractor(model, tokenizer)
    if layer is None:
        layer = int(extractor.num_layers * 0.75)

    samples = load_dataset(dataset_name, max_samples=max_samples)
    questions, answers, labels, groups = to_arrays(samples)
    X = np.stack([
        extractor.extract_layer(q, a, layer).cpu().float().numpy()
        for q, a in tqdm(zip(questions, answers), total=len(questions), desc=f"Extracting L{layer}")
    ])

    results = fewshot_evaluation(X, np.array(labels, dtype=int), np.array(groups))
    print(f"\n{model_name}, layer {layer}/{extractor.num_layers}, {dataset_name}, {len(samples)} answers")
    for n, r in results.items():
        print(f"  {n:>3} labels: AUC = {r['mean_auc']:.3f} ± {r['std_auc']:.3f}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / f"{timestamp}_fewshot_{model_name}_{dataset_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "results.json", "w") as f:
        json.dump({"model": model_path, "layer": layer, "dataset": dataset_name, "fewshot": results}, f, indent=2)
    print(f"\nResults saved to {run_dir}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Run label efficiency experiment")
    parser.add_argument("--model", type=str, default="gpt2", help=f"One of {', '.join(MODELS)}, or a HuggingFace name")
    parser.add_argument("--layer", type=int, help="Layer index (default: 75%% depth)")
    parser.add_argument("--dataset", type=str, default="truthfulqa")
    parser.add_argument("--samples", type=int, default=817)
    parser.add_argument("--output", type=str, default="experiments")
    args = parser.parse_args()

    run_experiment(args.model, args.layer, args.dataset, args.samples, args.output)


if __name__ == "__main__":
    main()
