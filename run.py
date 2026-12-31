"""Entry point for SR-C3 experiments."""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd
import yaml

from src.data_loader import load_all_datasets
from src.evaluation import evaluate_dataset
from src.utils import ensure_dir, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Run SR-C3 experiments.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML configuration file.")
    parser.add_argument("--k-shot", type=int, default=None, help="Override k-shot value in config.")
    parser.add_argument("--lambda-reward", type=float, default=None, help="Override reward lambda in config.")
    parser.add_argument("--no-remote", action="store_true", help="Disable OpenAI-compatible remote inference and use local zero-shot fallback.")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if args.k_shot is not None:
        config["k_shot"] = args.k_shot
    if args.lambda_reward is not None:
        config["lambda_reward"] = args.lambda_reward
    if args.no_remote:
        config["allow_remote"] = False

    set_seed(int(config.get("random_seed", 42)))
    results_dir = config.get("results_dir", "results")
    ensure_dir(results_dir)

    datasets = load_all_datasets(config)
    print("Loaded datasets:", {k: len(v) for k, v in datasets.items()})

    all_metrics = []
    for name, df in datasets.items():
        metrics = evaluate_dataset(df, name, config)
        all_metrics.append(metrics)

    all_df = pd.DataFrame(all_metrics)
    all_df.to_csv(os.path.join(results_dir, "all_dataset_metrics.csv"), index=False)
    with open(os.path.join(results_dir, "all_dataset_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(all_metrics, fh, indent=2)
    print(f"\nDone. Results saved in: {results_dir}")


if __name__ == "__main__":
    main()
