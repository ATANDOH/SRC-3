"""Convenience script for running SR-C3 across common shot settings."""
from __future__ import annotations

import copy
import os

import pandas as pd
import yaml

from src.data_loader import load_all_datasets
from src.evaluation import evaluate_dataset
from src.utils import ensure_dir, set_seed


def main():
    with open("configs/config.yaml", "r", encoding="utf-8") as fh:
        base_config = yaml.safe_load(fh)
    shots = base_config.get("reproduce_shots", [1, 2, 4, 5, 10, 20])
    all_rows = []
    for k in shots:
        config = copy.deepcopy(base_config)
        config["k_shot"] = int(k)
        config["results_dir"] = os.path.join(base_config.get("results_dir", "results"), f"{k}_shot")
        ensure_dir(config["results_dir"])
        set_seed(int(config.get("random_seed", 42)))
        datasets = load_all_datasets(config)
        for name, df in datasets.items():
            metrics = evaluate_dataset(df, f"{name}_{k}-shot", config)
            metrics["k_shot"] = k
            all_rows.append(metrics)
    out_dir = base_config.get("results_dir", "results")
    ensure_dir(out_dir)
    pd.DataFrame(all_rows).to_csv(os.path.join(out_dir, "reproduced_summary.csv"), index=False)
    print(f"Reproduction summary saved to {out_dir}/reproduced_summary.csv")


if __name__ == "__main__":
    main()
