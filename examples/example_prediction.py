"""Minimal example: run SR-C3 on the sample IMDb dataset."""
import yaml

from src.data_loader import load_document_dataset
from src.evaluation import evaluate_dataset

with open("configs/config.yaml", "r", encoding="utf-8") as fh:
    config = yaml.safe_load(fh)

config["allow_remote"] = False  # keeps the example runnable without an API key
config["datasets"] = {"imdb": "datasets/sample/imdb_sample.csv"}

df = load_document_dataset("datasets/sample/imdb_sample.csv", max_samples=10, seed=42)
evaluate_dataset(df, "document_imdb_example", config)
