"""Dataset loading utilities for document-, sentence-, and aspect-level sentiment datasets."""
from __future__ import annotations

from typing import Dict, Optional

import pandas as pd

DOC_BIN = {"negative", "positive"}
TRI = {"negative", "positive", "neutral"}
SST5 = ["very negative", "negative", "neutral", "positive", "very positive"]


def _coalesce_col(df: pd.DataFrame, candidates) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _sample(df: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    if max_samples and len(df) > max_samples:
        return df.sample(max_samples, random_state=seed).reset_index(drop=True)
    return df.reset_index(drop=True)


def _map_binary(v) -> str:
    s = str(v).strip().lower()
    if s in {"0", "neg", "negative", "-1"}:
        return "negative"
    if s in {"1", "pos", "positive", "+1"}:
        return "positive"
    if s.isdigit():
        return "negative" if int(s) <= 2 else "positive"
    return ""


def _map_3way(v) -> str:
    s = str(v).strip().lower()
    if s in {"0", "neg", "negative", "-1"}:
        return "negative"
    if s in {"1", "pos", "positive", "+1"}:
        return "positive"
    if s in {"2", "neutral", "neu", "0.5"}:
        return "neutral"
    return ""


def load_document_dataset(path: str, max_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    """Load a binary document-level dataset such as IMDb or Amazon."""
    df = pd.read_csv(path)
    text_col = _coalesce_col(df, ["review", "text", "sentence", "content", "reviewText", "document"])
    label_col = _coalesce_col(df, ["label", "sentiment", "polarity", "target", "overall"])
    if text_col is None or label_col is None:
        raise ValueError(f"Could not find text/label columns in {path}. Found {list(df.columns)}")
    out = pd.DataFrame({
        "text_with_aspect": df[text_col].astype(str) + " [Aspect: overall]",
        "sentiment": df[label_col].apply(_map_binary),
    })
    out = out[out["sentiment"].isin(DOC_BIN)]
    return _sample(out, max_samples, seed)


def load_sst5_dataset(path: str, max_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    """Load SST-5 as sentence-level five-class sentiment classification."""
    df = pd.read_csv(path)
    if not {"text", "sentiment"}.issubset(df.columns):
        df = pd.read_csv(path, sep="\t")
    text_col = _coalesce_col(df, ["text", "sentence", "review"])
    label_col = _coalesce_col(df, ["sentiment", "label", "polarity"])
    if text_col is None or label_col is None:
        raise ValueError(f"Could not find SST-5 text/label columns in {path}. Found {list(df.columns)}")

    def map_sst(v):
        try:
            i = int(v)
            if 0 <= i <= 4:
                return SST5[i]
        except Exception:
            s = str(v).strip().lower()
            mapping = {"vneg": "very negative", "vpos": "very positive", **{x: x for x in SST5}}
            return mapping.get(s, "")
        return ""

    out = pd.DataFrame({
        "text_with_aspect": df[text_col].astype(str).str.strip() + " [Aspect: overall]",
        "sentiment": df[label_col].apply(map_sst),
    })
    out = out[out["sentiment"].isin(SST5)]
    return _sample(out, max_samples, seed)


def load_sst2_dataset(path: str, max_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    """Load SST-2 as sentence-level binary sentiment classification."""
    return load_document_dataset(path, max_samples=max_samples, seed=seed)


def load_aspect_dataset(path: str, max_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    """Load aspect-level sentiment data with text, aspect, and sentiment/polarity columns."""
    df = pd.read_csv(path)
    text_col = _coalesce_col(df, ["text", "review", "sentence", "content"])
    aspect_col = _coalesce_col(df, ["aspect", "category", "target"])
    label_col = _coalesce_col(df, ["sentiment", "label", "polarity"])
    if text_col is None or aspect_col is None or label_col is None:
        raise ValueError(f"Could not find text/aspect/label columns in {path}. Found {list(df.columns)}")
    df = df.dropna(subset=[text_col, aspect_col, label_col]).copy()
    out = pd.DataFrame({
        "text_with_aspect": df[text_col].astype(str) + " [Aspect: " + df[aspect_col].astype(str) + "]",
        "sentiment": df[label_col].apply(_map_3way),
    })
    out = out[out["sentiment"].isin(TRI)]
    return _sample(out, max_samples, seed)


def load_all_datasets(config: dict) -> Dict[str, pd.DataFrame]:
    """Load all configured datasets."""
    max_samples = int(config.get("max_samples", 500))
    seed = int(config.get("random_seed", 42))
    paths = config["datasets"]
    datasets = {}
    if "imdb" in paths:
        datasets["document_imdb"] = load_document_dataset(paths["imdb"], max_samples, seed)
    if "amazon" in paths:
        datasets["document_amazon"] = load_document_dataset(paths["amazon"], max_samples, seed)
    if "sst2" in paths:
        datasets["sentence_sst2"] = load_sst2_dataset(paths["sst2"], max_samples, seed)
    if "sst5" in paths:
        datasets["sentence_sst5"] = load_sst5_dataset(paths["sst5"], max_samples, seed)
    if "restaurant" in paths:
        datasets["aspect_restaurant"] = load_aspect_dataset(paths["restaurant"], max_samples, seed)
    if "laptop" in paths:
        datasets["aspect_laptop"] = load_aspect_dataset(paths["laptop"], max_samples, seed)
    return datasets
