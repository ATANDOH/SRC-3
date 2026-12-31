"""ClarityCore prompt compression."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .utils import extract_cues


def build_vectorizer(texts, min_df: int = 1) -> TfidfVectorizer:
    """Fit a TF-IDF vectorizer for ClarityCore compression."""
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=min_df)
    vec.fit([str(t) for t in texts])
    return vec


def compress_text(text: str, vec: TfidfVectorizer, top_k: int = 8) -> Tuple[str, float]:
    """Compress one exemplar and return compressed text plus token compression ratio."""
    text = str(text)
    orig_len = max(len(text.split()), 1)
    X = vec.transform([text])
    feats = np.array(vec.get_feature_names_out())
    scores = X.toarray()[0]
    nz = scores != 0
    if not nz.any():
        terms = []
    else:
        k = min(top_k, int(nz.sum()))
        idx = np.argpartition(scores, -k)[-k:]
        idx = idx[np.argsort(-scores[idx])]
        terms = feats[idx].tolist()
    tokens = list(dict.fromkeys(extract_cues(text) + terms))
    compressed = " ".join(tokens)
    comp_len = max(len(compressed.split()), 1)
    return compressed, comp_len / orig_len


def build_prompt(examples: List[Tuple[str, str]], vec: TfidfVectorizer, labels: List[str], top_k: int = 8, level: str = "document") -> Tuple[str, float]:
    """Build compressed few-shot prompt and return prompt-level compression ratio."""
    if level == "aspect":
        header = "You are an aspect-based sentiment analysis model.\n"
    elif level == "sentence":
        header = "You are a sentence-level sentiment analysis model.\n"
    else:
        header = "You are a sentiment analysis model.\n"
    original = header + "".join([f"Review: {t}\nSentiment: {y}\n" for t, y in examples])
    prompt = header
    ratios = []
    for text, label in examples:
        compressed, ratio = compress_text(text, vec, top_k=top_k)
        prompt += f"Review: {compressed}\nSentiment: {label}\n"
        ratios.append(ratio)
    prompt += f"\nReturn exactly one label from: {', '.join(labels)}.\n"
    # Character-level prompt ratio is more stable for prompt accounting including structural tokens.
    prompt_ratio = len(prompt) / max(len(original), 1)
    exemplar_ratio = float(np.mean(ratios)) if ratios else prompt_ratio
    return prompt, min(max(prompt_ratio, 0.0), max(exemplar_ratio, prompt_ratio))
