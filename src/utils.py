"""Utility functions for SR-C3."""
from __future__ import annotations

import os
import random
from typing import Iterable, List

import numpy as np
import torch
from numpy.linalg import norm

NEGATORS = {"no", "not", "never", "none", "nobody", "nothing", "nowhere", "neither", "nor", "n't", "hardly", "scarcely", "barely"}
INTENSIFIERS = {"very", "so", "extremely", "highly", "really", "too", "incredibly", "totally", "absolutely", "quite", "pretty"}
POS_EMOJI = {":)", ":-)", "😊", "😁", "😍", "👍", "❤️"}
NEG_EMOJI = {":(", ":-(", "😞", "😡", "👎", "💔"}

DOC_BIN = ["negative", "positive"]
SENT_FIVE = ["very negative", "negative", "neutral", "positive", "very positive"]
TRI = ["negative", "positive", "neutral"]


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Numerically stable cosine similarity."""
    return float(np.dot(a, b) / ((norm(a) + 1e-8) * (norm(b) + 1e-8)))


def extract_cues(text: str) -> List[str]:
    """Keep sentiment-critical lexical cues during compression."""
    raw = str(text)
    s = raw.lower()
    cues: List[str] = []
    toks = s.replace("!", " ! ").split()
    for token in toks:
        if token in NEGATORS or token in INTENSIFIERS:
            cues.append(token)
    if any(x in raw for x in POS_EMOJI):
        cues.append("[pos_emoji]")
    if any(x in raw for x in NEG_EMOJI):
        cues.append("[neg_emoji]")
    if "!" in raw:
        cues.append("!")
    if any(tok in s for tok in ["star", "stars", "/5", "/10"]):
        cues.append("[rating]")
    return list(dict.fromkeys(cues))


def parse_aspect_from_text(text: str) -> str:
    """Extract aspect from text formatted as '... [Aspect: aspect]' if present."""
    if "[Aspect:" not in str(text):
        return ""
    try:
        tail = str(text).split("[Aspect:", 1)[1].split("]", 1)[0]
        return tail.split(":", 1)[1].strip() if ":" in tail else tail.strip()
    except Exception:
        return ""


def labels_for_level(level: str) -> List[str]:
    """Canonical labels for each task level."""
    if level == "document":
        return DOC_BIN
    if level == "sentence":
        return SENT_FIVE
    return TRI


def candidate_labels_from_series(labels: Iterable[str]) -> List[str]:
    """Infer a stable candidate label order from observed labels."""
    labs = sorted({str(x).strip().lower() for x in labels})
    s = set(labs)
    if s.issubset(set(DOC_BIN)):
        return DOC_BIN
    if s.issuperset(set(SENT_FIVE)):
        return SENT_FIVE
    if s == set(TRI):
        return TRI
    ordered = [x for x in (SENT_FIVE + DOC_BIN + TRI) if x in s]
    return ordered or labs


def infer_level(level_name: str) -> str:
    if level_name.startswith("document"):
        return "document"
    if level_name.startswith("sentence"):
        return "sentence"
    return "aspect"


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
