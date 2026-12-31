"""LLM and zero-shot inference utilities."""
from __future__ import annotations

import os
import time
from typing import List, Tuple

import torch
from transformers import pipeline

from .utils import parse_aspect_from_text

_zs_model = None


def _parse_label(raw: str, labels: List[str]) -> str:
    text = (raw or "").strip().lower()
    for lab in sorted(labels, key=len, reverse=True):
        if lab.lower() in text:
            return lab.lower()
    return labels[0].lower()


def _chat_complete(messages, model: str = "gpt-4o-mini", max_tokens: int = 10, temperature: float = 0.0, timeout: int = 60) -> str:
    """OpenAI-compatible chat completion. Uses OPENAI_API_KEY if available."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_API_BASE", "").strip() or None
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; using local zero-shot fallback.")
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url)
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
    )
    return response.choices[0].message.content or ""


def _get_zero_shot_model(model_name: str = "facebook/bart-large-mnli"):
    global _zs_model
    if _zs_model is None:
        device = 0 if torch.cuda.is_available() else -1
        _zs_model = pipeline("zero-shot-classification", model=model_name, framework="pt", device=device)
    return _zs_model


def infer(text: str, prompt: str, labels: List[str], level: str, model_name: str = "gpt-4o-mini", allow_remote: bool = True) -> Tuple[str, float, str]:
    """Infer one label. Uses remote LLM if configured; otherwise local zero-shot fallback."""
    start = time.time()
    if allow_remote and os.getenv("OPENAI_API_KEY", "").strip():
        try:
            raw = _chat_complete(
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"Review: {text}\nSentiment:"},
                ],
                model=model_name,
                max_tokens=10,
                temperature=0,
            )
            return _parse_label(raw, labels), time.time() - start, "remote"
        except Exception as exc:
            print(f"[warning] Remote inference failed; falling back to local zero-shot. Reason: {exc}")
    zs = _get_zero_shot_model()
    aspect = parse_aspect_from_text(text)
    hypothesis = f"The sentiment expressed toward the aspect '{aspect or 'overall'}' is {{}}."
    result = zs(text, candidate_labels=labels, hypothesis_template=hypothesis, multi_label=False)
    return result["labels"][0].lower(), time.time() - start, "local_zero_shot"
