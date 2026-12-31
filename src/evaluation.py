"""Evaluation pipeline for SR-C3."""
from __future__ import annotations

import json
import os
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .asc import ASCManager
from .caro import compute_reward
from .claritycore import build_prompt, build_vectorizer
from .inference import infer
from .utils import candidate_labels_from_series, ensure_dir, infer_level


def evaluate_dataset(df: pd.DataFrame, level_name: str, config: dict) -> Dict[str, float]:
    """Evaluate SR-C3 on one dataset."""
    level = infer_level(level_name)
    labels = candidate_labels_from_series(df["sentiment"])
    k_shot = int(config.get("k_shot", 5))
    lambda_r = float(config.get("lambda_reward", 0.1))
    top_k = int(config.get("compression_topk", 8))
    results_dir = config.get("results_dir", "results")
    model_name = config.get("llm_model", "gpt-4o-mini")
    allow_remote = bool(config.get("allow_remote", True))
    ensure_dir(results_dir)

    print(f"\n===== {level_name.upper()} | {len(df)} samples | k={k_shot} =====")
    print("Gold label distribution:", df["sentiment"].value_counts().to_dict())

    vectorizer = build_vectorizer(df["text_with_aspect"].astype(str).tolist())
    asc = ASCManager(
        df,
        model_path=config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
        max_memory=int(config.get("max_buffer", 64)),
        beta=float(config.get("memory_beta", 0.7)),
        seed=int(config.get("random_seed", 42)),
    )

    preds, trues = [], []
    compressions, rewards, latencies, costs, modes = [], [], [], [], []

    for _, row in df.iterrows():
        text = str(row["text_with_aspect"])
        true_label = str(row["sentiment"]).lower()
        examples = asc.select(k=k_shot)
        prompt, comp_ratio = build_prompt(examples, vectorizer, labels, top_k=top_k, level=level)
        pred, latency, mode = infer(text, prompt, labels, level, model_name=model_name, allow_remote=allow_remote)
        reward = compute_reward(true_label, pred, comp_ratio, lambda_r=lambda_r)
        asc.observe_feedback(text, reward)
        preds.append(pred)
        trues.append(true_label)
        compressions.append(comp_ratio)
        rewards.append(reward)
        latencies.append(latency)
        costs.append(latency * float(config.get("cost_per_second", 0.002)))
        modes.append(mode)

    acc = accuracy_score(trues, preds)
    macro_f1 = f1_score(trues, preds, labels=labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(trues, preds, labels=labels, average="weighted", zero_division=0)

    metrics = {
        "dataset": level_name,
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "compression": float(np.mean(compressions)),
        "reward": float(np.mean(rewards)),
        "latency_sec": float(np.mean(latencies)),
        "cost_proxy": float(np.mean(costs)),
        "remote_rate": float(np.mean([m == "remote" for m in modes])),
    }
    print(json.dumps(metrics, indent=2))

    # Save predictions and metrics
    safe_name = level_name.replace("/", "_")
    pred_df = df.copy()
    pred_df["prediction"] = preds
    pred_df["compression"] = compressions
    pred_df["reward"] = rewards
    pred_df["latency_sec"] = latencies
    pred_df["mode"] = modes
    pred_df.to_csv(os.path.join(results_dir, f"{safe_name}_predictions.csv"), index=False)

    pd.DataFrame([metrics]).to_csv(os.path.join(results_dir, f"{safe_name}_metrics.csv"), index=False)
    with open(os.path.join(results_dir, f"{safe_name}_classification_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(classification_report(trues, preds, labels=labels, target_names=labels, zero_division=0))

    cm = confusion_matrix(trues, preds, labels=labels)
    plt.figure(figsize=(max(5, len(labels) * 1.4), 4.5))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{level_name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f"{safe_name}_confusion_matrix.png"), dpi=180)
    plt.close()

    metric_view = pd.DataFrame({"Metric": ["Accuracy", "Macro-F1", "Compression", "Reward", "Latency"], "Value": [acc, macro_f1, np.mean(compressions), np.mean(rewards), np.mean(latencies)]})
    plt.figure(figsize=(7, 4))
    sns.barplot(data=metric_view, x="Metric", y="Value")
    plt.title(f"{level_name} SR-C3 Metrics")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f"{safe_name}_metrics_barplot.png"), dpi=180)
    plt.close()
    return metrics
