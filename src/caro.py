"""Cost-Aware Reward Optimization (CARO)."""
from __future__ import annotations


def compute_reward(true_label: str, predicted_label: str, compression_ratio: float, lambda_r: float = 0.1) -> float:
    """Compute R_t = 1[y_hat=y] - lambda * R_c."""
    accuracy_reward = 1.0 if str(predicted_label).lower() == str(true_label).lower() else 0.0
    return accuracy_reward - float(lambda_r) * float(compression_ratio)
