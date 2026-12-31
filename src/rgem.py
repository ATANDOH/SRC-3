"""Reward-Guided Exemplar Memory (RGEM)."""
from __future__ import annotations

from typing import Dict


class RGEM:
    """Bounded reward memory with exponential moving average smoothing."""

    def __init__(self, max_size: int = 64, beta: float = 0.7):
        self.max_size = int(max_size)
        self.beta = float(beta)
        self.memory: Dict[int, float] = {}

    def update(self, idx: int, reward: float) -> None:
        """Update utility of an exemplar using EMA and prune to top-M."""
        idx = int(idx)
        prev = self.memory.get(idx, 0.0)
        self.memory[idx] = self.beta * prev + (1.0 - self.beta) * float(reward)
        if len(self.memory) > self.max_size:
            worst = min(self.memory, key=self.memory.get)
            del self.memory[worst]

    def get_reward(self, idx: int) -> float:
        """Return stored utility, or zero for unseen exemplars."""
        return float(self.memory.get(int(idx), 0.0))
