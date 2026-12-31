"""Semantic Adaptive Clustering (ASC) for exemplar selection."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

from .rgem import RGEM
from .utils import cosine_sim


class ASCManager:
    """Novelty-weighted semantic clustering with reward-aware tie-breaking."""

    def __init__(self, df, model_path: str, max_memory: int = 64, beta: float = 0.7, seed: int = 42):
        self.texts = df["text_with_aspect"].astype(str).tolist()
        self.labels = df["sentiment"].astype(str).str.lower().tolist()
        self.seed = int(seed)
        self.model = SentenceTransformer(model_path)
        self.embeddings = self.model.encode(self.texts, normalize_embeddings=True)
        self.mean_vec = np.mean(self.embeddings, axis=0)
        novelty = 1.0 - np.array([cosine_sim(e, self.mean_vec) for e in self.embeddings])
        self.weights = np.clip(novelty, 0.0, 1.0)
        self.emb_weighted = (self.embeddings.T * (self.weights + 1e-8)).T
        self.rgem = RGEM(max_size=max_memory, beta=beta)

    def select(self, k: int = 5) -> List[Tuple[str, str]]:
        """Select k exemplars using KMeans prototypes and RGEM tie-breaking."""
        if len(self.texts) <= k:
            idxs = list(range(len(self.texts)))
        else:
            km = KMeans(n_clusters=min(k, len(self.texts)), random_state=self.seed, n_init="auto")
            km.fit(self.emb_weighted)
            idxs = []
            for cluster_id in range(km.n_clusters):
                members = np.where(km.labels_ == cluster_id)[0]
                if len(members) == 0:
                    continue
                dists = np.linalg.norm(self.emb_weighted[members] - km.cluster_centers_[cluster_id], axis=1)
                order = np.argsort(dists)
                best = int(members[order[0]])
                best_dist = float(dists[order[0]])
                best_reward = self.rgem.get_reward(best)
                for m, d in zip(members[order], dists[order]):
                    r = self.rgem.get_reward(int(m))
                    if abs(float(d) - best_dist) < 1e-6 and r > best_reward:
                        best = int(m)
                        best_reward = r
                idxs.append(best)
        return [(self.texts[i], self.labels[i]) for i in idxs[:k]]

    def observe_feedback(self, text: str, reward: float) -> None:
        """Assign reward feedback to nearest exemplar candidate and update RGEM."""
        emb = self.model.encode([text], normalize_embeddings=True)[0]
        idx = int(np.argmax(self.embeddings @ emb))
        self.rgem.update(idx, reward)
