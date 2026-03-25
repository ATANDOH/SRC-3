# SRC-3

 SR-C³: Cost-Aware Few-Shot Prompt Optimization

🔍 Overview

SR-C³ is a unified framework for cost-aware few-shot sentiment analysis using large language models (LLMs).
It integrates exemplar selection, prompt compression, and reward-driven adaptation into a closed-loop inference-time optimization policy.

Key Components

ASC (Semantic Adaptive Clustering)
Selects semantically diverse exemplars using embedding-based clustering.

RGEM (Reward-Guided Exemplar Memory)
Maintains adaptive exemplar utility via reward feedback and temporal smoothing.

ClarityCore Compression
Performs TF-IDF-based semantic compression to reduce token usage while preserving sentiment cues.

CARO (Cost-Aware Reward Optimization)
Balances predictive accuracy and token efficiency: [R_t = \mathbf{1}[\hat{y}_t = y_t] - \lambda R_c^{(t)} ]

