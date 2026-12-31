# SR-C³: Cost-Aware Few-Shot Prompt Optimization

Official implementation of the paper:

**Less is more: Adaptive prompt compression and exemplar selection for efficient few-shot sentiment analysis**  
Peter Atandoh, Yongkang Li, Weikang Guo, Jinyu Guo, Jie Zou  
*Expert Systems with Applications*, 2026.

SR-C³ is a cost-aware few-shot sentiment analysis framework that combines semantic exemplar selection, reward-guided memory, and prompt compression for efficient LLM-based inference.

![SR-C3 Framework](figures/framework.png)

## Architecture

```mermaid
flowchart LR
    D["Labeled examples"] --> A["ASC<br/>Semantic exemplar selection"]
    A --> C["ClarityCore<br/>TF-IDF prompt compression"]
    C --> P["Few-shot prompt"]
    X["Input review or sentence"] --> L["LLM inference"]
    P --> L
    L --> Y["Predicted sentiment"]
    Y --> R["CARO<br/>Correctness and compression reward"]
    R --> M["RGEM<br/>Reward-guided exemplar memory"]
    M -. "selection feedback" .-> A
```

## Highlights

- **ASC**: Semantic Adaptive Clustering for diverse exemplar selection.
- **RGEM**: Reward-Guided Exemplar Memory with temporal smoothing.
- **ClarityCore**: Deterministic TF-IDF prompt compression.
- **CARO**: Cost-Aware Reward Optimization balancing accuracy and compression.
- Supports document-, sentence-, and aspect-level sentiment tasks.

## Repository Structure

```text
SR-C3/
├── src/                  # Core implementation
├── configs/              # Experiment configuration
├── datasets/             # Dataset source links and local data paths
├── examples/             # Minimal usage example
├── figures/              # Framework figure
├── results/              # Generated outputs
├── run.py                # Main entry point
├── reproduce_results.py  # Multi-shot reproduction helper
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/SR-C3.git
cd SR-C3
pip install -r requirements.txt
```

A Conda environment is also provided:

```bash
conda env create -f environment.yml
conda activate sr-c3
```

## Quick Start

After obtaining and preparing the datasets listed in [datasets/README.md](datasets/README.md), run:

```bash
python run.py --no-remote
```

The `--no-remote` flag uses the local zero-shot fallback and does not require an API key. Dataset files must be prepared at the paths in `configs/config.yaml`.

To use an OpenAI-compatible remote LLM:

```bash
export OPENAI_API_KEY="your_api_key_here"
python run.py
```

Optional proxy/base URL:

```bash
export OPENAI_API_BASE="https://your-proxy-url/v1"
```

## Datasets

This repository does not redistribute dataset samples. Original sources, citation details, expected schemas, and preparation notes are listed in [datasets/README.md](datasets/README.md). Place prepared CSV files under `datasets/processed/` and update `configs/config.yaml` as needed.

Supported dataset types:

| Level | Examples |
|---|---|
| Document-level | IMDb, Amazon |
| Sentence-level | SST-2, SST-5 |
| Aspect-level | Restaurant, Laptop |

Expected schemas are flexible. The loaders accept common columns such as:

- Document/Sentence: `review`, `text`, or `sentence`; label columns such as `label`, `sentiment`, or `polarity`.
- Aspect: `text`, `aspect`, and `sentiment`/`polarity`.

## Running Experiments

Default run:

```bash
python run.py
```

Override the number of shots:

```bash
python run.py --k-shot 2
```

Override the reward weight:

```bash
python run.py --lambda-reward 0.3
```

Run multiple shot settings:

```bash
python reproduce_results.py
```

## Outputs

Results are written to `results/`:

- `all_dataset_metrics.csv`
- `all_dataset_metrics.json`
- per-dataset prediction files
- per-dataset metric files
- classification reports
- confusion matrices
- metric bar plots

## Method Summary

The SR-C³ pipeline follows:

```text
ASC → ClarityCore → LLM Inference → CARO → RGEM → ASC
```

where the reward is defined as:

```text
R_t = 1[y_hat = y] - lambda * R_c
```

with `R_c` denoting the compression ratio.

## Citation

```bibtex
@article{atandoh2026less,
  title={Less is more: Adaptive prompt compression and exemplar selection for efficient few-shot sentiment analysis},
  author={Atandoh, Peter and Li, Yongkang and Guo, Weikang and Guo, Jinyu and Zou, Jie},
  journal={Expert Systems with Applications},
  pages={132138},
  year={2026},
  publisher={Elsevier}
}
```

## License

This project is released under the MIT License.

## Contact

For questions, please contact the corresponding authors or open an issue on GitHub.
