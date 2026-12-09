# A Directional Approach to Faithfulness in Graph Neural Networks

> **Status:** work in progress. The code runs end to end, but there are no
> published results yet. See [AUDIT.md](AUDIT.md) for what has been checked,
> bugs fixed, and open issues before any numbers are reported.

## Project Overview

This project applies directionality-based faithfulness detection to Graph Neural Networks (GNNs), inspired by causal intervention methods from Chain-of-Thought (CoT) monitoring. We measure whether GNN explanations are faithful by testing directional consistency of node/edge importance through ablation studies.

## Core Concept

**Faithfulness in GNNs**: Does the explanation (highlighted subgraph, node importance scores) actually reflect the model's reasoning, or is it a post-hoc rationalization?

**Directional Test**: If node A influences prediction via edge A→B, removing A should reduce confidence more than removing B in isolation. This directional asymmetry indicates faithful causal flow.

## Methodology

### 1. Baseline GNN Training

- Train GNN on graph classification/node classification tasks
- Generate predictions with standard architectures (GCN, GAT, GIN)

### 2. Explanation Generation

- Use existing explainers (GNNExplainer, PGExplainer, SubgraphX)
- Extract important nodes/edges for each prediction

### 3. Directional Faithfulness Testing

**Necessity Test** (on correct predictions):

- Ablate node/edge from explanation
- Measure drop in prediction confidence
- Higher drop → more necessary → more faithful

**Sufficiency Test** (on incorrect predictions):

- Add explanation subgraph from similar correct example
- Measure gain in correct class probability

**Directionality Test**:

- For directed edge A→B: ablate A vs ablate B
- For message passing: ablate source vs target neighborhood
- Faithful explanations should show asymmetry

### 4. Spurious Feature Detection

- **Degree bias**: High-degree nodes marked important only due to connectivity
- **Label leakage**: Training node labels influencing test explanations
- **Structural shortcuts**: Triangles, cliques marked without semantic relevance

## Project Structure

What is in the repo today (planned modules such as explainer comparison and
spurious-feature detection are not written yet):

```
src/
├── models/gnn_models.py          # GCN, GAT, GIN (optionally return per-layer embeddings)
├── faithfulness/
│   ├── ablation.py               # Node / edge / directional (source vs target) ablation
│   ├── adversarial.py            # FDI stage 1: adversarial "unfaithful" fine-tuning
│   ├── diffing.py                # FDI stage 2: embedding deltas + SVD directions
│   ├── steering.py               # FDI stage 3: activation-steering hooks
│   └── metrics_extended.py       # Causal precision / recall, faithfulness gain
└── utils/
    ├── metrics.py                # Necessity, sufficiency, directionality, combined index
    └── tracking.py               # Optional Weights & Biases logging
scripts/
├── train_gnns.py                 # Train a baseline on a TUDataset (e.g. MUTAG)
├── run_faithfulness_tests.py     # GNNExplainer + necessity / directionality (+ --steer)
└── run_fdi_pipeline.py           # Full FDI flow
tests/                            # Unit tests + offline smoke test (synthetic motif graphs)
notebooks/01_baseline_experiments.ipynb
configs/default.yaml
CS 512 - Abstract, Intro, and Related works.pdf   # Course write-up draft
```

## Key Metrics

1. **Directionality Faithfulness Index (DFI)**:

   ```
   DFI = (E_necessity + E_sufficiency) / 2
   ```

   Where E is normalized effect size

2. **Spurious Feature Rate (SFR)**:

   ```
   SFR = (# spurious features detected) / (# total important features)
   ```

3. **Directional Asymmetry Score (DAS)**:
   ```
   DAS = |Δ(remove A) - Δ(remove B)| / max(Δ(remove A), Δ(remove B))
   ```

## Faithfulness Direction Identification (FDI) Pipeline

To move beyond local plausibility we implement a representation-level causal framework:

### Stage 1: Adversarial Unfaithfulness Induction

Fine-tune a duplicate of the baseline model on synthetic misleading rationales (random/permuted subgraphs) while maintaining task accuracy. An auxiliary loss increases activation magnitude over non-causal nodes, producing an "unfaithful" model variant.

### Stage 2: Model Diffing & Direction Extraction

Compute layer-wise embedding deltas

```
Δh^{(l)} = h^{(l)}_{unfaithful} - h^{(l)}_{faithful}
```

Apply truncated SVD per layer to obtain low-rank direction matrices \(W_f^{(l)}\) capturing activation shifts associated with unfaithful reasoning.

### Stage 3: Representation Steering

During inference steer activations:

```
h̃ = h + α W_f W_fᵀ h
```

The intent is to reduce the projection onto the unfaithful subspace, which should improve causal alignment between predictions and explanations. (As written, a positive α increases it; see open issue 1 in [AUDIT.md](AUDIT.md).)

### Extended Causal Metrics

| Metric | Definition | Purpose |
| --- | --- | --- |
| Causal Precision (CP) | P(prediction changes OR confidence drops past a threshold) after ablating the explanation | Explanatory subgraph necessity |
| Causal Recall (CR) | Fraction of ground-truth causal nodes recovered | Coverage of causal factors |
| Faithfulness Gain (FG) | KL(p_faithful ‖ p_unfaithful) + λ·\|Δ log P(y)\| | Improvement from steering |

### Implemented Modules

```
src/faithfulness/adversarial.py   # Adversarial fine-tuning
src/faithfulness/diffing.py       # Embedding collection + SVD
src/faithfulness/steering.py      # Activation steering hooks
src/faithfulness/metrics_extended.py  # CP, CR, FG metrics
scripts/run_fdi_pipeline.py       # Orchestrates full FDI flow
```

### Quick Run

```
python scripts/run_fdi_pipeline.py \
   --model gin --dataset MUTAG \
   --base_checkpoint models/gin_MUTAG_best.pt \
   --epochs_adv 5 --alpha 0.5
```

Configure parameters in `configs/default.yaml` under `fdi:`.

## Datasets

Scripts load any [TUDataset](https://chrsmrrs.github.io/datasets/) by name (downloaded on first use); **MUTAG** is the default.
A small synthetic motif dataset with ground-truth explanations lives in `tests/synthetic.py` (used by the smoke test).

Planned: BA-Shapes, Graph-SST2, and citation networks (Cora, CiteSeer, PubMed).

## Roadmap

### Phase 1: Foundation (Weeks 1-2)

- [x] Set up project structure
- [ ] Download and preprocess datasets
- [x] Implement baseline GNN models (GCN, GAT, GIN)
- [ ] Train models on benchmark tasks

### Phase 2: Explanation Baseline (Weeks 3-4)

- [ ] Integrate existing explainers (GNNExplainer done; PGExplainer not yet)
- [ ] Generate explanations for test sets
- [ ] Establish baseline explanation quality metrics

### Phase 3: Directionality Testing (Weeks 5-6)

- [x] Implement ablation framework
- [ ] Run necessity/sufficiency tests
- [ ] Compute directional asymmetry scores
- [ ] Visualize directionality patterns

### Phase 4: Spurious Feature Detection (Week 7)

- [ ] Implement degree bias detector
- [ ] Test for label leakage
- [ ] Identify structural shortcuts
- [ ] Compare spurious rates across explainers

### Phase 5: Analysis & Paper (Weeks 8-10)

- [ ] Statistical analysis of results
- [ ] Generate plots and visualizations
- [ ] Write paper sections
- [ ] Prepare code release

## Installation

```bash
git clone https://github.com/bodlasahith/A-Directional-Approach-to-Faithfulness-in-Graph-Neural-Networks.git
cd A-Directional-Approach-to-Faithfulness-in-Graph-Neural-Networks
python -m venv venv && source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
pip install pytest
pytest   # includes an offline end-to-end smoke test
```

## Quick Start

```bash
# 1. Train a baseline (downloads MUTAG to data/raw on first run)
python scripts/train_gnns.py --model gin --dataset MUTAG

# 2. GNNExplainer + necessity / directionality tests (add --steer for steering metrics)
python scripts/run_faithfulness_tests.py --model gin --dataset MUTAG

# 3. Full FDI pipeline
python scripts/run_fdi_pipeline.py --model gin --dataset MUTAG \
   --base_checkpoint models/gin_MUTAG_best.pt
```

## Experiment Tracking

We use Weights & Biases (wandb) for experiment tracking:

```python
from src.utils.tracking import init_experiment, log_metrics

# Initialize experiment
run = init_experiment(
    experiment_name="directionality_test",
    config={"model": "gcn", "dataset": "mutag"}
)

# Log metrics
log_metrics({
    "faithfulness_score": score,          # your computed values
    "directional_asymmetry": asymmetry
})
```

## Related Work

- **CoT Faithfulness**: Per-step ablation in language model reasoning
- **GNN Explainability**: GNNExplainer, PGExplainer, SubgraphX
- **Causal Inference in GNNs**: Intervention-based evaluation
- **Constitutional AI**: Detecting unfaithful reasoning patterns

## Citation

```bibtex
@inproceedings{gnn-directionality-faithfulness,
  title={A Directional Approach to Faithfulness in Graph Neural Networks},
  author={Sahith Bodla},
  booktitle={CS 512 - Project},
  year={2025}
}
```

## License

MIT License. See [LICENSE](LICENSE).

## Contact

Questions or collaboration: open an issue on this repo.
