# A Directional Approach to Faithfulness in Graph Neural Networks

> **Status:** work in progress. The code runs end to end, but there are no
> published results yet. See [AUDIT.md](AUDIT.md) for what has been checked,
> bugs fixed, and open issues before any numbers are reported. Note: until
> 2026-12-20 the adversarial loss had no gradient (detached embeddings), so the
> MUTAG runs in AUDIT.md diffed a plain fine-tune, not an adversarial one.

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

**Control** (`run_fdi_pipeline.py --control`): the same fine-tune (same epochs, batches, optimizer) with the auxiliary loss off. Directions diffed from it show what fine-tuning alone moves; if they steer the same way as the FDI directions, the adversarial loss isn't what FDI captures. The pipeline prints the base / unfaithful / control test accuracy and the FDI-vs-control subspace overlap.

**Variance control and many seeds**: `run_fdi_pipeline.py --pca_baseline` also steers along the base model's own top principal components. `scripts/run_seeds.py --seeds 42 ... 51` runs train → FDI with the control and PCA baseline for each seed and prints mean ± std and per-seed win counts (FDI vs PCA, vs random, vs control). See AUDIT.md "Many seeds".

### Stage 2: Model Diffing & Direction Extraction

Compute layer-wise embedding deltas

```
Δh^{(l)} = h^{(l)}_{unfaithful} - h^{(l)}_{faithful}
```

Apply truncated SVD per layer to obtain low-rank direction matrices \(W_f^{(l)}\) capturing activation shifts associated with unfaithful reasoning.

### Stage 3: Representation Steering

During inference, steer the post-activation node embeddings (the same points the directions are extracted from), with P = W_f W_fᵀ:

```
remove  (default):  h̃ = h − α P h     # α = 1 projects the unfaithful subspace out
amplify:            h̃ = h + α P h
```

Running both (`--steer_mode both`) is the sanity check: if the direction is real, removing it and amplifying it should push in opposite directions. Every steering result is reported next to the same steering along random orthonormal directions of the same rank (`--random_baselines`, default 10), because steering along *any* subspace moves predictions somewhat. If the faithful and unfaithful models produce identical embeddings, extraction raises an error instead of returning an arbitrary basis.

Prediction changes alone can't show that removing the direction makes explanations *more faithful*. `--steered_faithfulness` asks that directly: it re-runs GNNExplainer and the necessity / directionality tests with the steering hooks active, for no steering, FDI remove, FDI amplify, the base model's own top principal components (variance control) and random directions (`--steered_random_draws`, default 3), and reports each condition's scores plus the steered model's accuracy. With `--control_checkpoint` it adds `control_remove` (directions from the non-adversarial control). The hypothesis predicts FDI remove > unsteered > FDI amplify, with PCA and random removal not matching it.

### Extended Causal Metrics

| Metric | Definition | Purpose |
| --- | --- | --- |
| Causal Precision (CP) | P(prediction changes OR confidence drops past a threshold) after ablating the explanation | Explanatory subgraph necessity |
| Causal Recall (CR) | Fraction of ground-truth causal nodes recovered | Coverage of causal factors |
| Faithfulness Gain (FG) | KL(p_faithful ‖ p_unfaithful) + λ·\|Δ log P(y)\| | Improvement from steering (not reported yet: it needs explainer masks from both models, see [AUDIT.md](AUDIT.md)) |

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
   --epochs_adv 5 --alpha 0.5 --steer_mode both
```

This saves the unfaithful model to `models/gin_MUTAG_unfaithful.pt` for `run_faithfulness_tests.py --steer`.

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

# 2. FDI pipeline: adversarial fine-tune, extract directions, steer (saves the unfaithful model;
#    --control also saves the non-adversarial control model)
python scripts/run_fdi_pipeline.py --model gin --dataset MUTAG \
   --base_checkpoint models/gin_MUTAG_best.pt --control

# 3. GNNExplainer necessity / directionality tests + steering vs. random directions
python scripts/run_faithfulness_tests.py --model gin --dataset MUTAG \
   --steer --steer_mode both --unfaithful_checkpoint models/gin_MUTAG_unfaithful.pt \
   --out results/summary/gin_MUTAG_seed42.json

# 3b. Same, plus explainer faithfulness re-measured under each steering condition
#     (re-runs GNNExplainer 8 times; a few minutes on CPU for MUTAG's 20 test graphs)
python scripts/run_faithfulness_tests.py --model gin --dataset MUTAG \
   --steer --steer_mode both --unfaithful_checkpoint models/gin_MUTAG_unfaithful.pt \
   --control_checkpoint models/gin_MUTAG_control.pt \
   --steered_faithfulness --out results/summary/gin_MUTAG_steered_seed42.json
```

All three scripts take `--seed` (default 42) and share one 80/10/10 split, so evaluation only uses held-out test graphs. Use the same seed across the three steps.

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
