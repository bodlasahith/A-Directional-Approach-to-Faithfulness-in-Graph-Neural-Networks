# MUTAG results (generated)

**1. How faithful is GNNExplainer on the base model?** (test graphs per seed: 20)

| seed | test acc | necessity | directionality | index* |
| --- | --- | --- | --- | --- |
| 42 | 0.90 | 0.34 | 0.38 | 0.355 |
| 43 | 0.90 | 0.55 | 0.60 | 0.563 |
| 44 | 0.85 | 0.18 | 0.39 | 0.247 |
| mean ± std |  |  |  | 0.388 ± 0.131 |

**2. Are the FDI directions different from a plain fine-tune's?** Subspace overlap between directions diffed from the adversarial model and from the non-adversarial control (1 = identical):

| seed | layer 1 | layer 2 | layer 3 |
| --- | --- | --- | --- |
| 42 | 1.00 | 0.98 | 0.97 |
| 43 | 0.99 | 0.98 | 0.72 |
| 44 | 1.00 | 1.00 | 0.97 |

**3. Does removing the direction change predictions?** Causal precision (share of test graphs whose prediction flips or loses confidence):

| seed | FDI | control | random |
| --- | --- | --- | --- |
| 42 | 0.95 | 0.90 | 0.08 ± 0.02 |
| 43 | 0.35 | 0.35 | 0.05 ± 0.04 |
| 44 | 0.60 | 0.60 | 0.04 ± 0.06 |

**4. Does removing the FDI direction make explanations more faithful?** Explainer faithfulness index under each steering condition (accuracy in brackets):

| condition | seed 42 | seed 43 | seed 44 | mean |
| --- | --- | --- | --- | --- |
| unsteered | 0.355 (0.90) | 0.563 (0.90) | 0.247 (0.85) | 0.388 |
| remove FDI direction | 0.223 (0.60) | 0.586 (0.95) | 0.190 (0.65) | 0.333 |
| amplify FDI direction | 0.289 (0.90) | 0.478 (0.90) | 0.327 (0.85) | 0.365 |
| remove control direction | 0.174 (0.65) | 0.495 (1.00) | 0.190 (0.65) | 0.286 |
| remove top PCs (variance control) | 0.042 (0.40) | 0.482 (0.90) | 0.064 (0.40) | 0.196 |
| remove random direction (mean of draws) | 0.354 (0.85) | 0.535 (0.93) | 0.231 (0.85) | 0.373 |

\*Index = faithfulness index from necessity and directionality only, weights renormalized (sufficiency isn't implemented). α = 0.5, top-4 directions per layer. Source: `results/summary/gin_MUTAG_steered_v2_seed42.json`, `results/summary/gin_MUTAG_steered_v2_seed43.json`, `results/summary/gin_MUTAG_steered_v2_seed44.json`.
