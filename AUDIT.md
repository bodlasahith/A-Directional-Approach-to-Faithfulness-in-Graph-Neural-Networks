# Pipeline audit (2026-12-09)

What runs, what doesn't, and what the current numbers can and can't be trusted
for. Written before turning the README into a results write-up, so that write-up
only uses numbers that mean something.

## How this was checked

- CPU only, Python 3.13, torch 2.15, torch-geometric 2.8.
- MUTAG could not be downloaded in the audit environment (the TUDataset host
  was blocked), so scripts were run against an offline stand-in: Barabasi-Albert
  graphs with a planted house (class 0) or 5-cycle (class 1) motif, now in
  `tests/synthetic.py`. **No MUTAG numbers were produced, and none below are
  results.** They only show the code runs.
- `results/` is empty in the repo (and git-ignored), so there are no saved
  results to cite.

## What runs

| Step | Command | Status |
| --- | --- | --- |
| Unit tests | `pytest` | 12 tests before this PR, 2 failing because of test bugs (fixed). Now 15/15 with the new smoke tests. |
| Train | `scripts/train_gnns.py` | Runs. On the synthetic set GIN reaches 1.0 test acc; GCN stays at chance (constant features + mean pooling can't separate the motifs, as expected). |
| Faithfulness tests | `scripts/run_faithfulness_tests.py --steer` | Runs, 10/10 graphs succeeded. |
| FDI pipeline | `scripts/run_fdi_pipeline.py` | Runs end to end. |
| Missing scripts | `download_datasets.py`, `generate_explanations.py` | Never existed; the old README Quick Start referenced them. |

## Bugs fixed in this PR

1. **Necessity test ablated the wrong nodes.** The explainer uses
   `node_mask_type='attributes'`, so `node_mask` is `[num_nodes, num_features]`.
   `topk` ran over the feature axis and its feature indices were then used as
   node indices. In practice nodes `0..num_features-1` were zeroed no matter
   what the explanation said (confirmed: on a 25-node graph with 10 features,
   only nodes 0–9 were ever ablated). Fix: sum the mask over features first.
   Any necessity / faithfulness-index numbers from before this fix should be
   discarded.
2. **Adversarial fine-tuning never saw the misleading masks.** Masks were set
   on items while iterating a PyG dataset, but indexing a dataset returns a
   fresh copy, so the attribute was dropped. The auxiliary "unfaithfulness" loss
   was always 0, and the "unfaithful" model was just the base model fine-tuned
   on the normal classification loss. Fix: attach masks to cloned graphs and
   load from that list.
3. Two broken tests: `test_causal_precision_changes` shifted every logit by the
   same amount (softmax doesn't change); `test_partial_sufficiency` compared
   floats with `==`.

Both fixes have regression tests in `tests/test_pipeline_smoke.py` that fail
on the old code.

## Open issues (not fixed here; they're research decisions)

1. **Steering sign.** `steering.py` applies `h + α W Wᵀ h`, which *increases*
   the projection onto the extracted "unfaithful" subspace, while the README
   says steering should *reduce* it. One of the two needs to change (`α < 0`,
   or `h - α W Wᵀ h`).
2. **Steering hooks and directions come from different places.** Directions
   are extracted from embeddings after BatchNorm + ReLU (GIN) or ReLU (GCN/GAT),
   but the hooks modify raw conv outputs.
3. **Null control isn't null.** With no unfaithful checkpoint, the test script
   diffs the model against itself. The deltas are all zero, yet SVD still returns
   an arbitrary orthonormal basis (norm 2.0 for k=4), and steering along it still
   moves predictions (CP = 0.60 on the synthetic set). So a non-zero CP doesn't by
   itself show that a real direction was found. Suggested: report CP against a
   random-direction baseline, and skip or raise when deltas are ~0.
4. **The FDI pipeline doesn't save the unfaithful model**, so
   `run_faithfulness_tests.py --unfaithful_checkpoint` has nothing to load
   unless you write it out yourself.
5. **Faithfulness Gain is a placeholder.** Both scripts build the "importance
   distributions" from node-feature norms (and `x + 0.01`), not from explainer
   masks of the faithful vs unfaithful model, and report FG for one graph only.
   The FG number isn't meaningful yet.
6. **Sufficiency is a placeholder** (`prob_after = prob_before`, and it isn't
   called), but the faithfulness index still gives it weight 0.4. Until it's
   implemented, the index is mostly 0.4 × necessity + 0.2 × directionality.
7. **Directionality on undirected graphs.** MUTAG edges are stored in both
   directions, so the top-k edges can include both A→B and B→A, and
   "ablate source vs target" ablates the same endpoints twice. Worth deciding
   what the directional test means for undirected molecules (or using a
   directed dataset).
8. **Evaluation graphs include training graphs.** `run_faithfulness_tests.py`
   samples from the whole dataset with an unseeded `np.random.choice`. Use the
   held-out split and a seed for reproducible numbers.
9. **Causal Recall is implemented but never called.** The synthetic dataset has
   a ground-truth `gt_mask` for the motif nodes, so it can be.

## Decisions (2026-12-09)

Sahith handed these to Claude to decide, since the original reasoning isn't
recorded anywhere.

1. **Steering sign: remove the direction, as the README says.** Use
   `h - α W Wᵀ h` (project out the unfaithful subspace), with α in [0, 1] where
   α = 1 removes it entirely. Also run the opposite sign (`+α`) as a check: if
   the direction is real, removing it should raise faithfulness and amplifying
   it should lower it. The sign is an explicit `--steer_mode remove|amplify`
   flag, default `remove`, so it can't silently flip again.
2. **Hook where the directions were measured.** Move the steering hooks to the
   post-activation embeddings the directions are extracted from (after
   BatchNorm + ReLU for GIN, after ReLU for GCN/GAT), not the raw conv outputs.
3. **Add the random-direction baseline, and make the null case fail loudly.**
   For each result, steer along k random orthonormal directions with the same
   norm (10 draws, fixed seeds) and report the real direction's CP next to the
   random mean ± std. If the faithful/unfaithful deltas are ~0 (norm < 1e-6),
   raise instead of returning an arbitrary SVD basis.
4. While there: evaluate on the held-out split with a fixed seed (item 8), save
   the unfaithful model from the FDI pipeline (item 4), and drop sufficiency's
   0.4 weight from the faithfulness index until sufficiency is implemented
   (item 6), saying so in the README. FG (item 5) and undirected edges (item 7)
   wait until after the first real MUTAG run.

## Implemented (2026-12-09, local session)

Decisions 1-4 above are in this PR: `--steer_mode remove|amplify|both`
(default `remove`), hooks on post-activation `taps`, `--random_baselines`, a
`ValueError` on ~0 deltas, a shared seeded split (`src/utils/splits.py`, same
split as training) for all evaluation, the FDI pipeline saving the unfaithful
model, and the faithfulness index skipping unmeasured components instead of
counting them as 0. `run_faithfulness_tests.py --steer` now requires a real
unfaithful checkpoint. Regression tests: `tests/test_steering.py`. 24/24 pass.

## First MUTAG results (2026-12-09)

> **Read with 2026-12-20 below:** the adversarial loss had no gradient, so
> these directions come from a plain cross-entropy fine-tune.

GIN, 3 layers, hidden 64, default hyperparameters; seeds 42/43/44; run on
Sahith's machine (CPU). JSON in `results/summary/`. The test split is only 20
graphs per seed, so every rate moves in steps of 0.05; treat all of this as
preliminary.

| Seed | Test acc | Necessity | Directionality | Index* | CP remove (random) | CP amplify (random) |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.90 | 0.34 | 0.38 | 0.35 | 0.90 (0.08 ± 0.02) | 0.20 (0.12 ± 0.05) |
| 43 | 0.90 | 0.55 | 0.60 | 0.56 | 0.35 (0.05 ± 0.04) | 0.00 (0.03 ± 0.03) |
| 44 | 0.85 | 0.18 | 0.39 | 0.25 | 0.60 (0.04 ± 0.06) | 0.40 (0.09 ± 0.10) |

\*Index = necessity and directionality only, weights renormalized (sufficiency
isn't implemented). α = 0.5, k = 4 directions per layer, 10 random draws.

**Variance control** (`scripts/run_pca_control.py`, JSON in
`results/summary/gin_MUTAG_pca_control.json`): steering along the base model's
own top-4 principal components instead of the FDI directions.

| Seed | FDI remove | PCA remove | FDI amplify | PCA amplify | FDI/PCA subspace overlap (layers 1-3) |
| --- | --- | --- | --- | --- | --- |
| 42 | 0.90 | 0.60 | 0.20 | 0.45 | 0.22 / 0.39 / 0.73 |
| 43 | 0.35 | 0.90 | 0.00 | 0.00 | 0.27 / 0.49 / 0.75 |
| 44 | 0.60 | 0.85 | 0.40 | 0.35 | 0.21 / 0.54 / 0.72 |

What this does and doesn't show:

- **Necessity and directionality vary a lot across seeds** (necessity 0.18 to
  0.55), so GNNExplainer's faithfulness on MUTAG depends heavily on the
  training run. More seeds are needed before quoting a single number.
- **FDI directions beat random directions by a wide margin** (removal changes
  35-90% of predictions vs. 4-8% for random).
- **But they don't beat the variance control.** The base model's own top
  principal components disrupt predictions as much or more in 2 of 3 seeds,
  and the FDI subspace largely overlaps them in the last layer (~0.73). So far
  the extracted directions look like "high-variance directions the model
  relies on", not something specific to unfaithfulness.
- **Remove and amplify don't separate cleanly**: CP counts any prediction
  change or confidence drop, so both signs register as disruption. CP alone
  can't show that removing the direction makes the model *more faithful*.

## Suggested next steps (updated after the first results)

1. **Measure faithfulness on the steered model, not prediction change.**
   (Implemented and run 2026-12-15 as `--steered_faithfulness`; result below is negative.) Re-run
   GNNExplainer necessity/directionality with the remove hook active and
   compare to the unsteered model. That's the actual claim the project makes.
2. (Implemented 2026-12-30 with step 4, see "Many seeds" below.) **Add the variance control to the main scripts** (`--pca_baseline`) and
   report FDI vs. PCA vs. random side by side.
3. (Implemented 2026-12-20, see below; it exposed that the adversarial loss had no gradient.) **A non-adversarial fine-tuning control**: fine-tune the base model the same
   number of epochs with no misleading masks and extract directions from that
   delta. If those steer the same way, the adversarial loss isn't what the
   directions capture.
4. (Runner built 2026-12-30: `scripts/run_seeds.py`.) More seeds (≥ 10) or 10-fold CV, because the 20-graph test split is too
   small. Then items 5 and 7 from the open issues.
5. Then rewrite the README as a short paper, including the negative result
   above if it holds.

## Steered faithfulness (implemented 2026-12-15, run on MUTAG 2026-12-15)

Next step 1 above is in `run_faithfulness_tests.py --steered_faithfulness`
(needs `--steer` and the unfaithful checkpoint). It re-runs GNNExplainer +
necessity + directionality with the steering hooks attached to the model, so
both the explanation and the ablations see the steered model, under these
conditions: `unsteered` (the normal run), `fdi_remove`, `fdi_amplify`,
`pca_remove` (the base model's top-k principal components, now
`pca_directions()` in `diffing.py`, shared with `run_pca_control.py`) and
`random<r>_remove`. Each row also records the steered model's accuracy on the
same graphs, because steering can flip predictions and the explainer then
explains a different class. JSON key: `steered_faithfulness`.

What would support the hypothesis: necessity/index for `fdi_remove` above
`unsteered` above `fdi_amplify`, consistently across seeds, with
`pca_remove` and the random draws not matching `fdi_remove`, and accuracy
roughly unchanged.

Verified only on the synthetic motif set (pytest, plus one 12-graph CLI run
whose numbers are not results: the stand-in model was 42% accurate). Two
things that run showed, worth knowing before reading MUTAG numbers:

- **Random draws vary a lot** (index 0.26 to 0.35 across 3 draws on 12
  graphs), so a single FDI-vs-unsteered gap means little without the random
  spread next to it; raise `--steered_random_draws` if time allows.
- **Normalized directionality can exceed 1** (1.05 in one condition):
  `|drop_src - drop_tgt| / max(|drop_src|, |drop_tgt|)` reaches 2 when the
  two drops have opposite signs, so the "index in [0, 1]" assumption doesn't
  hold. Not changed here; decide whether to clip, use the absolute version, or
  report it separately.

Also fixed: `svd_directions`' power-iteration fallback stored `[k, hidden]`
instead of `[hidden, k]` (only hit if SVD fails).

Local run (≈ few minutes per seed on CPU), using the existing checkpoints:

```bash
for s in 42 43 44; do
  python scripts/run_faithfulness_tests.py --model gin --dataset MUTAG --seed $s \
    --model_path models/seed$s/gin_MUTAG_best.pt \
    --unfaithful_checkpoint models/seed$s/gin_MUTAG_unfaithful.pt \
    --steer --steer_mode both --steered_faithfulness \
    --out results/summary/gin_MUTAG_steered_seed$s.json
done
```

## Steered faithfulness on MUTAG (2026-12-15, local run)

> **Read with 2026-12-20 below:** the "unfaithful" model in this run was a
> plain fine-tune (the adversarial loss had no gradient), so this tests
> plain-fine-tune directions, not the FDI hypothesis.

GIN, seeds 42–44, 20 held-out test graphs each, 3 random draws per seed.
Checkpoints retrained with `train_gnns.py` + `run_fdi_pipeline.py` per seed;
the FDI causal-precision numbers reproduce the 2026-12-09 run exactly (e.g.
remove CP 0.90 vs. random 0.08 on seed 42, 0.35 on seed 43). JSON:
`results/summary/gin_MUTAG_steered_seed4{2,3,4}.json`.

Faithfulness index (accuracy in brackets):

| Condition | seed 42 | seed 43 | seed 44 | mean |
| --- | --- | --- | --- | --- |
| unsteered | 0.355 (0.90) | 0.563 (0.90) | 0.247 (0.85) | 0.388 |
| fdi_remove | 0.171 (0.65) | 0.467 (1.00) | 0.199 (0.65) | 0.279 |
| fdi_amplify | 0.350 (0.85) | 0.501 (0.90) | 0.305 (0.80) | 0.385 |
| pca_remove | 0.032 (0.40) | 0.486 (0.90) | 0.044 (0.40) | 0.187 |
| random remove (mean of 3) | 0.337 (0.85) | 0.526 (0.90–0.95) | 0.225 (0.85) | 0.363 |

**The hypothesis is not supported.** Removing the FDI direction lowers the
explainer's faithfulness index in all 3 seeds, below both the unsteered model
and the random directions, and amplifying it changes the index very little on
average. Removing FDI or PCA directions also costs accuracy on seeds 42 and 44
(0.90 → 0.65 and 0.40), so part of the drop may just be a damaged model whose
explanations follow different, less stable evidence. Same pattern as the
2026-12-09 variance control: the extracted direction behaves like an
important, high-variance direction, not a specific "unfaithfulness" one.

Caveats: 3 seeds × 20 graphs, and the random draws alone span up to ~0.08 of
index within a seed. Normalized directionality can exceed 1 (see above), which
affects the index. Worth checking before treating this as final: the
non-adversarial fine-tuning control (next step 3) and a larger evaluation
(next step 4). If those agree, the honest write-up is a negative result.

## The adversarial loss never trained the model (found 2026-12-20)

While building the non-adversarial control (next step 3), the control and the
"unfaithful" model came out **bit-for-bit identical** given the same RNG state.
Cause: every model's `forward` returns its per-layer embeddings as
`x.detach()` (since the first commit, so diffing doesn't hold the graph), and
`adversarial_finetune` built its auxiliary loss from those embeddings. The
loss was printed, but its gradient was always zero. The 2026-12-09 fix made the
misleading masks *reach* the loss; this one makes the loss reach the weights.

What that means for the results above:

- **Every MUTAG number so far (2026-12-09 CP and PCA control, 2026-12-15
  steered faithfulness) diffed the base model against a plain 5-epoch
  cross-entropy fine-tune.** In effect those runs already *were* the
  non-adversarial control: "FDI" directions were "what more training moves".
  That fits what they showed (high-variance directions, large overlap with the
  base model's own PCs, removal hurting accuracy).
- So the actual FDI hypothesis hasn't been tested yet. It needs a re-run with
  the fix.

**Fix** (`adversarial.py`): the loss now reads the live last-layer activation
from a forward hook on `model.taps[-1]` (the same tensor, post-activation,
before dropout). The model API is unchanged. Regression test:
`test_control_ignores_masks_and_differs_from_adversarial` fails on the old
code.

**New risk once the loss is live:** it *maximizes* squared activation on the
misleading nodes, which has no upper bound. On the synthetic stand-in (3-layer
GIN, hidden 32, 120 graphs, 5 epochs, λ = 0.5), eval accuracy fell from 1.00
to 0.50 (chance), while the control kept 1.00. Directions from the two
fine-tunes overlap 0.43 / 0.48 / 0.68 per layer (random ≈ 0.125). These are
plumbing numbers, not results. On MUTAG, check the unfaithful model's accuracy
first: the pipeline now prints base / unfaithful / control test accuracy. If
accuracy collapses, lower `--lambda_aux` (new flag, default 0.5) until it
holds, since the method assumes accuracy is preserved. A bounded auxiliary
loss would be the alternative. That's a design decision, so it isn't changed
here.

## Non-adversarial control (implemented 2026-12-20; run on MUTAG 2026-12-24)

- `control_finetune()`: `adversarial_finetune` with `lambda_aux = 0`. The pipeline
  restores the torch RNG state from just before the adversarial fine-tune, so
  both runs see the same batches. The unfaithful model is unchanged by
  `--control` (tested).
- `run_fdi_pipeline.py --control [--save_control PATH]`: saves the control,
  prints test accuracy for all three models, the FDI-vs-control subspace
  overlap per layer, and causal precision for the control directions next to
  FDI and random.
- `run_faithfulness_tests.py --control_checkpoint PATH`: adds
  `fdi_control_overlap_per_layer` and `{remove,amplify}_control_causal_precision`
  to `steering`, and `control_remove` to `--steered_faithfulness`.
- `subspace_overlap()` in `diffing.py` (mean squared cosine, the same formula
  `run_pca_control.py` uses).

What would support the hypothesis, now that the adversarial loss works:
`fdi_remove` raises the faithfulness index above `unsteered` and above
`control_remove`, with low FDI/control overlap and the unfaithful model's
accuracy roughly preserved.

Local run per seed (retrains the unfaithful model with the fix, so the old
`*_unfaithful.pt` files are replaced; keep them if you want the old runs
reproducible):

```bash
for s in 42 43 44; do
  python scripts/run_fdi_pipeline.py --model gin --dataset MUTAG --seed $s \
    --base_checkpoint models/seed$s/gin_MUTAG_best.pt \
    --save_unfaithful models/seed$s/gin_MUTAG_unfaithful.pt \
    --control --save_control models/seed$s/gin_MUTAG_control.pt \
    | tee results/summary/gin_MUTAG_fdi_seed$s.log
  python scripts/run_faithfulness_tests.py --model gin --dataset MUTAG --seed $s \
    --model_path models/seed$s/gin_MUTAG_best.pt \
    --unfaithful_checkpoint models/seed$s/gin_MUTAG_unfaithful.pt \
    --control_checkpoint models/seed$s/gin_MUTAG_control.pt \
    --steer --steer_mode both --steered_faithfulness \
    --out results/summary/gin_MUTAG_steered_v2_seed$s.json
done
```

(`_v2` keeps the 2026-12-15 files for comparison. Those are now best read as
"plain fine-tune directions".)

## Control results on MUTAG (2026-12-24, local run, fixed adversarial loss)

GIN, seeds 42–44, 20 held-out test graphs, base models retrained per seed,
then `run_fdi_pipeline.py --control` and `run_faithfulness_tests.py
--control_checkpoint ... --steered_faithfulness` exactly as above. Logs and
JSON: `results/summary/gin_MUTAG_fdi_seed4*.log`,
`results/summary/gin_MUTAG_steered_v2_seed4*.json`.

FDI vs. control subspace overlap per layer (1 = same directions):

| seed | layer 1 | layer 2 | layer 3 | test acc base / unfaithful / control |
| --- | --- | --- | --- | --- |
| 42 | 1.00 | 0.98 | 0.97 | 0.90 / 0.85 / 0.80 |
| 43 | 0.99 | 0.98 | 0.72 | 0.90 / 0.90 / 0.90 |
| 44 | 1.00 | 1.00 | 0.97 | 0.85 / 0.90 / 0.90 |

Faithfulness index under steering (accuracy in brackets; random = mean of 3 draws):

| Condition | seed 42 | seed 43 | seed 44 | mean |
| --- | --- | --- | --- | --- |
| unsteered | 0.355 (0.90) | 0.563 (0.90) | 0.247 (0.85) | 0.388 |
| fdi_remove | 0.223 (0.60) | 0.586 (0.95) | 0.190 (0.65) | 0.333 |
| fdi_amplify | 0.289 (0.90) | 0.478 (0.90) | 0.327 (0.85) | 0.365 |
| control_remove | 0.174 (0.65) | 0.495 (1.00) | 0.190 (0.65) | 0.286 |
| pca_remove | 0.042 (0.40) | 0.482 (0.90) | 0.064 (0.40) | 0.196 |
| random_remove | 0.354 (0.85) | 0.535 (0.93) | 0.231 (0.85) | 0.373 |

**Still not supported, and now we know why the earlier runs looked the way
they did.** With the gradient fix, the adversarial fine-tune finds almost the
same directions as a plain fine-tune with the same batches (overlap ≥ 0.97 in
8 of 9 layers). The diff is dominated by "what fine-tuning changes", not by
the adversarial objective. Removing the FDI direction lowers the index on 2 of
3 seeds (mean 0.39 → 0.33, below random 0.37) and costs accuracy the same way
the control does; only seed 43, the one layer where FDI and control differ
(0.72), moves slightly the hypothesized way (0.563 → 0.586).

Unfaithful accuracy didn't collapse, so `--lambda_aux 0.1` wasn't needed. The
adversarial term may simply be too weak to move the representation: its loss
is small (≈ 0.14–0.26) next to the task loss. Next, in order:
1. Diff unfaithful vs. **control** (not vs. base) so the shared fine-tuning
   shift cancels, and steer along that.
2. Sweep `--lambda_aux` upward (1, 3, 10) and report overlap + accuracy, to
   see whether a stronger adversarial signal produces distinct directions
   before accuracy breaks.
3. Only then more seeds.

## Adversarial-only directions + lambda_aux sweep (built 2026-12-26, not yet run on MUTAG)

Next steps 1 and 2 above, as code:

- **Adversarial-only directions** = diff of unfaithful vs. *control* (both
  fine-tuned from the same base on the same batches), so the shared
  fine-tuning shift cancels. `run_fdi_pipeline.py --control` now also prints
  their overlap with the control (fine-tune) directions, the per-layer shift
  norms `||unfaithful − control||` vs `||control − base||` (how big the
  adversarial-only move is next to plain fine-tuning), and causal precision
  for steering along them. `--json_out PATH` saves all of it.
- `run_faithfulness_tests.py --control_checkpoint` adds
  `adv_control_overlap_per_layer`, `{remove,amplify}_adv_causal_precision`,
  and an **`adv_remove`** condition to `--steered_faithfulness`. That's the
  condition the hypothesis is about now: does removing the adversarial-only
  direction raise the faithfulness index above `unsteered`, `control_remove`
  and random?
- `scripts/sweep_lambda_aux.py`: runs the pipeline at several `--lambda_aux`
  values (default 0.5 1 3 10) and prints one table row per lambda (overlaps,
  shift ratio, accuracies); JSON per lambda plus
  `results/summary/<model>_<dataset>_lambda_sweep_seed<seed>.json`. Unfaithful
  models go next to the base checkpoint as `..._unfaithful_lambda<λ>_seed<s>.pt`,
  so the 2026-12-24 `gin_MUTAG_unfaithful.pt` files aren't overwritten.

Synthetic plumbing check only (3-layer GIN, hidden 32, 120 graphs): the
unfaithful model drops to chance at every lambda from 0.1 to 10 while the
control stays at 1.00, as on 2026-12-20; adversarial-only vs control overlap
0.38–0.55 (random 4/32 ≈ 0.13). That stand-in collapses where MUTAG didn't,
so these are not results.

Local run (CPU is fine; the pipeline alone takes about a minute per lambda per seed, the steered-faithfulness step longer because it re-runs GNNExplainer):

```bash
for s in 42 43 44; do
  python scripts/sweep_lambda_aux.py --model gin --dataset MUTAG --seed $s \
    --base_checkpoint models/seed$s/gin_MUTAG_best.pt --lambdas 0.5 1 3 10 \
    | tee results/summary/gin_MUTAG_lambda_sweep_seed$s.log
done
```

Then, for the largest lambda whose unfaithful accuracy is still within ~5
points of base, run steered faithfulness with the new `adv_remove` condition:

```bash
L=3   # pick from the sweep table
for s in 42 43 44; do
  python scripts/run_faithfulness_tests.py --model gin --dataset MUTAG --seed $s \
    --model_path models/seed$s/gin_MUTAG_best.pt \
    --unfaithful_checkpoint models/seed$s/gin_MUTAG_unfaithful_lambda${L}_seed$s.pt \
    --control_checkpoint models/seed$s/gin_MUTAG_control_seed$s.pt \
    --steer --steer_mode both --steered_faithfulness \
    --out results/summary/gin_MUTAG_steered_v3_lambda${L}_seed$s.json
done
```

How to read it: if adversarial-only vs control overlap stays near random and
the shift ratio grows with lambda, the adversarial loss *is* moving the
representation somewhere new, and `adv_remove` is the fair test. If the ratio
stays tiny (≪ 1) at every lambda before accuracy breaks, the misleading-mask
objective barely changes the model, and the write-up should say the method as
designed can't induce a measurable unfaithfulness direction on MUTAG.

## Many seeds, every control side by side (built 2026-12-30, not yet run on MUTAG)

Next steps 2 and 4, as code. Three seeds on a 20-graph test split can't tell
FDI apart from its controls, and the PCA control so far lived in a separate
hardcoded script (`run_pca_control.py`, seeds 42–44, unfaithful checkpoints
from before the loss fix).

- `run_fdi_pipeline.py --pca_baseline`: steers along the base model's own
  top-k principal components (same batch, same k as FDI) and reports their
  causal precision next to FDI / control / adversarial-only / random, plus
  `fdi_pca_overlap` (and `adv_pca_overlap` with `--control`) per layer.
  JSON key `causal_precision.<mode>.pca`.
- `scripts/run_seeds.py`: for each seed, trains the base model if
  `models/seed<N>/<model>_<dataset>_best.pt` is missing, then runs the
  pipeline with `--control --pca_baseline` and saves
  `results/summary/<model>_<dataset>_fdi_<tag>_seed<N>.json`. The aggregate
  (`..._seeds_<tag>.json` + a markdown table) has mean ± sample std of causal
  precision per condition and mode, test accuracies, mean subspace overlaps,
  and **per-seed win counts** (`fdi>pca`, `fdi>random_mean`, `fdi>control`,
  `adv>pca`, `adv>random_mean`, `fdi>random+2sd`), which are easier to read
  than overlapping error bars at n = 10. `--aggregate_only` re-reads the
  JSONs. Unfaithful models are saved as `..._unfaithful_lambda<λ>.pt`, so
  older checkpoints aren't overwritten.
- `train_gnns.main(argv)` so the runner can call it.

Synthetic plumbing check only (pytest `tests/test_run_seeds.py`, 2 seeds):
no numbers from it are results.

Local run (CPU; base training dominates, a few minutes per new seed):

```bash
python scripts/run_seeds.py --seeds 42 43 44 45 46 47 48 49 50 51 \
  --lambda_aux 0.5 --tag v4 | tee results/summary/gin_MUTAG_seeds_v4.log
```

Seeds 42–44 reuse the existing base checkpoints. If the lambda_aux sweep
above picks a larger λ, re-run with `--lambda_aux <λ> --tag v4_lambda<λ>`.
What would support the hypothesis: `fdi>pca` and `adv>random_mean` in most
seeds for `remove`, with unfaithful accuracy close to base. If FDI wins
against random but not against PCA (as in the 2026-12-09 three-seed run),
the steering effect is a variance effect.

## Original suggested next steps

1. Decide items 1–3 above, then run MUTAG (GIN, 3 seeds) and save JSON to
   `results/` (and stop git-ignoring a small `results/summary/` folder so
   numbers can be cited).
2. Run the same on the synthetic motif set where ground truth is known, and report
   Causal Recall. That gives a sanity check no real dataset can.
3. Then rewrite the README as a short paper (question, method, results, limitations).
