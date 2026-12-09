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

## Suggested next steps

1. Decide items 1–3 above, then run MUTAG (GIN, 3 seeds) and save JSON to
   `results/` (and stop git-ignoring a small `results/summary/` folder so
   numbers can be cited).
2. Run the same on the synthetic motif set where ground truth is known, and report
   Causal Recall. That gives a sanity check no real dataset can.
3. Then rewrite the README as a short paper (question, method, results, limitations).
