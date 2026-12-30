"""Many-seed runner + PCA baseline in the main pipeline (AUDIT.md next steps 2, 4).

Runs scripts/run_seeds.py end to end on the offline synthetic motif set for two
seeds (train -> FDI with control and PCA -> aggregate), then re-aggregates from
the saved JSONs. Synthetic plumbing only; no number here is a result.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_fdi_pipeline as fdi
import run_seeds
import train_gnns
from tests.synthetic import SyntheticMotifDataset

SMALL = ["--device", "cpu", "--hidden", "16", "--layers", "2"]


def test_run_seeds_end_to_end(tmp_path, monkeypatch, capsys):
    torch.manual_seed(0)
    data = SyntheticMotifDataset(40)
    monkeypatch.setattr(fdi, "TUDataset", lambda root, name: data)
    monkeypatch.setattr(train_gnns, "TUDataset", lambda root, name: data)

    common = ["--dataset", "synthetic", "--seeds", "1", "2", "--tag", "t",
              "--models_dir", str(tmp_path / "m"), "--out_dir", str(tmp_path / "out")]
    agg = run_seeds.main(common + [
        "--lambda_aux", "1",
        "--train_args", "--epochs", "3", "--hidden", "16", "--layers", "2", "--device", "cpu",
        "--", *SMALL, "--epochs_adv", "2", "--top_k_dirs", "2", "--random_baselines", "2",
    ])
    assert agg["seeds"] == [1, 2]
    for seed in (1, 2):
        assert (tmp_path / "m" / f"seed{seed}" / "gin_synthetic_best.pt").exists()
        per = json.loads((tmp_path / "out" / f"gin_synthetic_fdi_t_seed{seed}.json").read_text())
        assert per["config"]["pca_baseline"] is True
        assert len(per["fdi_pca_overlap"]) == 2
        assert all(0 <= o <= 1 + 1e-5 for o in per["fdi_pca_overlap"])
        for mode in ("remove", "amplify"):
            assert {"fdi", "control", "adv", "pca", "random_mean", "random_std"} <= set(per["causal_precision"][mode])
    for mode in ("remove", "amplify"):
        for c in run_seeds.CONDITIONS:
            assert agg["causal_precision"][mode][c]["n"] == 2
        assert agg["wins"][mode]["fdi>pca"].endswith("/2")
    assert agg["test_accuracy"]["base"]["n"] == 2
    printed = capsys.readouterr().out
    assert "| base-model PCA |" in printed and "fdi>pca" in printed

    # Re-aggregating from disk gives the same numbers without training.
    again = run_seeds.main(common + ["--aggregate_only"])
    assert again["causal_precision"] == json.loads(json.dumps(agg["causal_precision"]))


def test_aggregate_counts_wins():
    per = {
        1: {"causal_precision": {"remove": {"fdi": 0.5, "pca": 0.2, "random_mean": 0.1, "random_std": 0.1}},
            "test_accuracy": {"base": 0.9}},
        2: {"causal_precision": {"remove": {"fdi": 0.1, "pca": 0.3, "random_mean": 0.1, "random_std": 0.0}},
            "test_accuracy": {"base": 0.7}},
    }
    agg = run_seeds.aggregate(per)
    assert agg["wins"]["remove"]["fdi>pca"] == "1/2"
    assert agg["wins"]["remove"]["fdi>random+2sd"] == "1/2"
    assert abs(agg["causal_precision"]["remove"]["fdi"]["mean"] - 0.3) < 1e-9
    assert agg["causal_precision"]["remove"]["control"] is None
    assert abs(agg["test_accuracy"]["base"]["std"] - (0.02 ** 0.5)) < 1e-9
