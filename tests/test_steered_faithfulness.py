"""Tests for --steered_faithfulness: explainer tests re-run under steering hooks.

Runs the real CLI end to end on the offline synthetic motif set (TUDataset is
swapped for it), so it checks plumbing, not that any number is meaningful.
"""

import json
import sys
from pathlib import Path

import torch
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_faithfulness_tests as rft
from src.faithfulness.ablation import DirectionalAblator, NodeAblator
from src.faithfulness.adversarial import adversarial_finetune, generate_misleading_masks
from src.faithfulness.diffing import pca_directions
from src.models.gnn_models import create_model
from tests.synthetic import SyntheticMotifDataset, make_dataset
from tests.test_pipeline_smoke import _train

DEVICE = torch.device("cpu")


def _explainer(model, epochs=5):
    return Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="graph", return_type="raw"),
    )


def test_pca_directions_are_orthonormal():
    torch.manual_seed(0)
    model = create_model("gin", 10, 16, 2, num_layers=2, dropout=0.0).eval()
    batch = next(iter(DataLoader(make_dataset(8), batch_size=8)))
    dirs = pca_directions(model, batch, DEVICE, top_k=3)
    assert set(dirs) == {0, 1}
    for W in dirs.values():
        assert W.shape == (16, 3)
        assert torch.allclose(W.T @ W, torch.eye(3), atol=1e-5)


def test_steering_hooks_are_active_during_the_suite_and_removed_after():
    torch.manual_seed(0)
    graphs = make_dataset(6)
    model = _train(create_model("gin", 10, 16, 2, num_layers=2, dropout=0.0), graphs, epochs=5)
    explainer = _explainer(model, epochs=3)
    calls = []
    real_suite = rft.run_faithfulness_suite

    def spy(model, *a, **kw):
        # Count live hooks on the taps while the suite runs.
        calls.append(sum(len(t._forward_hooks) for t in model.taps))
        return real_suite(model, *a, **kw)

    batch = next(iter(DataLoader(graphs, batch_size=6)))
    dirs = pca_directions(model, batch, DEVICE, top_k=2)
    rft.run_faithfulness_suite = spy
    try:
        out = rft.steered_faithfulness(
            model, explainer, graphs[:2], {"pca_remove": (dirs, "remove")},
            NodeAblator("zero"), DirectionalAblator(NodeAblator("zero")), "cpu", alpha=0.5, top_k=3,
        )
    finally:
        rft.run_faithfulness_suite = real_suite
    assert calls == [2]  # one hook per layer during the run
    assert sum(len(t._forward_hooks) for t in model.taps) == 0  # cleared afterwards
    row = out["pca_remove"]
    assert row["successful_tests"] == 2 and row["failed_tests"] == 0
    assert 0.0 <= row["accuracy"] <= 1.0
    assert set(row["scores"]) >= {"necessity", "directionality", "faithfulness_index"}


def test_cli_end_to_end_on_synthetic(tmp_path, monkeypatch):
    torch.manual_seed(0)
    data = SyntheticMotifDataset(40)
    base = _train(create_model("gin", 10, 16, 2, num_layers=2, dropout=0.0, return_embeddings=True),
                  make_dataset(40), epochs=10)
    unf = create_model("gin", 10, 16, 2, num_layers=2, dropout=0.0, return_embeddings=True)
    unf.load_state_dict(base.state_dict())
    unf = adversarial_finetune(unf, data, generate_misleading_masks(data, fraction=0.3), DEVICE,
                               epochs=1, batch_size=8).eval()
    cfg = {"hidden": 16, "layers": 2}
    torch.save({"model_state_dict": base.state_dict(), "config": cfg}, tmp_path / "base.pt")
    torch.save({"model_state_dict": unf.state_dict(), "config": cfg}, tmp_path / "unf.pt")

    monkeypatch.setattr(rft, "TUDataset", lambda root, name: data)
    # Keep the run short: fewer GNNExplainer epochs than the script's 200.
    monkeypatch.setattr(rft, "GNNExplainer", lambda epochs: GNNExplainer(epochs=5))
    out = tmp_path / "res.json"
    monkeypatch.setattr(sys, "argv", [
        "run_faithfulness_tests.py", "--model", "gin", "--dataset", "synthetic",
        "--model_path", str(tmp_path / "base.pt"), "--device", "cpu", "--num_samples", "4",
        "--top_k", "3", "--steer", "--unfaithful_checkpoint", str(tmp_path / "unf.pt"),
        "--random_baselines", "1", "--steered_faithfulness", "--steered_random_draws", "1",
        "--top_k_dirs", "2", "--out", str(out),
    ])
    rft.main()
    res = json.loads(out.read_text())
    steered = res["steered_faithfulness"]
    assert list(steered) == ["unsteered", "fdi_remove", "fdi_amplify", "pca_remove", "random0_remove"]
    assert steered["unsteered"]["scores"] == res["scores"]
    for row in steered.values():
        assert row["failed_tests"] == 0 and row["scores"] is not None
