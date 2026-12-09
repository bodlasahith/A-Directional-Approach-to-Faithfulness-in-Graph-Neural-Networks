"""Regression tests for the steering decisions in AUDIT.md (2026-12-09)."""

import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.faithfulness.diffing import extract_faithfulness_directions, svd_directions
from src.faithfulness.steering import SteeringController, random_directions_like
from src.models.gnn_models import create_model
from src.utils.metrics import compute_faithfulness_index, evaluate_faithfulness
from src.utils.splits import split_dataset
from tests.synthetic import SyntheticMotifDataset, make_dataset

DEVICE = torch.device("cpu")


def _model(kind="gin"):
    torch.manual_seed(0)
    model = create_model(kind, 10, 16, 2, num_layers=2, dropout=0.0, return_embeddings=True)
    return model.eval()


def _batch():
    return next(iter(DataLoader(make_dataset(8), batch_size=8)))


def _embeddings(model, batch, controller=None):
    if controller:
        controller.apply()
    try:
        with torch.no_grad():
            _, embeds = model(batch.x, batch.edge_index, batch.batch)
    finally:
        if controller:
            controller.clear()
    return embeds


@pytest.mark.parametrize("kind", ["gcn", "gat", "gin"])
def test_remove_projects_direction_out_at_recorded_embeddings(kind):
    # Steering acts on the same post-activation embeddings directions come from,
    # and "remove" with alpha=1 leaves no component along the direction.
    model = _model(kind)
    batch = _batch()
    base = _embeddings(model, batch)
    W = torch.linalg.qr(torch.randn(base[0].shape[1], 2))[0]
    controller = SteeringController(model, {0: W}, alpha=1.0, mode="remove")
    steered = _embeddings(model, batch, controller)
    assert torch.allclose(steered[0] @ W, torch.zeros(base[0].shape[0], 2), atol=1e-5)
    assert torch.allclose(steered[0], base[0] - base[0] @ W @ W.T, atol=1e-5)


def test_amplify_has_opposite_sign_to_remove():
    model = _model()
    batch = _batch()
    base = _embeddings(model, batch)[0]
    W = torch.linalg.qr(torch.randn(base.shape[1], 2))[0]
    removed = _embeddings(model, batch, SteeringController(model, {0: W}, alpha=0.5, mode="remove"))[0]
    amplified = _embeddings(model, batch, SteeringController(model, {0: W}, alpha=0.5, mode="amplify"))[0]
    assert torch.allclose(removed - base, -(amplified - base), atol=1e-5)


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        SteeringController(_model(), {}, mode="add")


def test_random_directions_match_shape_and_are_orthonormal():
    real = {0: torch.linalg.qr(torch.randn(16, 4))[0], 1: torch.linalg.qr(torch.randn(16, 4))[0]}
    rand = random_directions_like(real, seed=3)
    for idx, W in rand.items():
        assert W.shape == real[idx].shape
        assert torch.allclose(W.T @ W, torch.eye(4), atol=1e-5)
    # Seeded: same seed, same directions; different seed, different directions.
    assert torch.equal(rand[0], random_directions_like(real, seed=3)[0])
    assert not torch.allclose(rand[0], random_directions_like(real, seed=4)[0])


def test_identical_models_raise_instead_of_returning_arbitrary_basis():
    model = _model()
    with pytest.raises(ValueError, match="~0"):
        extract_faithfulness_directions(model, model, _batch(), DEVICE, top_k=2)
    with pytest.raises(ValueError):
        svd_directions([torch.zeros(5, 16)], top_k=2)


def test_split_is_seeded_and_disjoint():
    dataset = SyntheticMotifDataset(n=40)
    train, val, test = split_dataset(dataset, seed=7)
    assert (len(train), len(val), len(test)) == (32, 4, 4)
    ids = lambda part: {int(i) for i in part.indices()}  # noqa: E731
    assert not ids(train) & ids(test) and not ids(val) & ids(test)
    assert ids(test) == ids(split_dataset(dataset, seed=7)[2])


def test_index_skips_unmeasured_components():
    # Sufficiency isn't implemented, so it must not count as a 0 with weight 0.4.
    assert compute_faithfulness_index(0.8, None, 0.4) == pytest.approx((0.4 * 0.8 + 0.2 * 0.4) / 0.6)
    assert compute_faithfulness_index(0.8, 0.6, 0.4) == pytest.approx(0.4 * 0.8 + 0.4 * 0.6 + 0.2 * 0.4)
    scores = evaluate_faithfulness(
        torch.tensor([0.9, 0.8]).numpy(), torch.tensor([0.3, 0.4]).numpy(),
        None, torch.tensor([0.5, 0.5]).numpy(), torch.tensor([0.7, 0.6]).numpy(),
    )
    assert scores.sufficiency != scores.sufficiency  # NaN: not measured
    assert scores.faithfulness_index > 0.4 * scores.necessity
