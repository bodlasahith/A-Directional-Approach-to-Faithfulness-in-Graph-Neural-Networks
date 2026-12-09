"""Offline smoke test: train -> explain -> ablate -> FDI on a tiny synthetic dataset.

Checks that the pieces fit together and guards two bugs found in the
2026-12-09 audit (see AUDIT.md). It does not check that any metric is
meaningful.
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from src.faithfulness.ablation import DirectionalAblator, NodeAblator
from src.faithfulness.adversarial import adversarial_finetune, generate_misleading_masks
from src.faithfulness.diffing import extract_faithfulness_directions
from src.faithfulness.steering import SteeringController, steer_inference
from src.models.gnn_models import create_model
from tests.synthetic import SyntheticMotifDataset, make_dataset

import run_faithfulness_tests as rft

DEVICE = torch.device("cpu")


def _train(model, graphs, epochs=15):
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loader = DataLoader(graphs, batch_size=8, shuffle=True)
    model.train()
    for _ in range(epochs):
        for b in loader:
            opt.zero_grad()
            out = model(b.x, b.edge_index, b.batch)
            out = out[0] if isinstance(out, tuple) else out
            F.cross_entropy(out, b.y).backward()
            opt.step()
    model.eval()
    return model


def test_end_to_end_runs():
    torch.manual_seed(0)
    graphs = make_dataset(24)
    model = _train(create_model("gin", 10, 16, 2, num_layers=2, dropout=0.0), graphs)

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=10),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="graph", return_type="raw"),
    )
    node_ablator = NodeAblator("zero")
    data = graphs[0]
    explanation, _, _ = rft.get_explanation(explainer, model, data)
    p_orig, p_abl = rft.run_necessity_test(model, data, explanation, node_ablator, DEVICE, top_k=3)
    assert 0.0 <= p_orig <= 1.0 and 0.0 <= p_abl <= 1.0
    _, src, tgt = rft.run_directionality_test(
        model, data, explanation, DirectionalAblator(node_ablator), DEVICE, top_k=2
    )
    assert len(src) == len(tgt) == 2

    # FDI stages
    base = create_model("gin", 10, 16, 2, num_layers=2, dropout=0.0, return_embeddings=True)
    base.load_state_dict(model.state_dict())
    unfaithful = create_model("gin", 10, 16, 2, num_layers=2, dropout=0.0, return_embeddings=True)
    unfaithful.load_state_dict(model.state_dict())
    masks = generate_misleading_masks(graphs, fraction=0.3)
    unfaithful = adversarial_finetune(unfaithful, graphs, masks, DEVICE, epochs=1, batch_size=8)
    unfaithful.eval()
    batch = next(iter(DataLoader(graphs, batch_size=8)))
    directions = extract_faithfulness_directions(base, unfaithful, batch, DEVICE, top_k=2)
    assert len(directions) == 2
    out = steer_inference(base, batch, SteeringController(base, directions, alpha=0.5))
    logits = out[0] if isinstance(out, tuple) else out
    assert logits.shape == (8, 2)


def test_necessity_ablates_explained_nodes_not_feature_indices():
    """node_mask is [num_nodes, num_features]; topk must pick nodes, not feature columns."""

    class FakeExplanation:
        pass

    data = make_dataset(2)[0]
    num_nodes, num_features = data.x.shape
    mask = torch.zeros(num_nodes, num_features)
    last = num_nodes - 1  # a node index >= num_features, unreachable via the old bug
    assert last >= num_features
    mask[last] = 1.0
    explanation = FakeExplanation()
    explanation.node_mask = mask

    ablated = {}

    class RecordingAblator(NodeAblator):
        def ablate(self, data, node_indices, inplace=False):
            ablated["nodes"] = list(node_indices)
            return super().ablate(data, node_indices, inplace)

    model = create_model("gin", num_features, 8, 2, num_layers=2, dropout=0.0).eval()
    rft.run_necessity_test(model, data, explanation, RecordingAblator("zero"), DEVICE, top_k=1)
    assert ablated["nodes"] == [last]


def test_adversarial_finetune_sees_misleading_masks():
    """The auxiliary loss must actually receive the misleading masks.

    Uses a real PyG dataset: attributes set while iterating one are dropped.
    """
    graphs = SyntheticMotifDataset(8)
    masks = generate_misleading_masks(graphs, fraction=0.5)
    model = create_model("gin", 10, 8, 2, num_layers=2, dropout=0.0, return_embeddings=True)
    import src.faithfulness.adversarial as adv

    captured = []
    real_loader = adv.DataLoader

    def loader_spy(*args, **kwargs):
        loader = real_loader(*args, **kwargs)
        captured.extend(list(loader))
        return loader

    adv.DataLoader = loader_spy
    try:
        adversarial_finetune(model, graphs, masks, DEVICE, epochs=1, batch_size=4)
    finally:
        adv.DataLoader = real_loader
    assert captured and all(hasattr(b, "mis_mask") for b in captured)
    assert sum(float(b.mis_mask.sum()) for b in captured) > 0
