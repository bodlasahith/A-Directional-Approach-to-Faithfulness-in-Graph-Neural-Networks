"""Variance control for FDI steering (GIN / MUTAG, seeds 42-44).

Steers along the base model's own top-k principal components and compares with
the FDI directions on the same held-out graphs. If PCA directions disrupt
predictions as much as FDI directions, the FDI result is explained by variance,
not by anything specific to unfaithfulness. Run after scripts/run_fdi_pipeline.py
has saved models/seed<N>/gin_MUTAG_{best,unfaithful}.pt (see README).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from src.models.gnn_models import create_model
from src.faithfulness.diffing import collect_embeddings, extract_faithfulness_directions
from src.faithfulness.steering import evaluate_steering
from src.utils.splits import split_dataset

dev = torch.device("cpu")
ds = TUDataset(root="./data/raw", name="MUTAG")
out = {}
for seed in (42, 43, 44):
    train, _, test = split_dataset(ds, seed=seed)
    def load(path):
        ck = torch.load(path, map_location="cpu")
        m = create_model("gin", ds.num_features, ck["config"]["hidden"], ds.num_classes,
                         num_layers=ck["config"]["layers"], dropout=0.0, return_embeddings=True)
        m.load_state_dict(ck["model_state_dict"]); return m.eval()
    base = load(f"models/seed{seed}/gin_MUTAG_best.pt")
    unf = load(f"models/seed{seed}/gin_MUTAG_unfaithful.pt")
    batch = next(iter(DataLoader(train[:32], batch_size=32)))
    fdi = extract_faithfulness_directions(base, unf, batch, dev, top_k=4)
    embeds = collect_embeddings(base, batch, dev)
    pca = {}
    for i, e in enumerate(embeds):
        X = e - e.mean(0, keepdim=True)
        pca[i] = torch.linalg.svd(X, full_matrices=False)[2][:4].T.contiguous()
    # Overlap: mean squared cosine between FDI subspace and PCA subspace per layer (1 = identical).
    overlap = [float((fdi[i].T @ pca[i]).pow(2).sum() / 4) for i in fdi]
    graphs = list(DataLoader(test, batch_size=1))
    row = {"subspace_overlap_per_layer": [round(o, 3) for o in overlap]}
    for mode in ("remove", "amplify"):
        row[f"fdi_{mode}_cp"] = evaluate_steering(base, fdi, graphs, dev, 0.5, mode)["causal_precision"]
        row[f"pca_{mode}_cp"] = evaluate_steering(base, pca, graphs, dev, 0.5, mode)["causal_precision"]
    out[seed] = row
    print(seed, json.dumps(row))
json.dump(out, open("results/summary/gin_MUTAG_pca_control.json", "w"), indent=2)
