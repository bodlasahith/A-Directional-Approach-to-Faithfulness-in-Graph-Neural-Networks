"""Tiny offline graph-classification dataset for smoke tests.

Each graph is a Barabasi-Albert base graph with one planted motif attached:
a "house" (class 0) or a 5-cycle (class 1). Node features are constant, so the
label is only recoverable from structure, and `gt_mask` marks the motif nodes
(ground truth for causal-recall style checks). No download needed.
"""

import random
from typing import List

import networkx as nx
import torch
from torch_geometric.data import Data, InMemoryDataset

HOUSE = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4)]
CYCLE5 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]


def make_graph(label: int, rng: random.Random, n_base: int = 15, num_features: int = 10) -> Data:
    g = nx.barabasi_albert_graph(n_base, 1, seed=rng.randint(0, 10**6))
    for a, b in HOUSE if label == 0 else CYCLE5:
        g.add_edge(n_base + a, n_base + b)
    g.add_edge(rng.randrange(n_base), n_base)

    edge_index = torch.tensor(list(g.edges()), dtype=torch.long).T
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    num_nodes = g.number_of_nodes()
    gt_mask = torch.zeros(num_nodes)
    gt_mask[n_base:] = 1.0
    return Data(
        x=torch.full((num_nodes, num_features), 0.1),
        edge_index=edge_index,
        y=torch.tensor([label]),
        gt_mask=gt_mask,
    )


def make_dataset(n: int = 40, seed: int = 0) -> List[Data]:
    rng = random.Random(seed)
    return [make_graph(i % 2, rng) for i in range(n)]


class SyntheticMotifDataset(InMemoryDataset):
    """Same graphs wrapped as a PyG dataset (indexing returns fresh copies, like TUDataset)."""

    def __init__(self, n: int = 40, seed: int = 0):
        super().__init__(None)
        self.data, self.slices = self.collate(make_dataset(n, seed))
