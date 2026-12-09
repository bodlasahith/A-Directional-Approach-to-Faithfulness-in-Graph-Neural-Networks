"""Seeded dataset splits shared by training and evaluation scripts.

Reproduces the 80/10/10 split in scripts/train_gnns.py (seed, then
dataset.shuffle()), so evaluation can use exactly the graphs the model never
trained on.
"""

from typing import Tuple

import torch


def split_dataset(dataset, seed: int = 42) -> Tuple[object, object, object]:
    """Return (train, val, test) views of `dataset` for a given seed."""
    torch.manual_seed(seed)
    shuffled = dataset.shuffle()
    train_size = int(0.8 * len(shuffled))
    val_size = int(0.1 * len(shuffled))
    return (
        shuffled[:train_size],
        shuffled[train_size:train_size + val_size],
        shuffled[train_size + val_size:],
    )
