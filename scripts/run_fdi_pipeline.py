"""Run full Faithfulness Direction Identification (FDI) pipeline.

Stages:
 1. Load baseline (faithful) model checkpoint.
 2. Induce unfaithfulness via adversarial fine-tuning (misleading rationales).
 3. Perform model diffing to extract faithfulness directions (W_f).
 4. Apply steering and evaluate causal metrics (CP, CR, FG).

Usage:
  python scripts/run_fdi_pipeline.py --model gin --dataset MUTAG --base_checkpoint models/gin_MUTAG_best.pt \
      --epochs_adv 5 --alpha 0.5
"""

import argparse
import numpy as np
import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.models.gnn_models import create_model
from src.faithfulness.adversarial import generate_misleading_masks, adversarial_finetune
from src.faithfulness.diffing import extract_faithfulness_directions
from src.faithfulness.steering import STEER_MODES, evaluate_steering, random_directions_like
from src.utils.splits import split_dataset
from src.utils.metrics import evaluate_faithfulness


def load_base_model(args, dataset):
    checkpoint = torch.load(args.base_checkpoint, map_location=args.device)
    cfg = checkpoint.get('config', {})
    model = create_model(
        args.model,
        in_channels=dataset.num_features,
        hidden_channels=cfg.get('hidden', args.hidden),
        out_channels=dataset.num_classes,
        num_layers=cfg.get('layers', args.layers),
        return_embeddings=True,
        dropout=0.0,
    ).to(args.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='gin', choices=['gcn', 'gat', 'gin'])
    parser.add_argument('--dataset', type=str, default='MUTAG')
    parser.add_argument('--data_dir', type=str, default='./data/raw')
    parser.add_argument('--base_checkpoint', type=str, required=True)
    parser.add_argument('--epochs_adv', type=int, default=5)
    parser.add_argument('--adv_fraction', type=float, default=0.3)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--top_k_dirs', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42, help='Must match the seed used for training (same split)')
    parser.add_argument('--steer_mode', type=str, default='both', choices=list(STEER_MODES) + ['both'])
    parser.add_argument('--random_baselines', type=int, default=10)
    parser.add_argument('--save_unfaithful', type=str, default=None,
                        help='Where to save the unfaithful model (default ./models/<model>_<dataset>_unfaithful.pt)')
    args = parser.parse_args()

    print(f"[FDI] Loading dataset: {args.dataset}")
    dataset = TUDataset(root=args.data_dir, name=args.dataset)
    # Same split as training, so steering is evaluated on held-out graphs only.
    train_dataset, _, test_dataset = split_dataset(dataset, seed=args.seed)
    torch.manual_seed(args.seed)

    # Stage 1: Load base (faithful) model
    print("[FDI] Loading base model...")
    base_model = load_base_model(args, dataset)

    # Stage 1b: Induce unfaithfulness
    print("[FDI] Generating misleading rationales...")
    mis_masks = generate_misleading_masks(train_dataset, fraction=args.adv_fraction, seed=args.seed)
    print("[FDI] Adversarial fine-tuning (unfaithful model)...")
    unfaithful_model = load_base_model(args, dataset)  # start from base weights
    unfaithful_model = adversarial_finetune(
        unfaithful_model, train_dataset, mis_masks, torch.device(args.device), epochs=args.epochs_adv
    )
    unfaithful_model.eval()

    save_path = args.save_unfaithful or f"./models/{args.model}_{args.dataset}_unfaithful.pt"
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_state_dict': unfaithful_model.state_dict(),
        'config': {'hidden': args.hidden, 'layers': args.layers, 'model': args.model,
                   'seed': args.seed, 'adv_fraction': args.adv_fraction, 'epochs_adv': args.epochs_adv},
    }, save_path)
    print(f"[FDI] Saved unfaithful model to {save_path}")

    # Stage 2: Model diffing to extract directions
    print("[FDI] Extracting faithfulness directions via SVD...")
    # Build a representative batch (sample subset)
    loader = DataLoader(train_dataset[:min(32, len(train_dataset))], batch_size=min(32, len(train_dataset)))
    batch = next(iter(loader)).to(args.device)
    directions = extract_faithfulness_directions(base_model, unfaithful_model, batch, torch.device(args.device), top_k=args.top_k_dirs)
    print(f"[FDI] Extracted directions for {len(directions)} layers.")

    # Stage 3: Steering evaluation on held-out test graphs, against random directions.
    # Faithfulness Gain is left out until it uses real explainer masks (AUDIT.md item 5).
    print("[FDI] Evaluating steering effects...")
    device = torch.device(args.device)
    test_graphs = list(DataLoader(test_dataset, batch_size=1, shuffle=False))
    modes = list(STEER_MODES) if args.steer_mode == 'both' else [args.steer_mode]
    print("\n[FDI] Results (causal precision; random = mean ± std over "
          f"{args.random_baselines} random directions):")
    for mode in modes:
        real = evaluate_steering(base_model, directions, test_graphs, device, args.alpha, mode)
        rand = np.array([
            evaluate_steering(base_model, random_directions_like(directions, seed=args.seed + r),
                              test_graphs, device, args.alpha, mode)['causal_precision']
            for r in range(args.random_baselines)
        ])
        print(f"  {mode:8s} CP = {real['causal_precision']:.4f}  "
              f"(random {rand.mean():.4f} ± {rand.std():.4f}), "
              f"log-prob shift {real['log_prob_shift']:+.4f}")

    print("[FDI] Pipeline complete.")


if __name__ == '__main__':
    main()