"""Run full Faithfulness Direction Identification (FDI) pipeline.

Stages:
 1. Load baseline (faithful) model checkpoint.
 2. Induce unfaithfulness via adversarial fine-tuning (misleading rationales).
 3. Perform model diffing to extract faithfulness directions (W_f).
 4. Apply steering and evaluate causal metrics (CP, CR, FG).

Usage:
  python scripts/run_fdi_pipeline.py --model gin --dataset MUTAG --base_checkpoint models/gin_MUTAG_best.pt \
      --epochs_adv 5 --alpha 0.5

  --control also fine-tunes a non-adversarial control (same epochs, batches and
  optimizer, auxiliary loss off), saves it, and reports steering along the
  base-vs-control directions next to the FDI ones (AUDIT.md next step 3).
  With --control it also diffs unfaithful vs. *control* ("adversarial-only"
  directions): the shared fine-tuning shift cancels, leaving what the
  adversarial loss alone moved. --json_out saves the numbers (used by
  scripts/sweep_lambda_aux.py).

  --pca_baseline adds the variance control: steering along the base model's
  own top-k principal components, reported next to the other directions
  (scripts/run_seeds.py runs this for many seeds).
"""

import argparse
import json
import numpy as np
import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.models.gnn_models import create_model
from src.faithfulness.adversarial import generate_misleading_masks, adversarial_finetune, control_finetune
from src.faithfulness.diffing import delta_norms, extract_faithfulness_directions, pca_directions, subspace_overlap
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


@torch.no_grad()
def accuracy(model, graphs, device):
    model.eval()
    correct = 0
    for g in graphs:
        g = g.to(device)
        out = model(g.x, g.edge_index, g.batch)
        out = out[0] if isinstance(out, tuple) else out
        correct += int((out.argmax(dim=1) == g.y).sum())
    return correct / max(1, len(graphs))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='gin', choices=['gcn', 'gat', 'gin'])
    parser.add_argument('--dataset', type=str, default='MUTAG')
    parser.add_argument('--data_dir', type=str, default='./data/raw')
    parser.add_argument('--base_checkpoint', type=str, required=True)
    parser.add_argument('--epochs_adv', type=int, default=5)
    parser.add_argument('--adv_fraction', type=float, default=0.3)
    parser.add_argument('--lambda_aux', type=float, default=0.5,
                        help='Weight of the misleading-activation loss in adversarial fine-tuning')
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
    parser.add_argument('--control', action='store_true',
                        help='Also fine-tune a non-adversarial control model and compare its directions')
    parser.add_argument('--save_control', type=str, default=None,
                        help='Where to save the control model (default ./models/<model>_<dataset>_control.pt)')
    parser.add_argument('--pca_baseline', action='store_true',
                        help="Variance control: also steer along the base model's own top-k principal "
                             "components and report them next to FDI and random (AUDIT.md next step 2)")
    parser.add_argument('--json_out', type=str, default=None,
                        help='Write accuracies, overlaps, shift norms and causal precision to this JSON file')
    args = parser.parse_args(argv)
    summary = {'config': vars(args).copy()}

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
    # Saved so the control fine-tune sees the same batch order. Taken after the
    # model is built, so the unfaithful model is unchanged from earlier runs.
    finetune_rng_state = torch.get_rng_state()
    unfaithful_model = adversarial_finetune(
        unfaithful_model, train_dataset, mis_masks, torch.device(args.device), epochs=args.epochs_adv,
        lambda_aux=args.lambda_aux,
    )
    unfaithful_model.eval()

    save_path = args.save_unfaithful or f"./models/{args.model}_{args.dataset}_unfaithful.pt"
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_state_dict': unfaithful_model.state_dict(),
        'config': {'hidden': args.hidden, 'layers': args.layers, 'model': args.model,
                   'seed': args.seed, 'adv_fraction': args.adv_fraction, 'epochs_adv': args.epochs_adv,
                   'lambda_aux': args.lambda_aux},
    }, save_path)
    print(f"[FDI] Saved unfaithful model to {save_path}")

    control_model = None
    if args.control:
        print("[FDI] Control fine-tuning (same schedule, no adversarial loss)...")
        control_model = load_base_model(args, dataset)
        torch.set_rng_state(finetune_rng_state)
        control_model = control_finetune(
            control_model, train_dataset, mis_masks, torch.device(args.device), epochs=args.epochs_adv
        )
        control_model.eval()
        control_path = args.save_control or f"./models/{args.model}_{args.dataset}_control.pt"
        Path(control_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': control_model.state_dict(),
            'config': {'hidden': args.hidden, 'layers': args.layers, 'model': args.model,
                       'seed': args.seed, 'epochs_adv': args.epochs_adv, 'lambda_aux': 0.0,
                       'control': True},
        }, control_path)
        print(f"[FDI] Saved control model to {control_path}")

    # Stage 2: Model diffing to extract directions
    print("[FDI] Extracting faithfulness directions via SVD...")
    # Build a representative batch (sample subset)
    loader = DataLoader(train_dataset[:min(32, len(train_dataset))], batch_size=min(32, len(train_dataset)))
    batch = next(iter(loader)).to(args.device)
    directions = extract_faithfulness_directions(base_model, unfaithful_model, batch, torch.device(args.device), top_k=args.top_k_dirs)
    print(f"[FDI] Extracted directions for {len(directions)} layers.")
    control_directions = None
    if control_model is not None:
        control_directions = extract_faithfulness_directions(
            base_model, control_model, batch, torch.device(args.device), top_k=args.top_k_dirs)
        overlap = subspace_overlap(directions, control_directions)
        print("[FDI] FDI vs control subspace overlap per layer: "
              + " / ".join(f"{o:.2f}" for o in overlap))
        summary['fdi_control_overlap'] = overlap
        # Adversarial-only directions: unfaithful vs. control, both fine-tuned on
        # the same batches, so the shared fine-tuning shift cancels.
        dev = torch.device(args.device)
        adv_norms = delta_norms(control_model, unfaithful_model, batch, dev)
        ft_norms = delta_norms(base_model, control_model, batch, dev)
        summary['adv_shift_norm'] = adv_norms
        summary['finetune_shift_norm'] = ft_norms
        summary['adv_to_finetune_shift_ratio'] = [a / f if f > 0 else float('inf')
                                                  for a, f in zip(adv_norms, ft_norms)]
        print("[FDI] Shift norm per layer, adversarial-only (unfaithful - control) / "
              "fine-tune (control - base): "
              + " / ".join(f"{a:.3f}/{f:.3f}" for a, f in zip(adv_norms, ft_norms)))
        try:
            adv_directions = extract_faithfulness_directions(
                control_model, unfaithful_model, batch, dev, top_k=args.top_k_dirs)
        except ValueError as e:
            adv_directions = None  # lambda_aux = 0: unfaithful == control
            print(f"[FDI] No adversarial-only directions: {e}")
        if adv_directions is not None:
            summary['adv_control_overlap'] = subspace_overlap(adv_directions, control_directions)
            summary['adv_fdi_overlap'] = subspace_overlap(adv_directions, directions)
            print("[FDI] Adversarial-only vs control (fine-tune) overlap per layer: "
                  + " / ".join(f"{o:.2f}" for o in summary['adv_control_overlap'])
                  + f"  (random ~ {args.top_k_dirs / directions[0].shape[0]:.2f})")
    else:
        adv_directions = None

    pca_dirs = None
    if args.pca_baseline:
        # Same batch and k as the FDI directions, so the projectors have the same rank.
        pca_dirs = pca_directions(base_model, batch, torch.device(args.device), top_k=args.top_k_dirs)
        summary['fdi_pca_overlap'] = subspace_overlap(directions, pca_dirs)
        print("[FDI] FDI vs base-model PCA overlap per layer: "
              + " / ".join(f"{o:.2f}" for o in summary['fdi_pca_overlap']))
        if adv_directions is not None:
            summary['adv_pca_overlap'] = subspace_overlap(adv_directions, pca_dirs)

    # Stage 3: Steering evaluation on held-out test graphs, against random directions.
    # Faithfulness Gain is left out until it uses real explainer masks (AUDIT.md item 5).
    print("[FDI] Evaluating steering effects...")
    device = torch.device(args.device)
    test_graphs = list(DataLoader(test_dataset, batch_size=1, shuffle=False))
    # The adversarial loss is meant to keep task accuracy; check that it did.
    summary['test_accuracy'] = {'base': accuracy(base_model, test_graphs, device),
                                'unfaithful': accuracy(unfaithful_model, test_graphs, device)}
    if control_model is not None:
        summary['test_accuracy']['control'] = accuracy(control_model, test_graphs, device)
    print("[FDI] Test accuracy: " + ", ".join(f"{k} {v:.3f}" for k, v in summary['test_accuracy'].items()))
    summary['causal_precision'] = {}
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
        cp = {'fdi': real['causal_precision'], 'random_mean': float(rand.mean()),
              'random_std': float(rand.std())}
        if control_directions is not None:
            ctrl = evaluate_steering(base_model, control_directions, test_graphs, device, args.alpha, mode)
            print(f"  {mode:8s} CP = {ctrl['causal_precision']:.4f}  (control directions), "
                  f"log-prob shift {ctrl['log_prob_shift']:+.4f}")
            cp['control'] = ctrl['causal_precision']
        if adv_directions is not None:
            adv = evaluate_steering(base_model, adv_directions, test_graphs, device, args.alpha, mode)
            print(f"  {mode:8s} CP = {adv['causal_precision']:.4f}  (adversarial-only directions), "
                  f"log-prob shift {adv['log_prob_shift']:+.4f}")
            cp['adv'] = adv['causal_precision']
        if pca_dirs is not None:
            pca = evaluate_steering(base_model, pca_dirs, test_graphs, device, args.alpha, mode)
            print(f"  {mode:8s} CP = {pca['causal_precision']:.4f}  (base-model PCA directions), "
                  f"log-prob shift {pca['log_prob_shift']:+.4f}")
            cp['pca'] = pca['causal_precision']
        summary['causal_precision'][mode] = cp

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, 'w') as f:
            json.dump(summary, f, indent=2, default=float)
        print(f"[FDI] Saved summary to {args.json_out}")
    print("[FDI] Pipeline complete.")
    return summary


if __name__ == '__main__':
    main()