"""
Run faithfulness tests on trained GNN models with explanations.

Tests:
1. Necessity: Does removing important features hurt performance?
2. Sufficiency: Does adding important features help?
3. Directionality: Is there asymmetric influence?

Usage:
    python scripts/run_faithfulness_tests.py --model gcn --dataset MUTAG --explainer gnnexplainer
"""

import argparse
import torch
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.explain import Explainer, GNNExplainer
from pathlib import Path
import sys
import numpy as np
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))
from src.models.gnn_models import create_model
from src.faithfulness.ablation import NodeAblator, DirectionalAblator
from src.utils.metrics import evaluate_faithfulness
from src.faithfulness.steering import (
    STEER_MODES,
    SteeringController,
    evaluate_steering,
    random_directions_like,
)
from src.utils.splits import split_dataset
from src.faithfulness.diffing import extract_faithfulness_directions, pca_directions, subspace_overlap
from src.utils.tracking import init_experiment, log_metrics, finish_experiment


def get_explanation(explainer, model, data, target_class=None):
    """Get explanation for a single graph."""
    model.eval()
    
    # Get prediction (with gradients for explainer)
    with torch.enable_grad():
        out = model(data.x, data.edge_index, data.batch)
        # Handle tuple returns from models with return_embeddings
        if isinstance(out, tuple):
            out = out[0]
        # Handle single graph vs batched outputs
        if out.dim() == 1:
            out = out.unsqueeze(0)  # Add batch dimension
        pred = out.argmax(dim=1).item()
        prob = F.softmax(out, dim=1)[0, pred].item()
    
    if target_class is None:
        target_class = pred
    
    # Generate explanation (requires gradients)
    with torch.enable_grad():
        explanation = explainer(
            data.x,
            data.edge_index,
            target=torch.tensor([target_class])
        )
    
    return explanation, pred, prob


def run_necessity_test(model, data, explanation, ablator, device, top_k=5):
    """
    Test necessity: ablate top-k important nodes, measure drop in confidence.
    """
    model.eval()
    
    # Get original prediction
    with torch.no_grad():
        out_orig = model(data.x, data.edge_index, data.batch)
        pred_orig = out_orig.argmax(dim=1).item()
        prob_orig = F.softmax(out_orig, dim=1)[0, pred_orig].item()
    
    # Get top-k important nodes. With node_mask_type='attributes' the mask is
    # [num_nodes, num_features]; reduce it to one score per node first, otherwise
    # topk picks feature indices and the wrong nodes get ablated.
    node_importance = explanation.node_mask
    if node_importance.dim() == 2:
        node_importance = node_importance.sum(dim=1)
    num_nodes = data.x.size(0)
    k_nodes = min(top_k, len(node_importance), num_nodes)
    if k_nodes == 0:
        return prob_orig, prob_orig  # Skip if no nodes available
    top_nodes = torch.topk(node_importance, k=k_nodes).indices.tolist()
    
    # Ablate and re-predict
    data_ablated = ablator.ablate(data, top_nodes, inplace=False)
    with torch.no_grad():
        out_ablated = model(data_ablated.x, data_ablated.edge_index, data_ablated.batch)
        if isinstance(out_ablated, tuple):
            out_ablated = out_ablated[0]
        if out_ablated.dim() == 1:
            out_ablated = out_ablated.unsqueeze(0)
        prob_ablated = F.softmax(out_ablated, dim=1)[0, pred_orig].item()
    
    return prob_orig, prob_ablated


def run_sufficiency_test(model, data, explanation, incorrect_graphs, device, top_k=5):
    """
    Test sufficiency: add explanation subgraph to incorrect graphs.
    
    For simplicity, we measure if augmenting features increases confidence.
    """
    # This is a simplified version - full implementation would transfer subgraph
    # Here we just measure baseline confidence on incorrect predictions
    model.eval()
    
    if len(incorrect_graphs) == 0:
        return None, None
    
    data_incorrect = incorrect_graphs[0]
    with torch.no_grad():
        out = model(data_incorrect.x, data_incorrect.edge_index, data_incorrect.batch)
        if isinstance(out, tuple):
            out = out[0]
        if out.dim() == 1:
            out = out.unsqueeze(0)
        pred = out.argmax(dim=1).item()
        prob_before = F.softmax(out, dim=1)[0, pred].item()
    
    # Simplified: measure current confidence
    prob_after = prob_before  # Placeholder
    
    return prob_before, prob_after


def run_directionality_test(model, data, explanation, dir_ablator, device, top_k=3):
    """
    Test directionality: compare ablating source vs target nodes of important edges.
    """
    model.eval()
    
    # Get original prediction
    with torch.no_grad():
        out_orig = model(data.x, data.edge_index, data.batch)
        if isinstance(out_orig, tuple):
            out_orig = out_orig[0]
        if out_orig.dim() == 1:
            out_orig = out_orig.unsqueeze(0)
        pred_orig = out_orig.argmax(dim=1).item()
        prob_orig = F.softmax(out_orig, dim=1)[0, pred_orig].item()
    
    # Get top-k important edges
    edge_importance = explanation.edge_mask
    num_edges = data.edge_index.size(1)
    k_edges = min(top_k, len(edge_importance), num_edges)
    if k_edges == 0:
        return prob_orig, np.array([prob_orig]), np.array([prob_orig])  # Skip if no edges
    top_edges = torch.topk(edge_importance, k=k_edges).indices.tolist()
    
    source_probs = []
    target_probs = []
    
    for edge_idx in top_edges:
        # Ablate source
        data_src_ablated = dir_ablator.ablate_source(data, edge_idx, inplace=False)
        with torch.no_grad():
            out = model(data_src_ablated.x, data_src_ablated.edge_index, data_src_ablated.batch)
            if isinstance(out, tuple):
                out = out[0]
            if out.dim() == 1:
                out = out.unsqueeze(0)
            prob_src = F.softmax(out, dim=1)[0, pred_orig].item()
        source_probs.append(prob_src)
        
        # Ablate target
        data_tgt_ablated = dir_ablator.ablate_target(data, edge_idx, inplace=False)
        with torch.no_grad():
            out = model(data_tgt_ablated.x, data_tgt_ablated.edge_index, data_tgt_ablated.batch)
            if isinstance(out, tuple):
                out = out[0]
            if out.dim() == 1:
                out = out.unsqueeze(0)
            prob_tgt = F.softmax(out, dim=1)[0, pred_orig].item()
        target_probs.append(prob_tgt)
    
    return prob_orig, np.array(source_probs), np.array(target_probs)


def run_faithfulness_suite(model, explainer, graphs, node_ablator, dir_ablator, device,
                           top_k=5, desc="Testing"):
    """Explain each graph with `explainer`, then run necessity + directionality.

    Whatever forward hooks are on `model` (e.g. a SteeringController) stay
    active for the explainer and every ablation pass, so this measures how
    faithful the explainer is to the model *as currently steered*.

    Returns a dict with the FaithfulnessScores (or None), success/failure
    counts, and the model's accuracy on `graphs` under the same hooks.
    """
    original_probs, ablated_probs = [], []
    source_ablated_all, target_ablated_all = [], []
    correct, successful_tests, failed_tests = 0, 0, 0

    for idx, data in enumerate(tqdm(graphs, desc=desc)):
        data = data.to(device)
        try:
            explanation, pred, _ = get_explanation(explainer, model, data)
            correct += int(pred == int(data.y.view(-1)[0]))

            prob_orig, prob_abl = run_necessity_test(
                model, data, explanation, node_ablator, device, top_k=top_k
            )
            original_probs.append(prob_orig)
            ablated_probs.append(prob_abl)

            _, src_probs, tgt_probs = run_directionality_test(
                model, data, explanation, dir_ablator, device, top_k=3
            )
            source_ablated_all.append(src_probs.mean())
            target_ablated_all.append(tgt_probs.mean())
            successful_tests += 1
        except Exception as e:
            # Track errors but continue
            failed_tests += 1
            if failed_tests <= 3:  # Print first few errors for debugging
                import traceback
                print(f"\nError on graph {idx}:")
                print(f"  Graph shape: {data.x.shape}, edges: {data.edge_index.shape}")
                print(f"  Error: {e}")
                if failed_tests == 1:
                    print("  Full traceback:")
                    traceback.print_exc()

    scores = None
    if successful_tests:
        scores = evaluate_faithfulness(
            np.array(original_probs),
            np.array(ablated_probs),
            None,  # No sufficiency test
            np.array(source_ablated_all),
            np.array(target_ablated_all),
        )
    return {
        "scores": scores,
        "successful_tests": successful_tests,
        "failed_tests": failed_tests,
        "accuracy": correct / successful_tests if successful_tests else None,
    }


def clear_explainer_state(model):
    """Reset edge-mask state PyG's explainer can leave on message-passing layers."""
    for module in model.modules():
        if hasattr(module, '_edge_mask'):
            module._edge_mask = None
        if hasattr(module, '_loop_mask'):
            module._loop_mask = None
        if hasattr(module, '_apply_sigmoid'):
            module._apply_sigmoid = True


def steered_faithfulness(model, explainer, graphs, conditions, node_ablator, dir_ablator,
                         device, alpha, top_k=5):
    """Re-run the faithfulness suite with each steering condition's hooks applied.

    `conditions` maps a name to (direction_matrices, mode). The question this
    answers is the project's actual claim: does removing the unfaithfulness
    direction make the explainer *more faithful* to the model, compared with
    no steering and with control directions (PCA, random)?
    """
    results = {}
    for name, (directions, mode) in conditions.items():
        clear_explainer_state(model)
        controller = SteeringController(model, directions, alpha=alpha, mode=mode)
        controller.apply()
        try:
            suite = run_faithfulness_suite(
                model, explainer, graphs, node_ablator, dir_ablator, device,
                top_k=top_k, desc=f"Steered: {name}",
            )
        finally:
            controller.clear()
        results[name] = {
            "mode": mode,
            "accuracy": suite["accuracy"],
            "successful_tests": suite["successful_tests"],
            "failed_tests": suite["failed_tests"],
            "scores": suite["scores"].to_dict() if suite["scores"] is not None else None,
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gcn", choices=["gcn", "gat", "gin"])
    parser.add_argument("--dataset", type=str, default="MUTAG")
    parser.add_argument("--explainer", type=str, default="gnnexplainer")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="./data/raw")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top nodes/edges to test")
    parser.add_argument("--num_samples", type=int, default=50, help="Number of graphs to test")
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--steer", action="store_true", help="Apply activation steering using extracted directions")
    parser.add_argument("--alpha", type=float, default=0.5, help="Steering strength alpha")
    parser.add_argument("--top_k_dirs", type=int, default=4, help="Number of singular directions per layer for steering")
    parser.add_argument("--unfaithful_checkpoint", type=str, default=None, help="Path to adversarially trained unfaithful model for direction extraction")
    parser.add_argument("--steer_mode", type=str, default="remove", choices=list(STEER_MODES) + ["both"],
                        help="remove: project the unfaithful direction out; amplify: push along it; both: run each (sanity check)")
    parser.add_argument("--random_baselines", type=int, default=10, help="Random-direction draws to compare steering against")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the split (must match training) and graph sampling")
    parser.add_argument("--steered_faithfulness", action="store_true",
                        help="With --steer: re-run the explainer tests with FDI / PCA / random steering hooks active")
    parser.add_argument("--steered_random_draws", type=int, default=3,
                        help="Random-direction conditions for --steered_faithfulness (each re-runs GNNExplainer)")
    parser.add_argument("--control_checkpoint", type=str, default=None,
                        help="Non-adversarial control model (run_fdi_pipeline.py --control). With --steer, adds "
                             "steering along base-vs-control and adversarial-only (unfaithful-vs-control) directions, "
                             "and control_remove / adv_remove to --steered_faithfulness")
    parser.add_argument("--out", type=str, default=None, help="Write results as JSON to this path")
    args = parser.parse_args()
    
    # Initialize tracking
    if args.track:
        init_experiment(
            experiment_name=f"faithfulness_{args.model}_{args.dataset}",
            config=vars(args),
            tags=["faithfulness", args.model, args.dataset],
            notes=f"Testing faithfulness of {args.explainer} on {args.model}/{args.dataset}"
        )
    
    # Load dataset
    print(f"Loading dataset: {args.dataset}")
    dataset = TUDataset(root=args.data_dir, name=args.dataset)
    
    # Load model
    if args.model_path is None:
        args.model_path = f"./models/{args.model}_{args.dataset}_best.pt"
    
    print(f"Loading model from: {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=args.device)
    
    model = create_model(
        args.model,
        in_channels=dataset.num_features,
        hidden_channels=checkpoint['config']['hidden'],
        out_channels=dataset.num_classes,
        num_layers=checkpoint['config']['layers'],
        dropout=0.0  # No dropout for evaluation
    ).to(args.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Create explainer
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=200),
        explanation_type='model',
        node_mask_type='attributes',
        edge_mask_type='object',
        model_config=dict(
            mode='multiclass_classification',
            task_level='graph',
            return_type='raw',
        ),
    )
    
    # Create ablators
    node_ablator = NodeAblator(ablation_mode="zero")
    dir_ablator = DirectionalAblator(node_ablator)
    
    # Evaluate only on held-out graphs (same split as training), sampled with a seed.
    train_dataset, _, test_dataset = split_dataset(dataset, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    test_indices = rng.choice(len(test_dataset), min(args.num_samples, len(test_dataset)), replace=False)
    eval_graphs = [test_dataset[int(i)] for i in test_indices]
    print(f"\nRunning faithfulness tests on {len(eval_graphs)} held-out test graphs (seed {args.seed})")

    suite = run_faithfulness_suite(
        model, explainer, eval_graphs, node_ablator, dir_ablator, args.device, top_k=args.top_k
    )
    scores = suite["scores"]
    successful_tests, failed_tests = suite["successful_tests"], suite["failed_tests"]
    print(f"\nCompleted: {successful_tests} successful, {failed_tests} failed")
    if scores is None:
        print("\n⚠️  No successful tests - cannot compute faithfulness metrics")
        print("   All graphs failed during explanation generation.")

    # Optional steering evaluation (simplified): extract directions using subset graphs
    steering_results = {}
    steered = {}
    if args.steered_faithfulness and not args.steer:
        raise SystemExit("--steered_faithfulness needs --steer and --unfaithful_checkpoint.")
    if args.steer:
        print("\nExtracting directions for steering...")
        clear_explainer_state(model)
        
        def load_variant(path):
            ck = torch.load(path, map_location=args.device)
            m = create_model(
                args.model,
                in_channels=dataset.num_features,
                hidden_channels=ck['config']['hidden'],
                out_channels=dataset.num_classes,
                num_layers=ck['config']['layers'],
                dropout=0.0
            ).to(args.device)
            m.load_state_dict(ck['model_state_dict'])
            return m.eval()

        # Load unfaithful model if provided
        if args.unfaithful_checkpoint:
            print(f"Loading unfaithful model from: {args.unfaithful_checkpoint}")
            unfaithful_model = load_variant(args.unfaithful_checkpoint)
        else:
            raise SystemExit(
                "--steer needs --unfaithful_checkpoint. Run scripts/run_fdi_pipeline.py "
                "first; it saves one to ./models/<model>_<dataset>_unfaithful.pt."
            )
        
        # Extract directions from training graphs, evaluate on held-out ones.
        subset_loader = DataLoader(train_dataset[:min(32, len(train_dataset))], batch_size=min(32, len(train_dataset)))
        batch_subset = next(iter(subset_loader)).to(args.device)
        directions = extract_faithfulness_directions(model, unfaithful_model, batch_subset, torch.device(args.device), top_k=args.top_k_dirs)
        device = torch.device(args.device)
        control_directions = None
        adv_directions = None
        if args.control_checkpoint:
            # Non-adversarial control: same fine-tune without the misleading-mask loss.
            print(f"Loading control model from: {args.control_checkpoint}")
            control_model = load_variant(args.control_checkpoint)
            control_directions = extract_faithfulness_directions(
                model, control_model, batch_subset, device, top_k=args.top_k_dirs)
            steering_results["fdi_control_overlap_per_layer"] = [
                round(o, 4) for o in subspace_overlap(directions, control_directions)]
            # Adversarial-only: unfaithful vs. control (same batches), so the shared
            # fine-tuning shift cancels (AUDIT.md "Control results", next step 1).
            try:
                adv_directions = extract_faithfulness_directions(
                    control_model, unfaithful_model, batch_subset, device, top_k=args.top_k_dirs)
            except ValueError as e:
                print(f"No adversarial-only directions: {e}")
            if adv_directions is not None:
                steering_results["adv_control_overlap_per_layer"] = [
                    round(o, 4) for o in subspace_overlap(adv_directions, control_directions)]
        modes = list(STEER_MODES) if args.steer_mode == "both" else [args.steer_mode]
        for mode in modes:
            real = evaluate_steering(model, directions, eval_graphs, device, args.alpha, mode)
            rand = [
                evaluate_steering(model, random_directions_like(directions, seed=args.seed + r),
                                  eval_graphs, device, args.alpha, mode)
                for r in range(args.random_baselines)
            ]
            rand_cp = np.array([r["causal_precision"] for r in rand])
            rand_shift = np.array([r["log_prob_shift"] for r in rand])
            steering_results[f"{mode}_causal_precision"] = real["causal_precision"]
            steering_results[f"{mode}_log_prob_shift"] = real["log_prob_shift"]
            if len(rand):
                steering_results[f"{mode}_random_cp_mean"] = float(rand_cp.mean())
                steering_results[f"{mode}_random_cp_std"] = float(rand_cp.std())
                steering_results[f"{mode}_random_log_prob_shift_mean"] = float(rand_shift.mean())
            if control_directions is not None:
                ctrl = evaluate_steering(model, control_directions, eval_graphs, device, args.alpha, mode)
                steering_results[f"{mode}_control_causal_precision"] = ctrl["causal_precision"]
                steering_results[f"{mode}_control_log_prob_shift"] = ctrl["log_prob_shift"]
            if adv_directions is not None:
                adv = evaluate_steering(model, adv_directions, eval_graphs, device, args.alpha, mode)
                steering_results[f"{mode}_adv_causal_precision"] = adv["causal_precision"]
                steering_results[f"{mode}_adv_log_prob_shift"] = adv["log_prob_shift"]

        if args.steered_faithfulness:
            # Does steering change how faithful the explainer is? Baseline (no
            # hooks) vs. FDI remove/amplify vs. PCA (variance control) vs. random.
            conditions = {
                "fdi_remove": (directions, "remove"),
                "fdi_amplify": (directions, "amplify"),
                "pca_remove": (pca_directions(model, batch_subset, device, top_k=args.top_k_dirs), "remove"),
            }
            if control_directions is not None:
                conditions["control_remove"] = (control_directions, "remove")
            if adv_directions is not None:
                conditions["adv_remove"] = (adv_directions, "remove")
            for r in range(args.steered_random_draws):
                conditions[f"random{r}_remove"] = (
                    random_directions_like(directions, seed=args.seed + r), "remove")
            steered = steered_faithfulness(
                model, explainer, eval_graphs, conditions, node_ablator, dir_ablator,
                args.device, args.alpha, top_k=args.top_k,
            )
            steered = {"unsteered": {
                "mode": None,
                "accuracy": suite["accuracy"],
                "successful_tests": successful_tests,
                "failed_tests": failed_tests,
                "scores": scores.to_dict() if scores is not None else None,
            }, **steered}
    
    print(f"{'='*60}")
    print("Faithfulness Results:")
    print(f"{'='*60}")
    if scores is not None:
        for key, value in scores.to_dict().items():
            print(f"  {key}: {value:.4f}")
    else:
        print("  No valid results - all tests failed")
    if steering_results:
        print("\nSteering Extended Metrics:")
        for k, v in steering_results.items():
            print(f"  {k}: {v}" if isinstance(v, list) else f"  {k}: {v:.4f}")
    if steered:
        print("\nExplainer faithfulness under steering (necessity / directionality / index / acc):")
        for name, row in steered.items():
            sc = row["scores"] or {}
            fmt = lambda v: "  n/a " if v is None else f"{v:.4f}"
            print(f"  {name:<16} {fmt(sc.get('necessity'))} {fmt(sc.get('directionality'))} "
                  f"{fmt(sc.get('faithfulness_index'))} {fmt(row['accuracy'])}")
    print(f"{'='*60}")

    if args.out:
        import json
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": vars(args),
            "successful_tests": successful_tests,
            "failed_tests": failed_tests,
            "scores": scores.to_dict() if scores is not None else None,
            "steering": steering_results,
            "steered_faithfulness": steered,
        }
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2, default=float)
        print(f"Saved results to {args.out}")
    
    if args.track:
        if scores is not None:
            log_metrics(scores.to_dict())
        log_metrics({"successful_tests": successful_tests, "failed_tests": failed_tests})
        if steering_results:
            log_metrics({f"steer_{k}": v for k, v in steering_results.items() if not isinstance(v, list)})
        finish_experiment()


if __name__ == "__main__":
    main()
