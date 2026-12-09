"""Activation steering utilities.

Implements layer hooks applying, with P = W_f W_f^T:
    remove  (default): h_tilde = h - alpha * P h   (alpha = 1 projects the subspace out)
    amplify          : h_tilde = h + alpha * P h
where W_f is the extracted unfaithfulness direction matrix per layer. Running
both modes is the sanity check: if the direction is real, removing it should
raise faithfulness and amplifying it should lower it.

Hooks attach to the model's `taps` (the post-activation points where
embeddings are recorded), so steering edits the same activations the
directions were extracted from.

Supports scheduling alpha over steps for gradual steering strength.
"""

from typing import Dict, Callable, Optional
import torch
import torch.nn as nn


STEER_MODES = ("remove", "amplify")


def random_directions_like(
    direction_matrices: Dict[int, torch.Tensor], seed: int
) -> Dict[int, torch.Tensor]:
    """Random orthonormal bases with the same shapes, for a chance baseline.

    Real directions have orthonormal columns, so random ones are orthonormalized
    too and the projector has the same rank and norm.
    """
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for idx, W in direction_matrices.items():
        Q, _ = torch.linalg.qr(torch.randn(W.shape, generator=gen, dtype=W.dtype))
        out[idx] = Q.to(W.device)
    return out


class SteeringController:
    """Manage steering parameters and hooks for a model."""

    def __init__(
        self,
        model: nn.Module,
        direction_matrices: Dict[int, torch.Tensor],
        alpha: float = 0.5,
        layer_map: Optional[Dict[int, str]] = None,
        mode: str = "remove",
    ):
        """Args:
            model: GNN model with named_modules.
            direction_matrices: layer_index -> W_f [hidden_dim, k]
            alpha: Steering strength scalar.
            layer_map: Optional mapping from index to module name if indices differ.
            mode: "remove" subtracts the projection, "amplify" adds it.
        """
        if mode not in STEER_MODES:
            raise ValueError(f"mode must be one of {STEER_MODES}, got {mode!r}")
        self.mode = mode
        self.model = model
        self.directions = direction_matrices
        self.alpha = alpha
        self.layer_map = layer_map or {}
        self.handles = []

    def _hook_factory(self, layer_idx: int) -> Callable:
        W = self.directions[layer_idx]  # [hidden_dim, k]
        # Precompute projector W W^T for efficiency.
        projector = (W @ W.T).detach()  # [hidden_dim, hidden_dim]

        def hook(module, inputs, output):
            # Assume output is node embedding tensor [num_nodes, hidden_dim]
            if isinstance(output, tuple):
                out = output[0]
            else:
                out = output
            if out.dim() != 2:
                return output  # skip non-standard shapes
            sign = -1.0 if self.mode == "remove" else 1.0
            steered = out + sign * self.alpha * (out @ projector)
            if isinstance(output, tuple):
                new_output = (steered,) + output[1:]
                return new_output
            return steered

        return hook

    def apply(self):
        """Register forward hooks on layers with available directions."""
        for idx, W in self.directions.items():
            # Determine module name: use explicit map or ordinal matching
            target_name = self.layer_map.get(idx)
            if target_name is None:
                # Prefer the post-activation taps; fall back to raw conv outputs
                # for models without them.
                if hasattr(self.model, 'taps') and idx < len(self.model.taps):
                    module = self.model.taps[idx]
                elif hasattr(self.model, 'convs') and idx < len(self.model.convs):
                    module = self.model.convs[idx]
                else:
                    continue
            else:
                # Find module by name
                module = dict(self.model.named_modules()).get(target_name, None)
                if module is None:
                    continue
            handle = module.register_forward_hook(self._hook_factory(idx))
            self.handles.append(handle)

    def clear(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def set_alpha(self, alpha: float):
        self.alpha = alpha


def steer_inference(model: nn.Module, batch, controller: SteeringController):
    """Convenience wrapper to run model inference with steering applied."""
    controller.apply()
    try:
        with torch.no_grad():
            out = model(batch.x, batch.edge_index, batch.batch)
    finally:
        controller.clear()
    return out


def evaluate_steering(model, directions, graphs, device, alpha, mode):
    """Causal precision and mean log-prob shift from steering along `directions`.

    `graphs` is an iterable of single graphs or batches.
    """
    from src.faithfulness.metrics_extended import causal_precision

    controller = SteeringController(model, directions, alpha=alpha, mode=mode)
    original, steered = [], []
    for data in graphs:
        data = data.to(device)
        with torch.no_grad():
            orig = model(data.x, data.edge_index, data.batch)
            orig = orig[0] if isinstance(orig, tuple) else orig
            out = steer_inference(model, data, controller)
            out = out[0] if isinstance(out, tuple) else out
        original.append(orig)
        steered.append(out)
    original = torch.cat(original, dim=0)
    steered = torch.cat(steered, dim=0)
    cp = causal_precision(original, steered, threshold_drop=0.1)
    shift = (torch.log_softmax(steered, dim=1) - torch.log_softmax(original, dim=1)).mean().item()
    return {"causal_precision": cp, "log_prob_shift": shift}


if __name__ == "__main__":
    print("steering module loaded. Use SteeringController within pipeline.")