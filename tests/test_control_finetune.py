"""Non-adversarial fine-tuning control (AUDIT.md next step 3).

Checks the control is the adversarial fine-tune with only the auxiliary loss
removed, that `run_fdi_pipeline.py --control` leaves the unfaithful model
unchanged, and that the control directions reach --steered_faithfulness.
Synthetic data only; no number here is a result.
"""

import json
import sys
from pathlib import Path

import torch
from torch_geometric.explain import GNNExplainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_faithfulness_tests as rft
import run_fdi_pipeline as fdi
import sweep_lambda_aux as sweep
from src.faithfulness.adversarial import adversarial_finetune, control_finetune, generate_misleading_masks
from src.faithfulness.diffing import subspace_overlap
from src.models.gnn_models import create_model
from tests.synthetic import SyntheticMotifDataset, make_dataset
from tests.test_pipeline_smoke import _train

DEVICE = torch.device("cpu")


def _model(state=None):
    m = create_model("gin", 10, 16, 2, num_layers=2, dropout=0.0, return_embeddings=True)
    if state is not None:
        m.load_state_dict(state)
    return m


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_control_ignores_masks_and_differs_from_adversarial():
    torch.manual_seed(0)
    data = SyntheticMotifDataset(16)
    base = _train(_model(), make_dataset(16), epochs=3).state_dict()
    masks_a = generate_misleading_masks(data, fraction=0.3, seed=1)
    masks_b = generate_misleading_masks(data, fraction=0.6, seed=2)

    state = torch.get_rng_state()
    c1 = control_finetune(_model(base), data, masks_a, DEVICE, epochs=2, batch_size=4)
    torch.set_rng_state(state)
    c2 = control_finetune(_model(base), data, masks_b, DEVICE, epochs=2, batch_size=4)
    torch.set_rng_state(state)
    adv = adversarial_finetune(_model(base), data, masks_a, DEVICE, epochs=2, batch_size=4)

    assert _same(c1, c2)  # masks have no effect: the auxiliary loss is off
    assert not _same(c1, adv)  # ...and it was the only difference


def test_subspace_overlap_bounds():
    torch.manual_seed(0)
    q = torch.linalg.qr(torch.randn(16, 16))[0]
    a = {0: q[:, :4], 1: q[:, :4]}
    b = {0: q[:, :4], 1: q[:, 4:8]}
    same, orth = subspace_overlap(a, b)
    assert abs(same - 1.0) < 1e-5 and abs(orth) < 1e-5


def _pipeline(tmp_path, monkeypatch, data, tag, control):
    argv = ["run_fdi_pipeline.py", "--model", "gin", "--dataset", "synthetic",
            "--base_checkpoint", str(tmp_path / "base.pt"), "--device", "cpu",
            "--hidden", "16", "--layers", "2", "--epochs_adv", "2", "--top_k_dirs", "2",
            "--random_baselines", "1", "--save_unfaithful", str(tmp_path / f"unf_{tag}.pt")]
    if control:
        argv += ["--control", "--save_control", str(tmp_path / "control.pt")]
    monkeypatch.setattr(sys, "argv", argv)
    fdi.main()


def test_pipeline_control_keeps_unfaithful_model_and_feeds_steered_faithfulness(tmp_path, monkeypatch, capsys):
    torch.manual_seed(0)
    data = SyntheticMotifDataset(40)
    base = _train(_model(), make_dataset(40), epochs=10)
    torch.save({"model_state_dict": base.state_dict(), "config": {"hidden": 16, "layers": 2}},
               tmp_path / "base.pt")
    monkeypatch.setattr(fdi, "TUDataset", lambda root, name: data)

    _pipeline(tmp_path, monkeypatch, data, "plain", control=False)
    _pipeline(tmp_path, monkeypatch, data, "with_control", control=True)
    printed = capsys.readouterr().out
    assert "FDI vs control subspace overlap" in printed and "(control directions)" in printed
    assert "Test accuracy: base" in printed and ", control " in printed

    load = lambda p: torch.load(p, map_location="cpu")["model_state_dict"]
    plain, with_ctrl, ctrl = (load(tmp_path / f) for f in ("unf_plain.pt", "unf_with_control.pt", "control.pt"))
    assert all(torch.equal(plain[k], with_ctrl[k]) for k in plain)  # --control doesn't change FDI
    assert any(not torch.equal(plain[k], ctrl[k]) for k in plain)

    monkeypatch.setattr(rft, "TUDataset", lambda root, name: data)
    monkeypatch.setattr(rft, "GNNExplainer", lambda epochs: GNNExplainer(epochs=5))
    out = tmp_path / "res.json"
    monkeypatch.setattr(sys, "argv", [
        "run_faithfulness_tests.py", "--model", "gin", "--dataset", "synthetic",
        "--model_path", str(tmp_path / "base.pt"), "--device", "cpu", "--num_samples", "4",
        "--top_k", "3", "--steer", "--unfaithful_checkpoint", str(tmp_path / "unf_plain.pt"),
        "--control_checkpoint", str(tmp_path / "control.pt"), "--steer_mode", "both",
        "--random_baselines", "1", "--steered_faithfulness", "--steered_random_draws", "1",
        "--top_k_dirs", "2", "--out", str(out),
    ])
    rft.main()
    res = json.loads(out.read_text())
    assert list(res["steered_faithfulness"]) == [
        "unsteered", "fdi_remove", "fdi_amplify", "pca_remove", "control_remove", "adv_remove",
        "random0_remove"]
    assert res["steered_faithfulness"]["control_remove"]["scores"] is not None
    steering = res["steering"]
    assert len(steering["fdi_control_overlap_per_layer"]) == 2
    assert {"remove_control_causal_precision", "amplify_control_causal_precision"} <= set(steering)
    assert len(steering["adv_control_overlap_per_layer"]) == 2
    assert {"remove_adv_causal_precision", "amplify_adv_causal_precision"} <= set(steering)
    assert res["steered_faithfulness"]["adv_remove"]["scores"] is not None


def test_adversarial_only_directions_and_lambda_sweep(tmp_path, monkeypatch, capsys):
    """Unfaithful-vs-control directions are reported, and the sweep writes one
    row per lambda with a growing adversarial-only shift."""
    torch.manual_seed(0)
    data = SyntheticMotifDataset(40)
    base = _train(_model(), make_dataset(40), epochs=10)
    torch.save({"model_state_dict": base.state_dict(), "config": {"hidden": 16, "layers": 2}},
               tmp_path / "base.pt")
    monkeypatch.setattr(fdi, "TUDataset", lambda root, name: data)

    rows = sweep.main([
        "--dataset", "synthetic", "--base_checkpoint", str(tmp_path / "base.pt"),
        "--lambdas", "0", "0.5", "3", "--out_dir", str(tmp_path / "out"),
        "--", "--device", "cpu", "--hidden", "16", "--layers", "2", "--epochs_adv", "2",
        "--top_k_dirs", "2", "--random_baselines", "1",
    ])
    printed = capsys.readouterr().out
    assert "| lambda_aux |" in printed and "No adversarial-only directions" in printed

    assert [r["lambda_aux"] for r in rows] == [0.0, 0.5, 3.0]
    # lambda 0: the unfaithful model *is* the control, so no adversarial-only shift.
    assert all(v == 0 for v in rows[0]["adv_shift_norm"]) and "adv_control_overlap" not in rows[0]
    # The control is the same model in every row.
    assert rows[1]["finetune_shift_norm"] == rows[2]["finetune_shift_norm"]
    for r in rows[1:]:
        assert len(r["adv_control_overlap"]) == 2
        assert all(0 <= o <= 1 + 1e-5 for o in r["adv_control_overlap"] + r["fdi_control_overlap"])
        assert "adv" in r["causal_precision"]["remove"]
    assert rows[2]["adv_shift_norm"][-1] > rows[1]["adv_shift_norm"][-1]

    combined = json.loads((tmp_path / "out" / "gin_synthetic_lambda_sweep_seed42.json").read_text())
    assert len(combined["rows"]) == 3
    assert (tmp_path / "out" / "gin_synthetic_fdi_lambda3_seed42.json").exists()
