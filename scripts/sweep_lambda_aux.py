"""Sweep the adversarial loss weight (AUDIT.md "Control results", next step 2).

With the fixed loss, lambda_aux = 0.5 gave FDI directions that are almost the
plain fine-tune directions (overlap >= 0.97 in 8 of 9 MUTAG layers). This asks
whether a stronger adversarial signal moves the representation somewhere the
plain fine-tune doesn't, before task accuracy breaks.

For each lambda it runs `run_fdi_pipeline.py --control` (same base checkpoint,
seed and batches; the control is identical across lambdas) and records, per
layer: FDI-vs-control overlap, adversarial-only-vs-control overlap, the
adversarial-only / fine-tune shift-norm ratio, and test accuracy. Output: one
JSON per lambda plus a combined `<prefix>_lambda_sweep_seed<seed>.json` and a
markdown table on stdout.

Usage (local, MUTAG downloads fine outside the cloud):
  python scripts/sweep_lambda_aux.py --model gin --dataset MUTAG --seed 42 \\
      --base_checkpoint models/seed42/gin_MUTAG_best.pt --lambdas 0.5 1 3 10

Extra arguments after `--` go to run_fdi_pipeline.py unchanged.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent))

import run_fdi_pipeline as fdi  # noqa: E402


def fmt(values, digits=2):
    return " / ".join(f"{v:.{digits}f}" for v in values) if values else "n/a"


def table(rows):
    lines = [
        "| lambda_aux | FDI vs control | adv-only vs control | adv/fine-tune shift | acc base / unf / ctrl |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        acc = r["test_accuracy"]
        lines.append(
            f"| {r['lambda_aux']:g} | {fmt(r.get('fdi_control_overlap'))} "
            f"| {fmt(r.get('adv_control_overlap'))} | {fmt(r.get('adv_to_finetune_shift_ratio'))} "
            f"| {acc['base']:.2f} / {acc['unfaithful']:.2f} / {acc.get('control', float('nan')):.2f} |"
        )
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="gin")
    p.add_argument("--dataset", default="MUTAG")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base_checkpoint", required=True)
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.5, 1.0, 3.0, 10.0])
    p.add_argument("--out_dir", default="results/summary")
    p.add_argument("--models_dir", default=None,
                   help="Where to save the per-lambda unfaithful models (default: next to the base checkpoint)")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    models_dir = Path(args.models_dir) if args.models_dir else Path(args.base_checkpoint).parent
    prefix = f"{args.model}_{args.dataset}"
    rows = []
    for lam in args.lambdas:
        tag = f"lambda{lam:g}_seed{args.seed}"
        print(f"\n=== lambda_aux = {lam:g} ===")
        summary = fdi.main([
            "--model", args.model, "--dataset", args.dataset, "--seed", str(args.seed),
            "--base_checkpoint", args.base_checkpoint, "--lambda_aux", str(lam),
            "--save_unfaithful", str(models_dir / f"{prefix}_unfaithful_{tag}.pt"),
            "--control", "--save_control", str(models_dir / f"{prefix}_control_seed{args.seed}.pt"),
            "--json_out", str(out_dir / f"{prefix}_fdi_{tag}.json"),
            *extra,
        ])
        rows.append({"lambda_aux": lam, **{k: v for k, v in summary.items() if k != "config"}})

    combined = out_dir / f"{prefix}_lambda_sweep_seed{args.seed}.json"
    combined.parent.mkdir(parents=True, exist_ok=True)
    combined.write_text(json.dumps({"seed": args.seed, "base_checkpoint": args.base_checkpoint,
                                    "extra_args": extra, "rows": rows}, indent=2, default=float))
    print(f"\nPer-layer values; random overlap ~ top_k / hidden. Saved {combined}\n")
    print(table(rows))
    return rows


if __name__ == "__main__":
    main()
