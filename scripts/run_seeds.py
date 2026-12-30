"""Many-seed FDI run with every control side by side (AUDIT.md next steps 2 and 4).

Three seeds on a 20-graph test split can't separate FDI from its controls, so
this runs the whole loop for N seeds and reports mean ± std plus per-seed
win counts:

  for each seed: train_gnns.py (base model, skipped if the checkpoint exists)
                 -> run_fdi_pipeline.py --control --pca_baseline --json_out

Per seed you get causal precision (remove and amplify) for FDI directions,
fine-tune control directions, adversarial-only directions (unfaithful vs.
control), the base model's own top-k PCs, and random directions; plus test
accuracy and the per-layer subspace overlaps.

Usage (local; MUTAG downloads fine outside the cloud, CPU is enough):
  python scripts/run_seeds.py --seeds 42 43 44 45 46 47 48 49 50 51 \\
      --lambda_aux 0.5 --tag v4

  # re-aggregate existing per-seed JSONs without retraining:
  python scripts/run_seeds.py --aggregate_only --seeds 42 43 44 --tag v4

Extra arguments after `--` go to run_fdi_pipeline.py unchanged.
Output: results/summary/<model>_<dataset>_fdi_<tag>_seed<N>.json per seed,
<model>_<dataset>_seeds_<tag>.json (aggregate) and a markdown table on stdout.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent))

CONDITIONS = ("fdi", "control", "adv", "pca", "random_mean")
LABELS = {"fdi": "FDI", "control": "fine-tune control", "adv": "adversarial-only",
          "pca": "base-model PCA", "random_mean": "random (mean of draws)"}
OVERLAPS = ("fdi_control_overlap", "adv_control_overlap", "fdi_pca_overlap", "adv_pca_overlap")


def mean_std(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return None
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return {"mean": m, "std": sd, "n": len(xs)}


def aggregate(per_seed):
    """per_seed: {seed: run_fdi_pipeline summary}. Returns a JSON-able dict."""
    seeds = sorted(per_seed)
    out = {"seeds": seeds, "causal_precision": {}, "test_accuracy": {}, "overlap_mean_over_layers": {},
           "wins": {}}
    modes = sorted({m for s in per_seed.values() for m in s.get("causal_precision", {})})
    for mode in modes:
        cps = [per_seed[s]["causal_precision"].get(mode, {}) for s in seeds]
        out["causal_precision"][mode] = {c: mean_std([cp.get(c) for cp in cps]) for c in CONDITIONS}
        # Per-seed comparisons: does the condition beat the control, seed by seed?
        wins = {}
        for a, b in (("fdi", "pca"), ("fdi", "random_mean"), ("fdi", "control"),
                     ("adv", "pca"), ("adv", "random_mean")):
            pairs = [(cp[a], cp[b]) for cp in cps if cp.get(a) is not None and cp.get(b) is not None]
            if pairs:
                wins[f"{a}>{b}"] = f"{sum(x > y for x, y in pairs)}/{len(pairs)}"
        # FDI above random by more than 2 std of that seed's random draws.
        z = [cp for cp in cps if cp.get("fdi") is not None and cp.get("random_std") is not None]
        if z:
            wins["fdi>random+2sd"] = f"{sum(cp['fdi'] > cp['random_mean'] + 2 * cp['random_std'] for cp in z)}/{len(z)}"
        out["wins"][mode] = wins
    for model in ("base", "unfaithful", "control"):
        out["test_accuracy"][model] = mean_std([per_seed[s].get("test_accuracy", {}).get(model) for s in seeds])
    for key in OVERLAPS:
        vals = [sum(per_seed[s][key]) / len(per_seed[s][key]) for s in seeds if per_seed[s].get(key)]
        out["overlap_mean_over_layers"][key] = mean_std(vals)
    return out


def _fmt(ms, digits=3):
    return "n/a" if ms is None else f"{ms['mean']:.{digits}f} ± {ms['std']:.{digits}f}"


def table(agg):
    modes = list(agg["causal_precision"])
    lines = [f"Seeds: {', '.join(map(str, agg['seeds']))} (n = {len(agg['seeds'])}); mean ± sample std",
             "", "| directions | " + " | ".join(f"CP {m}" for m in modes) + " |",
             "| --- |" + " --- |" * len(modes)]
    for c in CONDITIONS:
        lines.append(f"| {LABELS[c]} | " + " | ".join(_fmt(agg["causal_precision"][m][c]) for m in modes) + " |")
    lines += ["", "| per-seed comparison | " + " | ".join(modes) + " |", "| --- |" + " --- |" * len(modes)]
    keys = sorted({k for m in modes for k in agg["wins"][m]})
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(agg["wins"][m].get(k, "n/a") for m in modes) + " |")
    lines += ["", "| test accuracy | mean ± std |", "| --- | --- |"]
    lines += [f"| {k} | {_fmt(v)} |" for k, v in agg["test_accuracy"].items()]
    lines += ["", "| subspace overlap (mean over layers) | mean ± std |", "| --- | --- |"]
    lines += [f"| {k} | {_fmt(v, 2)} |" for k, v in agg["overlap_mean_over_layers"].items()]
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
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)))
    p.add_argument("--lambda_aux", type=float, default=0.5)
    p.add_argument("--tag", default="seeds", help="Name for this batch of results (file names)")
    p.add_argument("--models_dir", default="models", help="Checkpoints go in <models_dir>/seed<N>/")
    p.add_argument("--out_dir", default="results/summary")
    p.add_argument("--train_args", nargs=argparse.REMAINDER, default=[],
                   help="Must come last: extra arguments for train_gnns.py (e.g. --epochs 200)")
    p.add_argument("--retrain", action="store_true", help="Retrain base models even if a checkpoint exists")
    p.add_argument("--aggregate_only", action="store_true", help="Only read existing per-seed JSONs")
    args = p.parse_args(argv)

    prefix = f"{args.model}_{args.dataset}"
    out_dir = Path(args.out_dir)
    per_seed = {}
    for seed in args.seeds:
        js = out_dir / f"{prefix}_fdi_{args.tag}_seed{seed}.json"
        if args.aggregate_only:
            if not js.exists():
                print(f"[seeds] missing {js}, skipped")
                continue
            per_seed[seed] = json.loads(js.read_text())
            continue
        import run_fdi_pipeline as fdi  # torch imports only when actually running
        import train_gnns
        seed_dir = Path(args.models_dir) / f"seed{seed}"
        base = seed_dir / f"{prefix}_best.pt"
        if args.retrain or not base.exists():
            print(f"\n=== seed {seed}: training base model ===")
            train_gnns.main(["--model", args.model, "--dataset", args.dataset, "--seed", str(seed),
                             "--save_dir", str(seed_dir), *args.train_args])
        print(f"\n=== seed {seed}: FDI + controls (lambda_aux {args.lambda_aux:g}) ===")
        lam = f"lambda{args.lambda_aux:g}"
        per_seed[seed] = fdi.main([
            "--model", args.model, "--dataset", args.dataset, "--seed", str(seed),
            "--base_checkpoint", str(base), "--lambda_aux", str(args.lambda_aux),
            "--save_unfaithful", str(seed_dir / f"{prefix}_unfaithful_{lam}.pt"),
            "--control", "--save_control", str(seed_dir / f"{prefix}_control.pt"),
            "--pca_baseline", "--json_out", str(js), *extra,
        ])

    if not per_seed:
        print("[seeds] no results")
        return None
    agg = aggregate(per_seed)
    agg.update({"tag": args.tag, "lambda_aux": args.lambda_aux, "extra_args": extra})
    combined = out_dir / f"{prefix}_seeds_{args.tag}.json"
    combined.parent.mkdir(parents=True, exist_ok=True)
    combined.write_text(json.dumps(agg, indent=2, default=float))
    print(f"\nSaved {combined}\n")
    print(table(agg))
    return agg


if __name__ == "__main__":
    main()
