"""Run the model ladder for one mode.

    python -m coolml.train --config configs/molecule.yaml
    python -m coolml.train --config configs/formulation.yaml --models mean trees

The test split is scored only with --open-test. Open it once, at the end.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .featurize import load_dataset
from .metrics import coverage90, mae_per_target
from .models import MeanBaseline, MLPEnsemble, Trees
from .scaling import Scaler
from .split import group_split


def run(cfg: dict, models: list[str], open_test: bool = False) -> dict:
    ds = load_dataset(cfg)
    s = cfg["split"]
    tr, va, te = group_split(ds.groups, s["train"], s["val"], s["seed"])
    train, val, test = ds.subset(tr), ds.subset(va), ds.subset(te)

    xs = Scaler().fit(train.X)
    log_cols = [ds.target_names.index(t) for t in cfg.get("log_targets", [])]
    ys = Scaler(log_cols).fit(train.y)

    Xtr, ytr = xs.transform(train.X), ys.transform(train.y)
    Xva, yva = xs.transform(val.X), ys.transform(val.y)

    makers = {
        "mean": MeanBaseline,
        "trees": lambda: Trees(seed=s["seed"]),
        "mlp": lambda: MLPEnsemble(**cfg.get("mlp", {})),
    }
    eval_sets = {"val": val} | ({"test": test} if open_test else {})

    results: dict = {
        "mode": cfg["mode"],
        "data": cfg["data"],
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "families": {k: sorted(set(d.groups)) for k, d in [("train", train), ("val", val), ("test", test)]},
        "targets": ds.target_names,
        "labels": {k: {t: {"rows": int((~np.isnan(d.y[:, j])).sum())} for j, t in enumerate(ds.target_names)}
                   for k, d in [("train", train), ("val", val), ("test", test)]},
        "models": {},
    }
    for name in models:
        model = makers[name]().fit(Xtr, ytr, Xva, yva)
        results["models"][name] = {}
        for split_name, d in eval_sets.items():
            z_mean, z_std = model.predict(xs.transform(d.X))
            entry = {"mae": mae_per_target(d.y, ys.inverse(z_mean)).tolist()}
            if z_std is not None:
                entry["coverage90"] = coverage90(ys.transform(d.y), z_mean, z_std).tolist()
            results["models"][name][split_name] = entry
    return results


def report(results: dict) -> str:
    lines = [
        f"mode: {results['mode']}   data: {results['data']}",
        f"rows: {results['rows']}",
        f"validation families: {results['families']['val']}",
        "",
    ]
    targets = results["targets"]
    lines.append("labelled rows per target (train / val / test):")
    for t in targets:
        lines.append(f"  {t:<28}" + " / ".join(str(results["labels"][k][t]["rows"]) for k in ("train", "val", "test")))
    lines.append("")
    for split_name in ("val", "test"):
        if not any(split_name in m for m in results["models"].values()):
            continue
        lines.append(f"[{split_name}] MAE in original units (90% range coverage)")
        lines.append(f"{'model':<8}" + "".join(f"{t:>32}" for t in targets))
        for name, m in results["models"].items():
            e = m[split_name]
            cells = []
            for j in range(len(targets)):
                cell = f"{e['mae'][j]:.4g}"
                if "coverage90" in e:
                    cell += f" ({e['coverage90'][j]:.0%})"
                cells.append(f"{cell:>32}")
            lines.append(f"{name:<8}" + "".join(cells))
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--models", nargs="+", default=["mean", "trees", "mlp"], choices=["mean", "trees", "mlp"])
    p.add_argument("--open-test", action="store_true", help="also score the held-out test split")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    results = run(cfg, args.models, args.open_test)
    print(report(results))

    out = Path("runs") / Path(args.config).stem
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"saved {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
