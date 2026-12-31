"""Refit TabPFN 3.5 on archived training selections and save both readouts.

Fixed-readout check for the matched allocation comparison: every selection is
refitted on its archived rows, and both the predictive mean and the predictive
median are stored, so dense and broad samples can be compared with the same
readout instead of separately validated ones.

Usage:
  python tabpfn_fixed_readout.py --input input-table.csv \
      --weights tabpfn-v3.5-20260909.safetensors --out OUT_DIR \
      [--root DIR] [--arms Cdense Cwide Ccost] [--units 12 34] \
      [--seeds 13781 864203] [--combine predictions.parquet]

The weights are the TabPFN 3.5 regression checkpoint from the Hugging Face
repository Prior-Labs/tabpfn_3_5; its SHA-256 is checked before fitting.

Requires tabpfn 10.4.0 and torch 2.12.0 (CPU). The input table is the
1,790-row table whose SHA-256 is listed in DATA.md.
"""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNRegressor

INPUT_SHA = "99d7f9e40732f0a1e0f6daf8e63ed98c53ed0c2cc306171218b5ab49496f0dd0"
WEIGHTS_SHA = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
FEATURES = [f"x{i}" for i in range(11)]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_splits(root):
    path = Path(root) / "inner-splits.csv.gz"
    if path.exists():
        return path
    raise FileNotFoundError(f"inner-splits.csv.gz not found under {root}")


def rows(text):
    return [int(v) for v in str(text).split()] if isinstance(text, str) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="*", default=["Cdense", "Cwide", "Ccost"])
    ap.add_argument("--units", nargs="*", type=int)
    ap.add_argument("--seeds", nargs="*", type=int, default=[13781, 864203])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--combine", help="also write all unit predictions to this Parquet file")
    a = ap.parse_args()

    assert sha256(a.input) == INPUT_SHA, "input table hash mismatch"
    assert sha256(a.weights) == WEIGHTS_SHA, "TabPFN 3.5 checkpoint hash mismatch"
    table = pd.read_csv(a.input).set_index("row").sort_index()
    splits = pd.read_csv(find_splits(a.root))
    splits = splits[splits.arm.isin(a.arms)]
    if a.units:
        splits = splits[splits.unit.isin(a.units)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for _, s in splits.sort_values("unit").iterrows():
        path = out / f"unit-{s.unit:04d}.parquet"
        test = table[(table.dataset == s.dataset) & (table.fold == s.fold)].index
        if path.exists():
            cached = pd.read_parquet(path)
            assert sorted(cached.row) == sorted(test), f"cached unit {s.unit} has unexpected rows"
            continue
        train = sorted(set(rows(s.fit_rows)) | set(rows(s.validation_rows)))
        assert not set(train) & set(test), "training and test rows overlap"
        assert set(table.loc[train, "dataset"]) == {s.dataset}
        assert not set(table.loc[train, "cell"]) & set(table.loc[test, "cell"])
        X = table.loc[train, FEATURES].to_numpy(np.float32)
        y = table.loc[train, "soh"].to_numpy(np.float64)
        Xt = table.loc[test, FEATURES].to_numpy(np.float32)
        frame = pd.DataFrame({"unit": s.unit, "row": test, "y": table.loc[test, "soh"].to_numpy()})
        start = time.time()
        for seed in a.seeds:
            model = TabPFNRegressor(model_path=a.weights, n_estimators=1, device="cpu",
                                    inference_precision=torch.float32, random_state=seed)
            model.fit(X, y)
            frame[f"mean_{seed}"] = model.predict(Xt, output_type="mean")
            frame[f"median_{seed}"] = model.predict(Xt, output_type="median")
        frame.to_parquet(path, index=False)
        print(f"unit {s.unit} {s.dataset} {s.arm} fold {s.fold} draw {s.draw}: "
              f"{len(train)} train, {len(test)} test, {time.time() - start:.1f} s", flush=True)

    if a.combine:
        done = [out / f"unit-{u:04d}.parquet" for u in sorted(splits.unit)]
        pd.concat([pd.read_parquet(f) for f in done]).to_parquet(a.combine, index=False)
        print(f"combined {len(done)} units into {a.combine}")


if __name__ == "__main__":
    main()
