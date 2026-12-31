"""Paired allocation differences for TabPFN 3.5 against dense sampling.

Scores each test cell (MAE in SOH percentage points, averaged over the two
model seeds) and compares an allocation with dense sampling (Cdense) on the
same fold and draw. The conditional percentile interval resamples held-out
groups (MATR charging policies, RWTH cells) and training draws with
replacement, holding the fitted models fixed.

Readouts:
  selected  archived per-cell scores of the separately validated readout
            (per-cell.parquet), available for every allocation;
  mean, median  refits from tabpfn_fixed_readout.py (Cdense, Cwide, Ccost),
            read from a directory of unit-*.parquet files or the combined file.

Draw resampling: "joint" draws one vector of draw indices shared by the three
folds (the procedure behind the published intervals); "within" resamples draw
indices separately within each fold.

Usage:
  python fixed_readout_analysis.py --root . --pred fixed-readout-TabPFN35.parquet \
      --arms Cwide Ccost Quota Uniform --draws within --out out.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

B, SEED = 10_000, 20261217


def find(root, name):
    path = Path(root) / name
    if path.exists():
        return path
    raise FileNotFoundError(f"{name} not found under {root}")


def unit_info(root):
    cols = ["unit", "dataset", "fold", "draw", "arm"]
    s = pd.concat([pd.read_csv(find(root, n), usecols=cols)
                   for n in ("inner-splits.csv.gz", "control-splits.csv.gz")])
    assert not s.unit.duplicated().any(), "duplicate unit IDs in the split files"
    return s


def refit_scores(root, pred):
    if pred is None:
        return pd.DataFrame(columns=["unit", "cell", "group", "mae", "readout"])
    pred = Path(pred)
    files = sorted(pred.glob("unit-*.parquet")) if pred.is_dir() else [pred]
    p = pd.concat([pd.read_parquet(f) for f in files])
    assert not p.duplicated(["unit", "row"]).any(), "duplicate unit-row predictions"
    p = p.merge(pd.read_csv(find(root, "row-index.csv"), usecols=["row", "cell", "group"]), on="row")
    out = []
    for readout in ("mean", "median"):
        p["e"] = sum((p[f"{readout}_{s}"] - p.y).abs() * 100 for s in (13781, 864203)) / 2
        c = p.groupby(["unit", "cell", "group"], as_index=False).e.mean().rename(columns={"e": "mae"})
        c["readout"] = readout
        out.append(c)
    return pd.concat(out)


def selected_scores(root):
    p = pd.read_parquet(find(root, "per-cell.parquet"),
                        filters=[("pipeline", "==", "primary"), ("model", "==", "TabPFN35")])
    c = p.groupby(["unit", "cell", "group"], as_index=False).mae_pp.mean().rename(columns={"mae_pp": "mae"})
    c["readout"] = "selected"
    return c


def interval(w, draws, rng):
    """Percentile interval of the mean paired difference d (cells x draws)."""
    D = w.pivot_table(index=["group", "cell"], columns="draw", values="d", aggfunc="first")
    assert not D.isna().any().any(), "missing paired fold-draw-cell entries"
    fold_of = w.drop_duplicates("cell").set_index("cell").fold
    folds = fold_of.loc[D.index.get_level_values("cell")].to_numpy()
    codes, uniq = pd.factorize(D.index.get_level_values("group"))
    members = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    M, n_draw = D.to_numpy(), D.shape[1]
    boot = np.empty(B)
    for b in range(B):
        ci = np.concatenate([members[k] for k in rng.integers(len(uniq), size=len(uniq))])
        if draws == "joint":
            boot[b] = M[np.ix_(ci, rng.integers(n_draw, size=n_draw))].mean()
        else:
            per_fold = {f: rng.integers(n_draw, size=n_draw) for f in np.unique(folds)}
            boot[b] = np.mean([M[i, per_fold[folds[i]]].mean() for i in ci])
    return M.mean(), *np.percentile(boot, [2.5, 97.5])


def compare(cells, info, arms, draws):
    rng = np.random.default_rng(SEED)
    cells = cells.merge(info, on="unit")
    rows = []
    absent = set(arms) - set(cells.arm)
    assert not absent, f"no scores for {sorted(absent)}"
    for (dataset, readout), g in cells.groupby(["dataset", "readout"]):
        for arm in arms:
            sub = g[g.arm.isin([arm, "Cdense"])]
            if arm not in set(sub.arm):
                continue
            w = sub.pivot_table(index=["cell", "group", "fold", "draw"], columns="arm", values="mae",
                                aggfunc="first").reset_index()
            assert not w[[arm, "Cdense"]].isna().any().any(), f"unpaired {dataset} {arm} {readout}"
            assert w.draw.nunique() == 10 and w.fold.nunique() == 3, f"incomplete {dataset} {arm} {readout}"
            w["d"] = w[arm] - w.Cdense
            est, lo, hi = interval(w, draws, rng)
            fold_eff = w.groupby(["fold", "draw"]).d.mean().groupby("fold").mean()
            rows.append(dict(dataset=dataset, readout=readout, left=arm, right="Cdense", draws=draws,
                             delta_pp=est, q025=lo, q975=hi,
                             cells_lower=int((w.groupby("cell").d.mean() < 0).sum()), cells=w.cell.nunique(),
                             draws_lower=int((w.groupby(["fold", "draw"]).d.mean() < 0).sum()),
                             fold_0=fold_eff.get(0), fold_1=fold_eff.get(1), fold_2=fold_eff.get(2),
                             mae_left=w.groupby("draw")[arm].mean().mean(),
                             mae_dense=w.groupby("draw").Cdense.mean().mean()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--pred", help="directory of unit-*.parquet files or the combined Parquet")
    ap.add_argument("--arms", nargs="*", default=["Cwide", "Ccost"])
    ap.add_argument("--draws", choices=["joint", "within"], default="joint")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cells = pd.concat([refit_scores(a.root, a.pred), selected_scores(a.root)])
    table = compare(cells, unit_info(a.root), a.arms, a.draws)
    table.to_csv(a.out, index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
