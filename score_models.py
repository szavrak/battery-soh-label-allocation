"""Score the model predictions and rebuild the result tables of the article.

Errors are MAE and RMSE in SOH percentage points, computed per test cell and
model seed, averaged over seeds, cells and training draws with equal weight.

Intervals are conditional 95% percentile intervals from 10,000 paired
resamples of held-out groups (MATR charging policies, RWTH cells) and training
draws. The fitted models stay fixed.

  python score_models.py --out OUT_DIR                    from the archived per-cell.parquet
  python score_models.py --run RUN_DIR --out OUT_DIR      from combined train_models.py output
  ... --check ROOT                                                compare with the archived tables

Tables: summary, per-draw, allocations, allocation-draws, paired-budgets,
preprocessing-changes; posthoc-full (broad and half-data training against full
training), step-median (reference that predicts the training median at each
step), constant (reference that predicts 100% SOH), rwth-soh-87-days (SOH of each RWTH cell 87 days after its
initial check-up, quoted in the introduction) and, when the TabPFN 3.5 predictions are available, audit-fold,
audit-health (below 90% SOH) and audit-window.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import KEYS, MODEL_SEEDS, ROOT, find, ids, predictions_ok, read_input, read_splits

PAIRS = [("Cwide", "Cdense"), ("Ccost", "Cdense"), ("Cwide", "Quota"), ("Cwide", "Retimed"), ("Cwide", "Uniform")]
CURVE = ["A5", "A10", "A25", "A50", "A75", "B5", "B10", "B25", "B50", "B75", "Full"]
TOLERANCE = 1e-4  # SOH percentage points, for --check
CELL = ["dataset", "group", "cell", "fold", "draw"]


def check_predictions(p, columns, t, splits, name):
    """Every unit must hold exactly its own test rows with finite predictions."""
    test = {k: g.index.to_numpy() for k, g in t.groupby(["dataset", "fold"])}
    units = dict(tuple(p.groupby("unit")))
    assert set(units) == set(splits.unit), f"{name}: units missing or unexpected"
    for s in splits.itertuples():
        u = units[s.unit]
        assert predictions_ok(u.row.to_numpy(), u[columns].to_numpy().T, test[s.dataset, s.fold], len(columns)), \
            f"{name}: unit {s.unit} has wrong rows or non-finite predictions"


def per_cell_scores(run, t, splits):
    """MAE and RMSE per selection, test cell and model seed."""
    frames = []
    files = sorted((Path(run) / "predictions").glob("*.parquet"))
    assert files, "no combined predictions; run train_models.py --combine first"
    for path in files:
        pipeline, model = path.stem.split("-", 1)
        p = pd.read_parquet(path)
        seeds = MODEL_SEEDS[:1] if model == "Ridge" else MODEL_SEEDS  # Ridge is deterministic
        columns = [f"prediction_{s}" for s in seeds]
        check_predictions(p, columns, t, splits, path.name)
        p = p.join(t[["cell", "group", "soh"]], on="row")
        for seed, column in zip(seeds, columns):
            e = 100 * (p[column].to_numpy() - p.soh.to_numpy())
            g = p.assign(mae_pp=np.abs(e), mse=e ** 2).groupby(["unit", "group", "cell"], as_index=False)
            f = g.agg(mae_pp=("mae_pp", "mean"), mse=("mse", "mean"), n_test=("row", "size"))
            f["rmse_pp"] = np.sqrt(f.pop("mse"))
            frames.append(f.assign(model_seed=-1 if model == "Ridge" else seed, model=model, pipeline=pipeline))
    return pd.concat(frames, ignore_index=True).merge(splits[["unit", *KEYS]], on="unit", validate="m:1")


def interval(diff, groups_only=False):
    """Interval for a paired difference indexed by group, cell and draw.

    With groups_only, only the held-out groups are resampled."""
    cells = diff.groupby(level=["group", "cell"]).mean().groupby(level="group").size()
    total = diff.groupby(level=["group", "draw", "cell"]).mean().groupby(level=["group", "draw"]).sum().unstack()
    assert total.index.equals(cells.index) and not total.isna().any().any()
    dataset = diff.index.get_level_values("dataset")[0]
    rng = np.random.default_rng(754334 + int(dataset == "RWTH"))
    picks = rng.integers(0, len(cells), size=(10000, len(cells)))
    if groups_only:
        by_group = diff.groupby(level=["group", "cell"]).mean().groupby(level="group").sum().to_numpy()
        return np.quantile(by_group[picks].sum(1) / cells.to_numpy()[picks].sum(1), [.025, .975])
    n_draws, means = total.shape[1], []
    for block in np.array_split(picks, 20):
        draws = rng.integers(0, n_draws, size=(len(block), n_draws))
        value = total.to_numpy()[block, :].sum(axis=1) / cells.to_numpy()[block].sum(1)[:, None]
        means.extend(np.take_along_axis(value, draws, axis=1).mean(1))
    return np.quantile(means, [.025, .975])


def summarize(f, counts):
    cell = f.groupby(["pipeline", "model", "arm", *CELL], as_index=False)[["mae_pp", "rmse_pp"]].mean()
    draw = cell.groupby(["pipeline", "dataset", "model", "arm", "draw"], as_index=False).agg(
        mae_pp=("mae_pp", "mean"), rmse_pp=("rmse_pp", "mean"), test_cells=("cell", "size"))
    s = draw.groupby(["pipeline", "dataset", "model", "arm"], as_index=False).agg(
        mae_pp=("mae_pp", "mean"), rmse_pp=("rmse_pp", "mean"), sd_over_draws_pp=("mae_pp", "std"),
        draws=("draw", "size"), cells=("test_cells", "first"))
    seed = f.groupby(["pipeline", "dataset", "model", "arm", "draw", "model_seed"]).mae_pp.mean()
    seed = seed.groupby(level=[0, 1, 2, 3, 5]).mean().unstack()
    if -1 in seed:  # the single Ridge fit
        seed[MODEL_SEEDS[0]] = seed[MODEL_SEEDS[0]].fillna(seed[-1]) if MODEL_SEEDS[0] in seed else seed[-1]
    seed = seed.reindex(columns=MODEL_SEEDS).set_axis(["seed1_mae_pp", "seed2_mae_pp"], axis=1).reset_index()
    s = s.merge(seed, on=["pipeline", "dataset", "model", "arm"], validate="1:1")
    means = counts.groupby(["dataset", "arm"], as_index=False)[
        ["labels", "train_cells", "train_groups", "capacity_tests_incl_baseline", "unique_source_visits"]].mean()
    return s.merge(means, on=["dataset", "arm"], validate="m:1"), draw


def allocations(f):
    """Paired differences between sampling rules with the same fold, draw and seed."""
    rows, by_draw = [], []
    arms = {a for p in PAIRS for a in p}
    for (pipeline, model, dataset), g in f[f.arm.isin(arms)].groupby(["pipeline", "model", "dataset"]):
        w = g.pivot(index=[*CELL, "model_seed"], columns="arm", values="mae_pp")
        for left, right in PAIRS:
            d = w[left] - w[right]
            assert not d.isna().any()
            cell, draw, fold = (d.groupby(level=k).mean() for k in ("cell", "draw", "fold"))
            lo, hi = interval(d)
            group_lo, group_hi = interval(d, groups_only=True)
            seeds = d.groupby(level="model_seed").mean().tolist()
            rows.append(dict(pipeline=pipeline, dataset=dataset, model=model, left=left, right=right,
                             clusters=d.index.get_level_values("group").nunique(), delta_seed1=seeds[0],
                             delta_seed2=seeds[1] if len(seeds) == 2 else np.nan, cluster_q025=group_lo,
                             cluster_q975=group_hi,
                             mae_left=w[left].mean(), mae_right=w[right].mean(), delta_pp=cell.mean(),
                             median_cell_pp=cell.median(), cells_lower=(cell < 0).sum(), cells=len(cell),
                             draws_lower=(draw < 0).sum(), folds_lower=(fold < 0).sum(), draw_sd_pp=draw.std(),
                             cluster_draw_q025=lo, cluster_draw_q975=hi))
            by_draw += [dict(pipeline=pipeline, dataset=dataset, model=model, left=left, right=right, draw=i,
                             delta_pp=v) for i, v in draw.items()]
    return pd.DataFrame(rows), pd.DataFrame(by_draw)


def paired_budgets(f):
    """TabPFN 3.5 against XGBoost and TabPFN 3.5 Fast at every training fraction."""
    models = ["TabPFN35", "XGBoost", "TabPFN35Fast"]
    g = f[(f.pipeline == "primary") & f.arm.isin(CURVE) & f.model.isin(models)]
    w = g.groupby(["arm", *CELL, "model"]).mae_pp.mean().unstack()
    rows = []
    for (dataset, arm), h in w.groupby(level=["dataset", "arm"]):
        for other in models[1:]:
            d = h.TabPFN35 - h[other]
            lo, hi = interval(d)
            cell = d.groupby(level="cell").mean()
            rows.append(dict(dataset=dataset, arm=arm, left="TabPFN35", right=other, delta_pp=d.mean(),
                             cluster_draw_q025=lo, cluster_draw_q975=hi, cells_lower=(cell < 0).sum(),
                             cells=len(cell)))
    return pd.DataFrame(rows)


def against_full(f):
    """TabPFN 3.5 trained on the broad sample or half the rows, against all rows."""
    g = f[(f.pipeline == "primary") & (f.model == "TabPFN35")]
    m = g.groupby(["arm", *CELL]).mae_pp.mean()
    rows = []
    for dataset in ("MATR", "RWTH"):
        full = m.loc[["Full"]].loc[:, [dataset]].groupby(level="cell").mean()
        for arm in ("Cwide", "A50"):
            part = m.loc[[arm]].loc[:, [dataset]].droplevel("arm")
            d = part - full.loc[part.index.get_level_values("cell")].to_numpy()
            rows.append((dataset, arm, "Full", d.mean(), *interval(d)))
    return pd.DataFrame(rows, columns=["dataset", "left", "right", "delta_pp", "low", "high"])


def step_median(t, splits):
    """Baseline without a model: the training median SOH at the target's step."""
    out = []
    for s in splits[splits.arm.isin(["Cdense", "Cwide", "Full"])].itertuples():
        train = t.loc[np.r_[ids(s.fit_rows), ids(s.validation_rows)]]
        test = t[(t.dataset == s.dataset) & (t.fold == s.fold)]
        e = 100 * (test.soh - test.step.map(train.groupby("step").soh.median())).abs()
        assert not e.isna().any()
        out += [dict(dataset=s.dataset, arm=s.arm, unit=s.unit, draw=s.draw, fold=s.fold, cell=c, mae_pp=v)
                for c, v in e.groupby(test.cell).mean().items()]
    return pd.DataFrame(out)


def constant(t):
    """Reference that predicts 100% SOH for every observation."""
    e = 100 * (t.soh - 1).abs()
    return e.groupby([t.dataset, t.cell]).mean().groupby(level="dataset").mean().rename("mae_pp").reset_index()


def rwth_soh_at(t, days):
    """SOH of each RWTH cell at a given age, interpolated linearly between check-ups."""
    out = []
    for cell, g in t[t.dataset == "RWTH"].sort_values("x0").groupby("cell"):
        assert g.x0.max() >= days
        out.append(dict(cell=cell, soh_percent=100 * np.interp(days, [0, *g.x0], [1, *g.soh])))
    return pd.DataFrame(out)


def strata(pred, t, splits):
    """TabPFN 3.5 errors by outer fold, below 90% SOH, and in steps 6-10."""
    p = pred.merge(splits[["unit", "arm"]], on="unit")
    p = p[p.arm.isin(["Cdense", "Cwide", "Ccost", "Full"])].join(t[["dataset", "fold", "cell", "step"]], on="row")
    p["ae"] = sum(50 * (p.y - p[f"prediction_{s}"]).abs() for s in MODEL_SEEDS)
    p["below90"], p["late"] = p.y < .90, p.step > 5
    tables = {}
    for name, key in [("fold", "fold"), ("health", "below90"), ("window", "late")]:
        k = ["dataset", key]
        m = p.groupby([*k, "arm", "cell", "row"]).ae.mean().groupby(level=[*k, "arm", "cell"]).mean()
        m = m.groupby(level=[*k, "arm"]).mean().unstack()
        m["broad_minus_dense"], m["total_minus_dense"] = m.Cwide - m.Cdense, m.Ccost - m.Cdense
        m["cells"], m["rows"] = p.groupby(k).cell.nunique(), p.groupby(k).row.nunique()
        tables[f"audit-{name}"] = m.reset_index()
    return tables


def preprocessing_changes(s):
    """MAE of the ten models evaluated under all three preprocessing choices."""
    w = s.pivot(index=["dataset", "model", "arm"], columns="pipeline", values="mae_pp").dropna()
    w["primary_minus_standard"] = w.primary - w.standard
    w["primary_minus_clipped"] = w.primary - w.clipped
    w["clipped_minus_standard"] = w.clipped - w.standard
    return w.reset_index()


def compare(new, path, name):
    """Compare every column of an archived table; return False beyond TOLERANCE."""
    old = pd.read_csv(path)
    for c in ("model", "pipeline"):  # a partial run is compared on its own models
        if c in old and c in new:
            old = old[old[c].isin(new[c])]
    absent = [c for c in old if c not in new]
    if absent:
        print(f"{name}: columns not computed: {', '.join(absent)}")
        return False
    label = [c for c in old if old[c].dtype == object or c in ("draw", "fold", "unit", "below90", "late")]
    m = old.merge(new, on=label, suffixes=("", "_new"), how="outer", indicator=True)
    numeric = [c for c in old if c not in label]
    gap = max((m[c] - m[f"{c}_new"]).abs().max() for c in numeric)
    missing = (m._merge != "both").sum() + sum((m[c].isna() != m[f"{c}_new"].isna()).sum() for c in numeric)
    print(f"{name:24s}{len(old):6d} rows  unmatched {missing}  largest difference {gap:.1e}")
    return missing == 0 and gap <= TOLERANCE


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--run", help="output folder of train_models.py after --combine")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", metavar="ROOT")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t, splits = read_input(find(a.root, "input-table.csv")), read_splits(a.root)
    counts = pd.read_csv(find(a.root, "audit.csv")).merge(
        pd.read_csv(find(a.root, "rwth-visit-audit.csv"))[["unit", "unique_source_visits"]], on="unit", how="left")
    f = per_cell_scores(a.run, t, splits) if a.run else pd.read_parquet(find(a.root, "per-cell.parquet"))
    assert (f.groupby(["pipeline", "model"]).unit.nunique() == 966).all()
    if a.run:
        f.to_parquet(out / "per-cell.parquet", index=False)
    tables = {}
    tables["summary"], tables["per-draw"] = summarize(f, counts)
    tables["allocations"], tables["allocation-draws"] = allocations(f)
    primary = set(f[f.pipeline == "primary"].model)
    if {"TabPFN35", "XGBoost", "TabPFN35Fast"} <= primary:
        tables["paired-budgets"] = paired_budgets(f)
    if "TabPFN35" in primary:
        tables["posthoc-full"] = against_full(f)
        pred = (Path(a.run) / "predictions" / "primary-TabPFN35.parquet" if a.run
                else find(a.root, "primary-TabPFN35.parquet"))
        tables.update(strata(pd.read_parquet(pred), t, splits))
    if f.pipeline.nunique() == 3:
        tables["preprocessing-changes"] = preprocessing_changes(tables["summary"])
    tables["step-median"] = step_median(t, splits)
    tables["rwth-soh-87-days"] = rwth_soh_at(t, 87)
    constant(t).to_csv(out / "constant.csv", index=False)
    failed = []
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        if a.check and not compare(table, find(a.check, f"{name}.csv"), name):
            failed.append(name)
    if failed:
        raise SystemExit(f"check failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
