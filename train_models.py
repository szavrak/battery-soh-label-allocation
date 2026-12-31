"""Validate, refit and predict for the 15 model configurations of the article.

For each training selection, two settings per model are compared on the inner
validation groups, the better one is refitted on all selected rows, and the
outer test fold is predicted with two model seeds. RWTH B5 selections hold two
cells, so they use the first setting without validation.

Pipelines: primary (trees and TabPFN on original units; Ridge, MLP, LSTM and
TabM divided by the training maximum absolute value), standard (training mean
and standard deviation) and clipped (standard, then limited to +/-5).

Two environments were used for the archived results (requirements files):
  requirements-models.txt   all models except TabPFN
  requirements-tabpfn.txt   the six TabPFN checkpoints (--weights DIR)

  python train_models.py --models XGBoost Ridge --out RUN_DIR
  python train_models.py --models TabPFN35 --weights WEIGHTS --out RUN_DIR
  ... --units 12 15      selected units only
  ... --shard 0/3        every third unit, to run several processes side by side
  ... --combine          after all 966 units: write predictions and selections
  ... --check ROOT       compare finished units with the stored predictions (this
                         repository holds those of TabPFN35)
Finished units are skipped, so an interrupted run can be restarted.
"""
import argparse
import os
import time
from pathlib import Path

for name, value in {"OMP_NUM_THREADS": "1", "TABPFN_DISABLE_TELEMETRY": "1", "HF_HUB_OFFLINE": "1",
                    "TABPFN_ALLOW_CPU_LARGE_DATASET": "1"}.items():
    os.environ.setdefault(name, value)

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from common import (FEATURES, MODEL_SEEDS, ROOT, cell_mae, find, ids, predictions_ok, read_input, read_splits,
                    sha256)

TREES = ["RF", "CatBoost", "XGBoost", "HistGB", "HistGB-SRL"]
NEURAL = ["MLP", "LSTM", "TabM"]
# name: (version, checkpoint file); SHA-256 digests are in checkpoints.csv
TABPFN = {
    "TabPFN2": ("v2", "tabpfn-v2-regressor.ckpt"),
    "TabPFN25": ("v2.5", "tabpfn-v2.5-regressor-v2.5_default.ckpt"),
    "TabPFN26": ("v2.6", "tabpfn-v2.6-regressor-v2.6_default.ckpt"),
    "TabPFN3": ("v3", "tabpfn-v3-regressor-v3_default.ckpt"),
    "TabPFN35": ("v3.5", "tabpfn-v3.5-20260909.safetensors"),
    "TabPFN35Fast": ("v3.5-fast", "tabpfn-v3.5-fast-20260909.safetensors"),
}
TOLERANCE = 1e-4  # SOH percentage points, for --check
MODELS = ["Ridge", *TREES, *NEURAL, *TABPFN]


def transform(train, other, mode):
    """Scale both matrices with statistics of the training rows only."""
    if mode == "maxabs":
        constant = np.ptp(train, axis=0) == 0
        norm = np.where(constant, 1, np.max(np.abs(train), axis=0))
        train, other = train / norm, other / norm
        train[:, constant] = other[:, constant] = 0
    elif mode in ("standard", "clipped"):
        sc = StandardScaler().fit(train)
        train, other = sc.transform(train), sc.transform(other)
    train, other = train.astype("f"), other.astype("f")
    if mode == "clipped":
        train, other = np.clip(train, -5, 5), np.clip(other, -5, 5)
    assert np.isfinite(train).all() and np.isfinite(other).all()
    return train, other


# Each predictor takes (X, y, X_test, seed, option) and returns predictions.
# With option None it returns the predictions of both candidate settings.

def sklearn_predictor(model):
    def build(option, seed):
        if model == "Ridge":
            from sklearn.linear_model import Ridge
            return Ridge(alpha=[1, 10][option])
        if model == "RF":
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(n_estimators=200, min_samples_leaf=[2, 5][option], random_state=seed,
                                         n_jobs=1)
        if model.startswith("HistGB"):
            from sklearn.ensemble import HistGradientBoostingRegressor
            return HistGradientBoostingRegressor(random_state=seed, min_samples_leaf=[20, 3][option])
        if model == "XGBoost":
            from xgboost import XGBRegressor
            return XGBRegressor(n_jobs=1, n_estimators=400, max_depth=[6, 3][option], learning_rate=.05,
                                subsample=.8, tree_method="hist", random_state=seed)
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=400, depth=[6, 4][option], learning_rate=.05, random_seed=seed,
                                 thread_count=1, verbose=False, allow_writing_files=False)

    def predict(X, y, T, seed, option):
        if option is None:
            return [build(i, seed).fit(X, y).predict(T) for i in (0, 1)]
        return build(option, seed).fit(X, y).predict(T)
    return predict


def neural_predictor(model):
    """AdamW on standardized targets; option 0 trains 40 epochs, option 1 stops at 20."""
    import torch
    from torch import nn
    torch.set_num_threads(1)

    class Recurrent(nn.Module):
        """LSTM over the two preceding records, joined with age and baseline inputs."""
        def __init__(self):
            super().__init__()
            self.r = nn.LSTM(3, 24, batch_first=True)
            self.out = nn.Sequential(nn.Linear(29, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x):
            h = self.r(x[:, 5:].reshape(-1, 2, 3))[0][:, -1]
            return self.out(torch.cat((x[:, :5], h), 1))

    def network():
        if model == "TabM":
            import tabm
            return tabm.TabM.make(n_num_features=11, cat_cardinalities=[], d_out=1, k=8, n_blocks=2,
                                  d_block=64, dropout=.1)
        if model == "LSTM":
            return Recurrent()
        return nn.Sequential(nn.Linear(11, 64), nn.ReLU(), nn.Dropout(.1), nn.Linear(64, 64), nn.ReLU(),
                             nn.Dropout(.1), nn.Linear(64, 1))

    def predict(X, y, T, seed, option):
        torch.manual_seed(seed)
        net = network()
        opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.001)
        x = torch.tensor(X)
        z = torch.tensor((y - y.mean()) / y.std(), dtype=torch.float32)

        def current():
            net.eval()
            with torch.no_grad():
                p = net(torch.tensor(T)).reshape(len(T), -1).mean(1).numpy() * y.std() + y.mean()
            net.train()
            return p

        for epoch in range(40):
            for i in torch.randperm(len(z)).split(max(16, round(len(z) / 8))):
                opt.zero_grad(set_to_none=True)
                out = net(x[i]).reshape(len(i), -1)
                nn.functional.smooth_l1_loss(out, z[i, None].expand_as(out), beta=.1).backward()
                opt.step()
            if epoch == 19 and option != 0:
                early = current()
                if option == 1:
                    return early
        return [current(), early] if option is None else current()
    return predict


def tabpfn_predictor(model, weights, threads, root):
    """One frozen checkpoint; option 0 is the predictive mean, option 1 the median."""
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.base import ModelSpecs
    from tabpfn.model_loading import load_model_criterion_config
    torch.set_num_threads(threads)
    version, name = TABPFN[model]
    path = Path(weights) / name
    expected = pd.read_csv(find(root, "checkpoints.csv")).set_index("model").sha256[model]
    assert sha256(path) == expected, f"{name}: checkpoint hash mismatch"
    nets, criterion, configs, inference = load_model_criterion_config(
        path, check_bar_distribution_criterion=True, version=version, estimator_type="regressor",
        download_if_not_exists=False, devices=[torch.device("cpu")], force_inference_dtype=torch.float32,
        n_estimators_override=1)
    spec = ModelSpecs(nets[0], configs[0], inference, criterion)

    def predict(X, y, T, seed, option):
        m = TabPFNRegressor(model_path=spec, n_estimators=1, device="cpu", random_state=seed,
                            ignore_pretraining_limits=True, inference_precision=torch.float32)
        m.fit(X, y)
        assert m.inference_config_.SUBSAMPLE_SAMPLES is None and m.n_estimators_ == 1
        if option is None:
            both = m.predict(T, output_type="main")
            return [both["mean"], both["median"]]
        return m.predict(T, output_type=["mean", "median"][option])
    return predict


def run_unit(s, t, features, predict, model, mode):
    """Inner validation, refit and test predictions for one training selection."""
    cells, groups, y = t.cell.to_numpy(), t.group.to_numpy(), t.soh.to_numpy(float)
    fit, val = ids(s.fit_rows), ids(s.validation_rows)
    rows = np.sort(np.r_[fit, val])
    test = np.flatnonzero((t.dataset == s.dataset) & (t.fold == s.fold))
    for a, b in [(fit, val), (rows, test)]:
        assert not set(cells[a]) & set(cells[b]) and not set(groups[a]) & set(groups[b])
    scores, option = [np.nan, np.nan], 0
    if not (s.dataset == "RWTH" and s.arm == "B5"):
        X, V = transform(features[fit], features[val], mode)
        scores = [cell_mae(cells[val], y[val], p) for p in predict(X, y[fit], V, MODEL_SEEDS[0], None)]
        assert np.isfinite(scores).all(), f"unit {s.unit}: validation score is not finite"
        option = int(scores[1] < scores[0])
    X, T = transform(features[rows], features[test], mode)
    preds = [predict(X, y[rows], T, seed, option) for seed in (MODEL_SEEDS[:1] if model == "Ridge" else MODEL_SEEDS)]
    preds = np.array(preds)
    assert preds.shape[1:] == test.shape and np.isfinite(preds).all()
    return dict(row=test, pred=preds, scores=np.array(scores), option=option)


def load_unit(path, s, t, model):
    """Read a finished unit and confirm that it holds the expected predictions."""
    with np.load(path) as f:
        r = {k: f[k] for k in f.files}
    test = np.flatnonzero((t.dataset == s.dataset) & (t.fold == s.fold))
    if not predictions_ok(r["row"], r["pred"], test, 1 if model == "Ridge" else 2):
        raise SystemExit(f"{path} is incomplete or belongs to other rows; delete it and rerun")
    return r


def combine(out, splits, t, pipeline, model):
    """Write one prediction file and one selection file for a finished model."""
    frames, chosen = [], []
    for s in splits.itertuples():
        r = load_unit(out / "units" / f"{pipeline}-{model}-{s.unit:04d}.npz", s, t, model)
        f = pd.DataFrame({"unit": np.int32(s.unit), "row": r["row"], "y": t.soh.to_numpy()[r["row"]]})
        for seed, p in zip(MODEL_SEEDS, r["pred"]):
            f[f"prediction_{seed}"] = p
        frames.append(f)
        chosen.append(dict(pipeline=pipeline, model=model, unit=s.unit, option1_mae_pp=r["scores"][0],
                           option2_mae_pp=r["scores"][1], choice=int(r["option"]) + 1))
    (out / "predictions").mkdir(exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(out / "predictions" / f"{pipeline}-{model}.parquet", index=False)
    pd.DataFrame(chosen).to_csv(out / f"selection-{pipeline}-{model}.csv", index=False)


def check(out, root, splits, t, pipeline, model):
    """Compare with the archived predictions; return False beyond TOLERANCE or if a setting differs."""
    old = pd.read_parquet(find(root, f"{pipeline}-{model}.parquet"))
    columns = [c for c in old if c.startswith("prediction_")]
    old = dict(tuple(old.groupby("unit")))
    choice = pd.read_csv(find(root, "selection.csv"))
    choice = choice[(choice.pipeline == pipeline) & (choice.model == model)].set_index("unit").choice
    gaps, options = [], 0
    for path in sorted((out / "units").glob(f"{pipeline}-{model}-[0-9]*.npz")):
        unit = int(path.stem[-4:])
        r = load_unit(path, splits.loc[unit], t, model)
        ref = old[unit].set_index("row").loc[r["row"], columns].to_numpy().T
        assert ref.shape == r["pred"].shape
        gaps.append(100 * np.abs(r["pred"] - ref).max())
        options += int(r["option"]) + 1 != choice[unit]
    assert gaps, f"no finished {pipeline} {model} units in {out}; train first"
    print(f"{pipeline:9s}{model:13s}units {len(gaps):4d}  largest difference {max(gaps):.1e} points  "
          f"median {np.median(gaps):.1e}  different settings {options}", flush=True)
    return max(gaps) <= TOLERANCE and options == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--pipeline", choices=["primary", "standard", "clipped"], default="primary")
    ap.add_argument("--root", default=str(ROOT), help="folder with the input table and split files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", help="folder with the TabPFN checkpoints")
    ap.add_argument("--threads", type=int, default=2, help="TabPFN threads")
    ap.add_argument("--units", nargs="*", type=int)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--check", metavar="ROOT")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "units").mkdir(parents=True, exist_ok=True)
    t = read_input(find(a.root, "input-table.csv"))
    splits = read_splits(a.root)
    unknown = set(a.units or []) - set(splits.unit)
    assert not unknown, f"unknown units {sorted(unknown)}"
    failed = []
    base = t[FEATURES].to_numpy(float)
    part, parts = map(int, a.shard.split("/"))
    todo = splits[splits.unit.isin(a.units)] if a.units else splits
    for model in a.models:
        if a.combine:
            combine(out, splits, t, a.pipeline, model)
        elif not a.check:
            if model in TABPFN:
                predict = tabpfn_predictor(model, a.weights, a.threads, a.root)
            else:
                predict = neural_predictor(model) if model in NEURAL else sklearn_predictor(model)
            # HistGB-SRL adds the change of each sensor since baseline.
            features = np.column_stack([base, base[:, 8:11] - base[:, 2:5]]) if model == "HistGB-SRL" else base
            mode = a.pipeline
            if mode == "primary":
                mode = "maxabs" if model in ["Ridge", *NEURAL] else "raw"
            start, done = time.time(), 0
            for s in todo.iloc[part::parts].itertuples():
                path = out / "units" / f"{a.pipeline}-{model}-{s.unit:04d}.npz"
                if path.exists():
                    load_unit(path, s, t, model)
                    continue
                result = run_unit(s, t, features, predict, model, mode)
                with open(path.with_suffix(".part"), "wb") as fh:
                    np.savez(fh, **result)
                path.with_suffix(".part").replace(path)
                done += 1
            print(f"{a.pipeline} {model}: {done} units in {time.time() - start:.0f} s", flush=True)
        if a.check and not check(out, a.check, splits, t, a.pipeline, model):
            failed.append(model)
    if failed:
        raise SystemExit(f"check failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
