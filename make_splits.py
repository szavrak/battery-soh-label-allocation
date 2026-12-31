"""Generate the 966 training selections and their inner validation splits.

Selections: Full; A5-A75 (random observations) and B5-B75 (whole cells); Cdense and
Cwide (dense and broad samples matched on labels at every step); Ccost (broad
sample matched on capacity labels including baselines); and the controls
Uniform, Quota and Retimed, each with the same number of labels as Cwide.
Also writes the label, cell and visit counts per selection.

  python make_splits.py --input input-table.csv --out OUT_DIR [--check ROOT]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATASETS, find, ids, read_input

PERCENTS = [5, 10, 25, 50, 75]
DRAW_SEEDS = [int(v.generate_state(1)[0]) for v in np.random.SeedSequence(20261217).spawn(10)]


def sample_training_rows(t):
    """Full, A, B, Cdense and Cwide selections for every fold and draw."""
    C, S = t.cell.to_numpy(), t.step.to_numpy()
    plan = []
    for j, dataset in enumerate(DATASETS):
        for k in range(3):
            pool = t.index[(t.dataset == dataset) & (t.fold != k)].to_numpy()
            cells = np.unique(C[pool])
            plan.append((dataset, k, 0, "Full", pool))
            for draw, seed in enumerate(DRAW_SEEDS, 1):
                rng = np.random.default_rng([seed, j, k])
                row_order, cell_order = rng.permutation(pool), rng.permutation(cells)
                for pct in PERCENTS:
                    plan.append((dataset, k, draw, f"A{pct}", row_order[:(len(pool) * pct + 50) // 100]))
                    chosen = cell_order[:max(1, (len(cells) * pct + 50) // 100)]
                    plan.append((dataset, k, draw, f"B{pct}", pool[np.isin(C[pool], chosen)]))
                # One block of cells supplies every step (dense) or a different
                # block supplies each step in two rotations (broad).
                n = len(cells) // 5
                blocks = cell_order[:5 * n].reshape(5, n)
                dense, broad = [], []
                for step, b in enumerate(np.r_[rng.permutation(5), rng.permutation(5)], 1):
                    at_step = pool[S[pool] == step]
                    d = at_step[np.isin(C[at_step], blocks[0])]
                    w = at_step[np.isin(C[at_step], blocks[b])]
                    take = min(len(d), len(w))
                    dense.extend(rng.permutation(d)[:take])
                    broad.extend(rng.permutation(w)[:take])
                assert np.array_equal(np.sort(S[dense]), np.sort(S[broad]))
                plan += [(dataset, k, draw, "Cdense", dense), (dataset, k, draw, "Cwide", broad)]
    return {p[:4]: np.sort(np.asarray(p[4])) for p in plan}


def baseline_adjusted(C, dense, broad, dataset, k, draw):
    """Thin the broad sample until labels plus baselines match the dense sample."""
    n = len(dense) + len(set(C[dense])) - len(set(C[broad]))
    rng = np.random.default_rng([47533, k, draw, DATASETS.index(dataset)])
    keep = np.array([rng.choice(broad[C[broad] == c]) for c in np.unique(C[broad])])
    extra = rng.choice(np.setdiff1d(broad, keep), size=n - len(keep), replace=False)
    return np.sort(np.r_[keep, extra])


def controls(C, pool, broad, dataset, k, draw):
    """Uniform rows, a quota per cell, and the broad cells at random times."""
    n, cells = len(broad), np.unique(C[pool])
    seed = int(np.random.SeedSequence([590013, DATASETS.index(dataset), k, draw]).generate_state(1)[0])
    uniform = np.random.default_rng(seed).choice(pool, n, replace=False)
    rng = np.random.default_rng(seed)
    quota, kept, remain = max(1, n // len(cells)), [], []
    for c in cells:
        options = pool[C[pool] == c]
        keep = rng.choice(options, quota, replace=False) if len(options) > quota else options
        kept.extend(keep)
        remain.extend(np.setdiff1d(options, keep))
    quota_rows = np.r_[kept, rng.choice(remain, n - len(kept), replace=False)].astype(int)
    rng = np.random.default_rng(seed)
    retimed = np.concatenate([rng.choice(pool[C[pool] == c], m, replace=False)
                              for c, m in zip(*np.unique(C[broad], return_counts=True))])
    return {"Uniform": np.sort(uniform), "Quota": np.sort(quota_rows), "Retimed": np.sort(retimed)}


def inner_split(t, rows, dataset, k, draw):
    """Hold out about one fifth of the selected groups for validation."""
    G = t.group.to_numpy()
    present = set(G[rows])
    rng = np.random.default_rng([43871, DATASETS.index(dataset), k, draw])
    universe = np.unique(G[(t.dataset == dataset) & (t.fold != k)])
    ordered = [g for g in rng.permutation(universe) if g in present]
    mask = np.isin(G[rows], ordered[:max(1, (len(present) + 2) // 5)])
    return rows[~mask], rows[mask]


def describe(t, unit, key, phase, rows):
    dataset, k, draw, arm = key
    fit, val = inner_split(t, rows, dataset, k, draw)
    test = t.index[(t.dataset == dataset) & (t.fold == k)].to_numpy()
    C, G = t.cell.to_numpy(), t.group.to_numpy()
    for a, b in [(fit, val), (rows, test)]:
        assert len(a) and len(b) and not set(C[a]) & set(C[b]) and not set(G[a]) & set(G[b])
    return dict(unit=unit, dataset=dataset, fold=k, draw=draw, arm=arm, phase=phase, n=len(rows),
                groups=len(set(G[rows])), n_fit=len(fit), n_validate=len(val), n_test=len(test),
                test_cells=len(set(C[test])), fit_rows=" ".join(map(str, fit)),
                validation_rows=" ".join(map(str, val)))


def make(t):
    C = t.cell.to_numpy()
    plan = sample_training_rows(t)
    for dataset, k, draw, arm in [key for key in plan if key[3] == "Cwide"]:
        key = (dataset, k, draw)
        plan[(*key, "Ccost")] = baseline_adjusted(C, plan[(*key, "Cdense")], plan[(*key, "Cwide")], *key)
    phase = {"Full": 0, "Cdense": 0, "Cwide": 0, "Ccost": 0}
    order = sorted(plan, key=lambda q: (phase.get(q[3], 1), q[2], q[3], q[0], q[1]))
    main_part = [describe(t, u, key, phase.get(key[3], 1), plan[key]) for u, key in enumerate(order)]
    control_part = []
    for dataset, k, draw, arm in [key for key in plan if key[3] == "Cwide"]:
        pool = t.index[(t.dataset == dataset) & (t.fold != k)].to_numpy()
        for name, rows in controls(C, pool, plan[(dataset, k, draw, arm)], dataset, k, draw).items():
            control_part.append(describe(t, 786 + len(control_part), (dataset, k, draw, name), 2, rows))
    assert len(main_part) == 786 and len(control_part) == 180
    return pd.DataFrame(main_part), pd.DataFrame(control_part)


def count(t, splits):
    """Labels, groups, cells and (RWTH) distinct battery visits per selection."""
    out, visits = [], []
    for s in splits.itertuples():
        fit, val = t.loc[ids(s.fit_rows)], t.loc[ids(s.validation_rows)]
        sel, test = pd.concat([fit, val]), t[(t.dataset == s.dataset) & (t.fold == s.fold)]
        out.append(dict(unit=s.unit, dataset=s.dataset, fold=s.fold, draw=s.draw, arm=s.arm, labels=len(sel),
                        train_groups=sel.group.nunique(), train_cells=sel.cell.nunique(),
                        fit_cells=fit.cell.nunique(), validation_cells=val.cell.nunique(),
                        test_cells=test.cell.nunique(), inner_group_overlap=len(set(fit.group) & set(val.group)),
                        outer_group_overlap=len(set(sel.group) & set(test.group)),
                        capacity_tests_incl_baseline=len(sel) + sel.cell.nunique(), steps=sel.step.nunique()))
        if s.dataset == "RWTH":
            labelled = set(zip(sel.cell, sel.step))
            base = {(c, 0) for c in sel.cell}
            history = {(c, max(0, i - back)) for c, i in labelled for back in (1, 2)} - base - labelled
            visits.append(dict(unit=s.unit, arm=s.arm, fold=s.fold, draw=s.draw, followup_labels=len(labelled),
                               baselines=len(base), additional_history_visits=len(history),
                               unique_source_visits=len(labelled) + len(base) + len(history)))
    return pd.DataFrame(out), pd.DataFrame(visits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", help="folder with the stored files to compare with")
    a = ap.parse_args()
    t = read_input(a.input)
    main_part, control_part = make(t)
    audit, visits = count(t, pd.concat([main_part, control_part]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    differing = []
    for name, df in [("inner-splits.csv.gz", main_part), ("control-splits.csv.gz", control_part),
                     ("audit.csv", audit), ("rwth-visit-audit.csv", visits)]:
        df.to_csv(out / name, index=False)
        if a.check:
            old = pd.read_csv(find(a.check, name))
            same = pd.read_csv(out / name)[old.columns].equals(old)
            print(f"{name}: {len(df)} rows,", "identical to the archive" if same else "DIFFERS from the archive")
            differing += [] if same else [name]
    if differing:
        raise SystemExit(f"check failed: {', '.join(differing)}")


if __name__ == "__main__":
    main()
