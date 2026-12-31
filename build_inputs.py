"""Build the 1,790-row model input table from the MATR and RWTH source files.

MATR: the three batch .mat files of Severson et al. (2019), dated 2017-05-12,
2017-06-30 and 2018-04-12 (https://data.matr.io/1/). RWTH: the ZIP of
github.com/isea-rwth-aachen/battery-degradation-trajectory-prediction at
revision 488eb68c23898f46308f58b9299088c287b9380d.

Inputs x0-x10: age (MATR cycles, RWTH days), baseline capacity, three sensor
values at baseline, then the same three at each of the two preceding records.
Sensors: internal resistance, mean and maximum temperature on MATR; 2 s and
10 s discharge-pulse resistance and check-up temperature on RWTH.

  python build_inputs.py --matr MATR_DIR --rwth rwth.zip --out input-table.csv
"""
import argparse
import io
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio

from common import DATASETS, INPUT_SHA, sha256

# Second-batch records that continue cells of the first batch, and the cell
# flagged by the data source for a collection fault.
CONTINUATIONS = ["B2C08", "B2C09", "B2C10", "B2C16", "B2C17"]
FAULTY = ["B3C38"]


def read_matr(folder):
    """Per-cycle summary values of every MATR record."""
    paths = sorted(Path(folder).glob("*.mat"))
    assert len(paths) == 3, "expected the three MATR batch files"
    records = []
    for j, path in enumerate(paths, 1):
        with h5py.File(path, "r") as fp:
            batch = fp["batch"]
            for i, ref in enumerate(batch["summary"][()].ravel(), 1):
                rec = pd.DataFrame({name: v[()].ravel() for name, v in fp[ref].items()})
                policy = fp[batch["policy_readable"][i - 1, 0]][()].ravel()
                rec["policy"] = "".join(map(chr, policy)).strip().replace("-newstructure", "").strip()
                rec["rec"] = f"B{j}C{i:02}"
                rec["seq"] = np.arange(1, len(rec) + 1)
                records.append(rec)
    m = pd.concat(records, ignore_index=True)
    assert (m.cycle == m.seq).all()
    return m[~m.rec.isin(CONTINUATIONS + FAULTY)]


def read_rwth(path):
    """Capacity check-ups with median discharge-pulse resistances."""
    z = zipfile.ZipFile(path)

    def mat(name):
        return sio.loadmat(io.BytesIO(z.read(name)), simplify_cells=True)

    visits = []
    for name in (n for n in z.namelist() if n.endswith("lean_data.mat")):
        v = {k: x for k, x in mat(name).items() if not k.startswith("__")}
        if "CapDCH1" not in v:
            continue
        pulse_file = name.replace("lean_data.mat", "pulse.mat")
        pulses = mat(pulse_file)["pulse"] if pulse_file in z.NameToInfo else []
        pulses = [pulses] if isinstance(pulses, dict) else pulses
        for seconds in (2, 10):
            r = [p["resistance"] for p in pulses if p["Duration"] == seconds and p["Current"] < 0]
            v[f"r{seconds}"] = np.median(r) if r else np.nan
        v["cell"], v["src"] = name.split("/")[-3], name.split("/")[-2]
        visits.append(v)
    rw = pd.DataFrame(visits).sort_values(["cell", "StartDate"]).reset_index(drop=True)
    assert not rw.duplicated(["cell", "StartDate"]).any()
    assert ((rw.StartDate - rw.groupby("cell").EndDate.shift(1)).dropna() > 0).all()
    # The archived table was built from a CSV copy of this frame. The default CSV
    # parser changes the last digit of some values, so repeat that step here.
    return pd.read_csv(io.StringIO(rw.to_csv(index=False)))


def row(dataset, cell, group, step, target, source, capacity, baseline, age, sensors):
    x = np.r_[age, baseline, np.concatenate(sensors)]
    assert len(x) == 11 and np.isfinite(x).all() and capacity > 0 and baseline > 0
    return dict(dataset=dataset, cell=cell, group=group, step=step, target_source=target,
                latest_feature_source=source, soh=capacity / baseline,
                **{f"x{i}": v for i, v in enumerate(x)})


def assessments(matr, rwth):
    rows = []
    for cell, g in matr.groupby("rec"):
        g = g.set_index("seq")
        policy = g.policy.iloc[0]
        policy = policy + "C" if policy == "4C(31%)-5" else policy

        def sensors(i):
            return g.loc[i, ["IR", "Tavg", "Tmax"]].astype(float).values

        for i in range(50, min(len(g), 500) + 1, 50):  # baseline is cycle 2
            rows.append(row("MATR", cell, policy, i // 50, str(i), str(i - 1), g.QDischarge[i],
                            g.QDischarge[2], i, [sensors(2), sensors(i - 2), sensors(i - 1)]))
    for cell, g in rwth.groupby("cell"):
        g = g.reset_index(drop=True)
        assert len(g) >= 11 and "BOL" in g.DigaProgrammName[0]
        assert g.DigaProgrammName.iloc[1:11].str.startswith("TBA_CU").all()

        def sensors(i):
            return g.loc[i, ["r2", "r10", "checkup_temp"]].astype(float).values

        for i in range(1, 11):
            days = (g.StartDate[i] - g.StartDate[0]) / 86400
            rows.append(row("RWTH", cell, cell, i, g.src[i], g.src[i - 1], g.CapDCH1[i], g.CapDCH1[0],
                            days, [sensors(0), sensors(max(0, i - 2)), sensors(i - 1)]))
    t = pd.DataFrame(rows)
    assert not t.duplicated(["dataset", "cell", "step"]).any()
    return t


def add_folds(t):
    """Three outer folds that keep each group together and balance cell counts."""
    t["fold"] = -1
    for j, dataset in enumerate(DATASETS):
        size = t[t.dataset == dataset].drop_duplicates("cell").groupby("group").size()
        cells = np.zeros(3, int)
        order = size.sample(frac=1, random_state=217 + j).sort_values(ascending=False, kind="stable")
        for group in order.index:
            k = cells.argmin()
            cells[k] += size[group]
            t.loc[(t.dataset == dataset) & (t.group == group), "fold"] = k
    assert t.groupby(["dataset", "group"]).fold.nunique().max() == 1
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matr", required=True, help="folder with the three MATR batch .mat files")
    ap.add_argument("--rwth", required=True, help="ZIP of the RWTH repository at revision 488eb68")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = add_folds(assessments(read_matr(a.matr), read_rwth(a.rwth)))
    t.to_csv(a.out, index_label="row")
    print(t.groupby("dataset").agg(rows=("soh", "size"), cells=("cell", "nunique"), groups=("group", "nunique")))
    if sha256(a.out) != INPUT_SHA:
        raise SystemExit("SHA-256 DIFFERS from the archived table")
    print("SHA-256 matches the archived table")


if __name__ == "__main__":
    main()
