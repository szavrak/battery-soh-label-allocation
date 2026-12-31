# Battery State-of-Health Estimation with Tabular Models: Effects of Training Set Size and Label Allocation

Code and stored results for the article by Sultan Zavrak, Ali İhsan Aygün and Osman Dikmen
(Duzce University).

The study asks whether a fixed number of capacity labels should come from a few cells measured often or
from many cells measured rarely. It compares fifteen model configurations on the MATR (134 cells) and
RWTH (48 cells) archives.

## Contents

- [`SCRIPTS.md`](SCRIPTS.md): each script, the two Python environments, the full run and the checks against the stored results
- [`DATA.md`](DATA.md): the meaning of each data table
- `input-table.csv`: the eleven inputs, the target and the fold of all 1,790 assessments
- `per-cell.parquet`: the error of every configuration for every test cell
- `primary-TabPFN35.parquet`, `fixed-readout-TabPFN35.parquet`: predictions of TabPFN 3.5

## Rebuild the result tables without training

```sh
pip install -r requirements-tabpfn.txt
mkdir -p work
python make_splits.py --input input-table.csv --out work --check .
python score_models.py --root . --out work/tables --check .
```

`--check` stops with an error if a value differs from the stored one.

## What is not included

The raw battery files and the TabPFN weights must be obtained from their publishers. `SCRIPTS.md` lists the
sources, and `checkpoints.csv` lists the weight files with their SHA-256 digests.

## License

The MIT License in `LICENSE` covers the Python scripts. It does not cover the data tables (`.csv`, `.csv.gz` and `.parquet`
files), which derive from the sources below and stay subject to their terms.

## Terms of the sources

RWTH data are published under CC BY 4.0. The MATR page states no license; cite Severson et al. (2019).
The TabPFN 3.5 license limits the use of its outputs to non-commercial purposes. This applies to the two
TabPFN 3.5 prediction files.
