# Scripts

These scripts cover every step from the source files to the result tables. They were consolidated after the reported runs and checked against the saved results (below).

They run from this folder with `--root .`.

| Step | Script | Output |
|---|---|---|
| 1 | `build_inputs.py` | The 1,790-row input table with outer folds, from the MATR and RWTH files |
| 2 | `make_splits.py` | The 966 training selections, their validation splits and label, cell and visit counts |
| 3 | `train_models.py` | Validation, refits and test predictions for the 15 configurations and three input scalings |
| 4 | `score_models.py` | Error summaries, paired differences, conditional intervals, secondary tables, the two references without a model and the RWTH comparison at 87 days quoted in the introduction |
| Check | `tabpfn_fixed_readout.py`, `fixed_readout_analysis.py` | Same readout for dense and broad samples |

`common.py` holds shared names and helpers. Steps 1, 2 and 4 and the TabPFN fits use `requirements-tabpfn.txt`. The other models use `requirements-models.txt`.

## Source files

- MATR: the three batch files dated 2017-05-12, 2017-06-30 and 2018-04-12 from <https://data.matr.io/1/>.
- RWTH: the ZIP of <https://github.com/isea-rwth-aachen/battery-degradation-trajectory-prediction> at revision `488eb68c23898f46308f58b9299088c287b9380d`.
- TabPFN weights: the Hugging Face repositories, file names and SHA-256 digests are in `checkpoints.csv`. `train_models.py` checks each digest before fitting.

## Quick test

In this folder, the commands below rebuild the result tables from the saved per-cell errors and refit TabPFN 3.5 on four selections (dense and broad samples on MATR and RWTH):

```sh
python make_splits.py --input input-table.csv --out work --check .
python score_models.py --root . --out work/tables --check .
python train_models.py --root . --models TabPFN35 --weights WEIGHTS --units 12 18 15 21 --out work/test
python train_models.py --root . --models TabPFN35 --out work/test --check .
```

## Full run

`ARCHIVE` is this folder and `WEIGHTS` the folder with the six checkpoints. All new files go to `work`, so the archive stays unchanged. `BASE` and `PFN` are the Python interpreters of the two environments.

```sh
PFN build_inputs.py --matr MATR_DIR --rwth rwth.zip --out work/input-table.csv     # create work/ first
PFN make_splits.py --input work/input-table.csv --out work --check ARCHIVE
cp ARCHIVE/checkpoints.csv work/

NINE="Ridge RF CatBoost XGBoost HistGB HistGB-SRL MLP LSTM TabM"
SIX="TabPFN2 TabPFN25 TabPFN26 TabPFN3 TabPFN35 TabPFN35Fast"
BASE train_models.py --root work --models $NINE --out work/run
PFN  train_models.py --root work --models $SIX --weights WEIGHTS --out work/run
PFN  train_models.py --root work --models $NINE $SIX --out work/run --combine
for p in standard clipped; do
  BASE train_models.py --root work --pipeline $p --models $NINE --out work/run
  PFN  train_models.py --root work --pipeline $p --models TabPFN35 --weights WEIGHTS --out work/run
  PFN  train_models.py --root work --pipeline $p --models $NINE TabPFN35 --out work/run --combine
done

PFN score_models.py --root work --run work/run --out work/tables --check ARCHIVE
```

In zsh, write `${=NINE}` and `${=SIX}`. Add `--shard 0/4` to `--shard 3/4` to the fitting commands for parallel processes. Finished selections are kept, so an interrupted run can be restarted. `--combine` needs all 966 selections of a model.

Every `--check` stops with an error if rows, columns or settings differ, or if a value differs by more than 0.0001 points. The repository holds row predictions for TabPFN 3.5 only. Refits of the other models can be compared through the result tables, or by refitting them.

## Checks on 17 December 2026

| Output | Compared with the archive |
|---|---|
| Input table | Byte-identical |
| Training selections, validation splits, counts | Identical, 966 of 966 |
| Result tables and intervals, every column, from the archived per-cell scores and again from all 35 saved prediction files | Within 3e-14 in all 11 tables. The later table `rwth-soh-87-days.csv` was made with the same function that checks it |
| Refits of all 15 configurations, primary scaling, 102 selections | Nine other estimators identical, TabPFN within 1.2e-5 points |
| Refits of the ten configurations with standardized and with clipped inputs, same 102 selections | Nine other estimators identical, TabPFN 3.5 within 7.3e-5 points |
| Ridge and XGBoost, all 966 selections, fitted, combined and scored | Predictions and settings identical, tables within 3e-14 |

The 102 selections hold one training draw for every dataset, outer fold, training fraction and sampling rule, plus the six full-data selections. Every refit chose the archived setting. The other selections were not refitted, except all 966 for Ridge and XGBoost (table above) and the TabPFN 3.5 refits of the fixed-readout check (180 dense, broad and adjusted selections).

The scripts do not cover the batch checks (`batch-check.csv`, `batch-neighbors.csv`) or the clipping counts (`diagnostics.csv`). Their outputs are saved. The equal-policy, leave-one-policy-out, per-batch and readout counts in the article are simple aggregations of `per-cell.parquet`, `selection.csv` and the split files.

## Details not obvious from the article

- Seeds: 217 and 218 (outer folds), 20261217 (learning-curve, dense and broad samples), 47533 (adjusted samples), 590013 (uniform, quota and random timing), 43871 (validation groups), 13781 and 864203 (models), 754334 and 754335 (bootstrap in `score_models.py`), 20261217 (bootstrap in `fixed_readout_analysis.py`). The two bootstraps use different random streams, so their endpoints differ slightly. The article quotes `score_models.py` for the selected readout.
- The three control samples of one fold and draw restart the same random stream.
- A quota is at least one label per cell. A column that is constant in the fitting data becomes zero under maximum absolute scaling. Neither case occurred.
- The 20-epoch and 40-epoch candidates come from one training run. Both TabPFN readouts come from one fit.
