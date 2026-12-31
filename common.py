"""Shared names, file lookup and scoring helpers.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT_SHA = "99d7f9e40732f0a1e0f6daf8e63ed98c53ed0c2cc306171218b5ab49496f0dd0"
DATASETS = ["MATR", "RWTH"]
FEATURES = [f"x{i}" for i in range(11)]
KEYS = ["dataset", "fold", "draw", "arm"]
MODEL_SEEDS = (13781, 864203)


def find(root, name):
    """Locate a stored file in a folder."""
    path = Path(root) / name
    if path.exists():
        return path
    raise FileNotFoundError(f"{name} not found under {root}")


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def read_input(path):
    assert sha256(path) == INPUT_SHA, "input table hash mismatch"
    return pd.read_csv(path, float_precision="round_trip")


def ids(text):
    return np.array(text.split(), dtype=int)


def predictions_ok(row, pred, expected_rows, seeds):
    """Exact test rows in order, one finite prediction per row and seed."""
    return (np.array_equal(row, expected_rows) and np.shape(pred) == (seeds, len(expected_rows))
            and np.isfinite(pred).all())


def read_splits(folder):
    """All 966 training selections, indexed by unit."""
    s = pd.concat([pd.read_csv(find(folder, n)) for n in ("inner-splits.csv.gz", "control-splits.csv.gz")],
                  ignore_index=True)
    assert np.array_equal(s.unit, np.arange(966))
    return s


def cell_mae(cells, y, pred):
    """MAE in SOH percentage points with equal weight per cell."""
    _, inv = np.unique(cells, return_inverse=True)
    return np.mean(np.bincount(inv, weights=100 * np.abs(y - pred)) / np.bincount(inv))
