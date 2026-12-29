"""Patient-level train/validation split."""
from __future__ import annotations

import re

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def patient_id(path: str) -> str:
    name = path.split("/")[-1]
    if m := re.match(r"person\d+", name):
        return m.group()
    if m := re.match(r"((?:NORMAL2-)?IM-\d+)", name):
        return m.group()
    raise ValueError(f"unrecognised file name: {path}")


def groups_for(paths, shas) -> np.ndarray:
    """One group per patient, merging patients that share a byte-identical file."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for path, sha in zip(paths, shas, strict=True):
        parent[find(patient_id(str(path)))] = find("sha:" + str(sha))
    return np.array([find(patient_id(str(p))) for p in paths])


def train_val_indices(paths, shas, y, seed: int = 0):
    groups = groups_for(paths, shas)
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    train, val = next(folds.split(np.zeros(len(y)), y, groups))
    assert not set(groups[train]) & set(groups[val])
    return train, val


def calibration_half(paths) -> np.ndarray:
    """Mask of the test images used for recalibration: half the patients of each class."""
    ids = np.array([patient_id(str(p)) for p in paths])
    rng = np.random.default_rng(2026)
    chosen: set[str] = set()
    for normal in (True, False):
        pool = sorted({i for i in ids if i.startswith("person") != normal})
        chosen |= set(rng.permutation(pool)[: len(pool) // 2])
    return np.isin(ids, list(chosen))
