"""Cumulative distinct-patient floor for dynamic prediction releases (synthetic)."""

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine.methods_ext._dynamic_prediction_history import GridHistory

FLOOR = 10


def _released_rows(groups):
    # Public counts cover observed groups only; the unobserved group is never counted.
    return [(groups == g).astype(float) for g in np.unique(groups) if g >= 0]


def _isolating_sets(rows, patients):
    """Atom unions (singles and pairs) below the floor that the counts identify."""
    if not rows:
        return []
    matrix = np.vstack(rows)
    support = matrix.any(axis=0)
    _, atoms = np.unique(matrix.T, axis=0, return_inverse=True)
    atoms = np.where(support, atoms.ravel(), -1)
    labels = [a for a in np.unique(atoms) if a >= 0]
    found = []
    for i, a in enumerate(labels):
        for b in labels[i:]:
            target = np.isin(atoms, [a, b]).astype(float)
            size = patients[target > 0].nunique()
            if not 0 < size < FLOOR:
                continue
            x, *_ = np.linalg.lstsq(matrix.T, target, rcond=None)
            if np.allclose(matrix.T @ x, target, atol=1e-7):
                found.append(size)
    return found


def _release_grid(levels_by_cell, patients):
    history, rows, used = GridHistory(), [], []
    for levels in levels_by_cell:
        level = history.release(
            [None if g is None else pd.Series(g) for g in levels], patients, FLOOR
        )
        used.append(level)
        if level is not None:
            rows += _released_rows(np.asarray(levels[level]))
    return rows, used


def test_coarse_fallback_checks_cumulative_groups():
    # Reviewer pattern: landmarks 4, 8 x horizons 5, 9. Pairwise label changes stay
    # above the floor while the always-positive group has one patient.
    sizes = {"early": 20, "shared": 1, "middle": 20, "late": 20, "none": 40}
    signature = {
        "early": (1, 1, -1, -1),
        "shared": (1, 1, 1, 1),
        "middle": (0, 1, 1, 1),
        "late": (0, 0, 0, 1),
        "none": (0, 0, 0, 0),
    }
    cells = np.repeat([signature[k] for k in sizes], list(sizes.values()), axis=0).T
    patients = pd.Series([f"synthetic_{i}" for i in range(cells.shape[1])])
    for old in range(4):
        for new in range(old + 1, 4):
            changed = cells[old] != cells[new]
            pairs = pd.Series(patients[changed].to_numpy()).groupby(
                [cells[old][changed], cells[new][changed]]
            )
            assert pairs.nunique().min() >= FLOOR
    total = [np.where(c < 0, -1, 0) for c in cells]
    rows, used = _release_grid([(None, c, t) for c, t in zip(cells, total)], patients)
    # The two later cells would complete the always-positive group.
    assert used == [1, 1, None, None]
    assert _isolating_sets(rows, patients) == []
    # The ungated fallback recovers the single patient from the same counts.
    ungated = [r for c in cells for r in _released_rows(c)]
    assert 1 in _isolating_sets(ungated, patients)


def _random_case(seed):
    rng = np.random.default_rng(seed)
    cell_n = rng.integers(1, 5) * rng.integers(1, 4)
    type_n = rng.integers(2, 7)
    sizes = rng.integers(1, 31, size=type_n)
    patient_type = np.repeat(np.arange(type_n), sizes)
    patients = pd.Series([f"synthetic_{i}" for i in range(len(patient_type))])
    if rng.random() < 0.5:
        # Some patients contribute a second stay with its own trajectory type.
        extra = rng.choice(len(patients), size=len(patients) // 4, replace=False)
        patient_type = np.r_[patient_type, rng.integers(0, type_n, size=len(extra))]
        patients = pd.concat([patients, patients.iloc[extra]], ignore_index=True)
    label = rng.integers(-1, 2, size=(cell_n, type_n))[:, patient_type]
    bins = rng.integers(0, 2, size=(cell_n, type_n))[:, patient_type]
    levels = [
        (
            np.where(c >= 0, c + 2 * (b + 1), c) if rng.random() < 0.7 else None,
            c,
            np.where(c < 0, -1, 0),
        )
        for c, b in zip(label, bins)
    ]
    return levels, patients


@pytest.mark.parametrize("seed", range(120))
def test_random_grids_never_isolate_small_groups(seed):
    # Landmarks 1-4 x horizons 1-3, group sizes 1-30: no released count combination
    # identifies a set of fewer than FLOOR distinct patients.
    rows, _ = _release_grid(*_random_case(seed))
    assert _isolating_sets(rows, _random_case(seed)[1]) == []


def test_random_grids_release_at_every_level():
    seen = set()
    for seed in range(120):
        seen.update(_release_grid(*_random_case(seed))[1])
    assert {0, 1, 2, None} <= seen
