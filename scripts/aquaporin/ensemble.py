"""Calibrate five-seed AQP1 force disagreement on held-out SPICE heavy atoms."""

import json
from collections import defaultdict
from contextlib import ExitStack

import numpy as np
from ase.io import iread

from scripts.aquaporin.chemical_groups import group_of, heavy_group_indices
from scripts.aquaporin.protocol import Sites
from scripts.spice.dataset import TEST_SUBSETS

SEEDS = range(5)
MIN_GROUP = 30
EV_TO_KCAL_MOL = 23.060548


def disagreement(predictions):
    """Population RMS of vector deviations, retaining the frame and atom axes."""
    center = predictions.mean(axis=0, dtype=np.float64)
    squared = np.zeros(center.shape[:-1])
    for forces in predictions:
        delta = forces - center
        squared += np.einsum("...i,...i->...", delta, delta)
    return np.sqrt(squared / len(predictions))


def load_predictions(root, name, frames, key, expected):
    with ExitStack() as stack:
        arrays = []
        for seed in SEEDS:
            path = root / f"seed{seed}" / f"{name}.npz"
            record = stack.enter_context(np.load(path))
            if not np.array_equal(record["frame"], frames) or not np.array_equal(
                record[key], expected
            ):
                raise ValueError(f"Inconsistent atom or frame ordering in {path}")
            forces = record["forces_ev_per_angstrom"]
            if not np.isfinite(forces).all():
                raise ValueError(f"Nonfinite force in {path}")
            arrays.append(forces)
        return np.stack(arrays)


def membrane_predictions(root, initial):
    """Return matched heavy atoms, chemical labels and per-frame disagreement."""
    sites = Sites.load(initial)
    n_term = set(sites.resindices[sites.names == "HT1"])
    c_term = set(sites.resindices[sites.names == "OT1"])
    numbers = sites.numbers
    frames = np.rint(np.linspace(0, 5000, 100)).astype(int)
    forces = load_predictions(root, "membrane", frames, "numbers", numbers)
    if forces.shape != (len(SEEDS), 100, len(numbers), 3):
        raise ValueError("Incomplete membrane predictions")
    heavy = np.flatnonzero(numbers != 1)
    labels = np.array([
        group_of(sites.resnames[i], sites.names[i], sites.resindices[i] in n_term, sites.resindices[i] in c_term)
        for i in heavy
    ])
    return frames, numbers, sites, labels, disagreement(forces[:, :, numbers != 1])


def membrane_groups(root, initial):
    _, _, _, labels, spread = membrane_predictions(root, initial)
    groups = defaultdict(list)
    for label, value in zip(labels, spread.mean(axis=0), strict=True):
        groups[label].append(value)
    return {name: quantiles(values) for name, values in groups.items()}


def quantiles(values):
    median, p99 = np.quantile(values, [0.5, 0.99])
    return {"n_atoms": len(values), "median": float(median), "p99": float(p99)}


def calibration(ensemble, error):
    result = {"ensemble": quantiles(ensemble), "true": quantiles(error)}
    for key in ("median", "p99"):
        denominator = result["ensemble"][key]
        result[f"scale_{key}"] = result["true"][key] / denominator if denominator else None
    result["used_global"] = len(error) < MIN_GROUP or result["scale_median"] is None
    return result


def analyze(data, root):
    membrane = membrane_groups(root, data / "md/aquaporin/initial")
    grouped = defaultdict(list)
    spreads, errors, masks = [], [], []
    offset = structures = 0
    for subset in TEST_SUBSETS:
        name = f"test_{subset}"
        print(name, flush=True)
        sizes, references = [], []
        for atoms in iread(data / "spice/test" / f"{name}.xyz", index=":"):
            for label, indices in heavy_group_indices(atoms.numbers, atoms.positions).items():
                grouped[label].append(indices + offset)
            masks.append(atoms.numbers != 1)
            references.append(atoms.get_forces())
            sizes.append(len(atoms))
            offset += len(atoms)
        structures += len(sizes)
        target = np.concatenate(references).astype(np.float32).astype(float)
        forces = load_predictions(root, name, np.arange(len(sizes)), "size", sizes)
        if forces.shape != (len(SEEDS), *target.shape):
            raise ValueError(f"Incomplete forces for {name}")
        spreads.append(disagreement(forces))
        errors.append(np.mean([np.linalg.norm(f - target, axis=1) for f in forces], axis=0))
    if structures != 50195:
        raise ValueError("Calibration requires all 50,195 structures, including unmasked PubChem")
    spread, error, heavy = map(np.concatenate, (spreads, errors, masks))
    groups = {}
    for label, parts in grouped.items():
        ids = np.concatenate(parts)
        groups[label] = calibration(spread[ids], error[ids])
    spread, error = spread[heavy], error[heavy]
    keep = (spread > 0) & (error > 0)
    report = {
        "seeds": list(SEEDS),
        "structures": structures,
        "snapshots": 100,
        "units": "eV/angstrom",
        "membrane": membrane,
        "groups": groups,
        "global": calibration(spread, error),
        "log_correlation": float(np.corrcoef(np.log(spread[keep]), np.log(error[keep]))[0, 1]),
    }
    (root / "calibration.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    np.savez(root / "heavy_atoms.npz", disagreement=spread, error=error)
    print("Heavy atoms:", len(error), "log correlation:", report["log_correlation"])
