"""Molecular SO3LR model variants and the seed-0 transfer split."""

from contextlib import ExitStack, contextmanager
from itertools import islice
from pathlib import Path

import h5py
import numpy as np

from so3_mlff.data.format.ase_xyz import AseXYZDataset
from so3_mlff.data.format.flat import FlatMolecules
from so3_mlff.data.loader import DataLoader, DatasetScales
from so3_mlff.utils.batch import atoms_to_jraph, graph_to_batch_fn
from scripts.common.training import load_recipe

CONFIGS = Path(__file__).resolve().parents[2] / "scripts/so3lr/configs"
VARIANTS = tuple(sorted(p.stem for p in CONFIGS.glob("*.json")))
EPOCHS = 40
# Orbax numbers epoch directories from zero.
CHECKPOINT = EPOCHS - 1


def build(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown SO3LR variant: {variant}")
    model, config, recipe = load_recipe(CONFIGS / f"{variant}.json")
    if recipe["epochs"] != EPOCHS:
        raise ValueError(f"{variant}: expected {EPOCHS} completed epochs")
    return model, config, recipe


def split(size):
    if size != 3856645:
        raise ValueError(f"Expected 3,856,645 structures; found {size}")
    ids = np.arange(size)
    train = np.random.default_rng(0).choice(ids, int(size * 0.98), replace=False)
    return train, np.setdiff1d(ids, train)


def structure_counts(training, crambin):
    """Count atoms by split without loading coordinates or constructing graphs."""
    with h5py.File(training, "r") as f:
        counts = np.diff(f["structure_ptr"][:])
        indices, _ = split(len(counts))
        train = counts[indices]
    sizes = []
    with crambin.open() as stream:
        for line in stream:
            if line.strip():
                n = int(line)
                if sum(1 for _ in islice(stream, n + 1)) != n + 1:
                    raise ValueError("Incomplete crambin frame")
                sizes.append(n)
    if len(sizes) != 5624:
        raise ValueError("Expected 5,624 GeMS crambin fragments")
    length = max(train.max(), max(sizes)) + 1
    return np.column_stack(
        (
            np.arange(length),
            np.bincount(train, minlength=length),
            np.bincount(sizes, minlength=length),
        )
    )


@contextmanager
def training_data(path, workers):
    with ExitStack() as stack:
        dataset = FlatMolecules(path, cutoff=4.5)
        stack.callback(dataset.close)
        loaders = {}
        for key, idx in zip(("train", "valid"), split(len(dataset)), strict=True):
            loader = DataLoader(
                dataset,
                idx=idx,
                batch_size=256,
                num_workers=workers,
                graph_to_batch_fn=graph_to_batch_fn,
            )
            stack.callback(loader.close)
            loaders[key] = loader
        yield loaders, DatasetScales(1.0, 1.0), {k: len(v) for k, v in loaders.items()}


class Crambin(AseXYZDataset):
    def get_graph(self, idx):
        return atoms_to_jraph(self.get_atoms(idx), self.cutoff, np.inf, electronic=True)
