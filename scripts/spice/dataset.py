"""SPICE sources, elemental references and splits for the MLFF data loader."""

import hashlib
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from so3_mlff.data.dataset import ResidualEnergyDataset
from so3_mlff.data.format.ase_db import AseDBDataset
from so3_mlff.data.format.ase_xyz import AseXYZDataset
from so3_mlff.data.loader import DataLoader, compute_dataset_scales
from so3_mlff.utils.batch import graph_to_batch_fn

REFERENCES = Path(__file__).resolve().parents[2] / "data/spice/energy_shifts.json"
TEST_SUBSETS = (
    "des370k_dimers",
    "des370k_monomers",
    "dipeptides",
    "pubchem",
    "qmugs",
    "solvated_amino_acids",
    "water",
)
TRAIN_SHA256 = "a51e4980b4996d26b4470739ea03938a0498a814975021450b703d51e1c3bc08"
PUBCHEM_SHA256 = "a844eed2a727676325bd0e2fb3953c26ac62f2ce47c5cf0cbcd4fd3fa8571c59"
PUBCHEM_EXCLUDED = (
    2146,
    3655,
    10104,
    14269,
    16216,
    20399,
    22348,
    26248,
    26679,
    28342,
    30970,
    31750,
    33383,
)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def get_spice_dset(database, references, model, batch_size, num_workers=4):
    """Train on the full split and monitor a fixed 5% sample of it."""
    shifts = json.loads(references.read_text())
    cutoff_lr = np.inf if model.model.use_les else None
    with ExitStack() as stack:
        dataset = ResidualEnergyDataset(AseDBDataset(database, model.cutoff, cutoff_lr), shifts)
        stack.callback(dataset.close)
        metadata = {"database": sha256(database), "references": sha256(references)}
        scales = compute_dataset_scales(dataset)
        if min(scales.energy_per_atom, scales.force_scale) <= 0:
            raise ValueError("Training requires nonzero energy and force variance")
        options = {
            "batch_size": batch_size,
            "graph_to_batch_fn": graph_to_batch_fn,
            "num_workers": num_workers,
            "queue_batch_size": batch_size,
            "max_queue_size": max(2, 2 * num_workers),
            "preserve_order": True,
        }
        train = DataLoader(dataset, **options)
        stack.callback(train.close)
        valid_idx = np.random.default_rng(0).choice(
            len(dataset), max(1, int(len(dataset) * 0.05)), replace=False
        )
        valid = DataLoader(dataset, idx=valid_idx, graph_limits=train.graph_limits, **options)
        stack.callback(valid.close)
        yield {"train": train, "valid": valid}, scales, metadata


def test_loader(source, model, batch_size, references=REFERENCES, *, exclude_pubchem=True):
    cutoff_lr = np.inf if model.model.use_les else None
    dataset = ResidualEnergyDataset(
        AseXYZDataset(source, model.cutoff, cutoff_lr), json.loads(references.read_text())
    )
    indices = np.arange(len(dataset))
    if source.name == "test_pubchem.xyz":
        if sha256(source) != PUBCHEM_SHA256:
            raise ValueError("PubChem XYZ checksum does not match the frame mask")
        if exclude_pubchem:
            indices = np.delete(indices, PUBCHEM_EXCLUDED)
    return DataLoader(
        dataset,
        idx=indices,
        batch_size=batch_size,
        num_workers=0,
        graph_to_batch_fn=graph_to_batch_fn,
    )
