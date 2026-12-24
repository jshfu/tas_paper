"""Batch energy and force predictions for distorted ethanol geometries."""

import argparse
from pathlib import Path

import jax
import numpy as np
from ase.build import molecule
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from examples import setup_gpu
from scripts.models import load_model
from so3_mlff.predict import energy_forces, make_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("data/checkpoints/so3former_small"))
    parser.add_argument("--output", type=Path, default=Path("outputs/examples/ethanol.extxyz"))
    args = parser.parse_args()
    setup_gpu()
    model, params = load_model(args.checkpoint)
    atoms = molecule("CH3CH2OH")
    batch = make_batch(atoms, model.cutoff)

    def predict(positions):
        energies, forces = energy_forces(model, params, dict(batch, positions=positions))
        # make_batch appends one padding graph with one dummy atom.
        return energies[0], forces[:-1]

    # All pairs stay within the cutoff, so the conformers share a graph.
    rng = np.random.default_rng(0)
    xyz = atoms.positions + rng.normal(0, 0.04, (1024, len(atoms), 3))
    distances = np.linalg.norm(xyz[:, :, None] - xyz[:, None, :], axis=-1)
    if distances.max() >= model.cutoff:
        raise ValueError("Conformers exceed the fixed graph cutoff")
    positions = np.pad(xyz.astype("f"), ((0, 0), (0, 1), (0, 0)))
    predict_batch = jax.jit(jax.vmap(predict))
    frames = []
    for chunk in np.split(positions, 16):
        energies, forces = jax.device_get(predict_batch(chunk))
        if not (np.isfinite(energies).all() and np.isfinite(forces).all()):
            raise FloatingPointError("Nonfinite prediction")
        for coords, energy, force in zip(chunk, energies, forces, strict=True):
            frame = atoms.copy()
            frame.positions = coords[:-1]
            frame.calc = SinglePointCalculator(frame, energy=float(energy), forces=force)
            frames.append(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, frames, format="extxyz")
    print(f"Wrote {len(frames)} labeled structures to {args.output}")


if __name__ == "__main__":
    main()
