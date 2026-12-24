"""Run periodic water dynamics with SO3Former-LES using ASE or JAX-MD."""

import argparse
from pathlib import Path

import numpy as np
from ase import units
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

from examples import setup_gpu
from scripts.models import MLFFCalculator
from so3_mlff.inference.jax_md import create_nvt_fn, periodic_system, run_md
from scripts.models import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["ase", "jax-md"])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("outputs/examples"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    setup_gpu()
    model, params = load_model("data/checkpoints/so3former_les")
    atoms = read("data/md/water/initial_coordinates.xyz", index=0)
    temperature = 300.0
    dt = 0.5 * units.fs
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature, rng=np.random.default_rng(0))
    Stationary(atoms)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"{args.engine}: {len(atoms)} atoms, {args.steps} steps", flush=True)

    if args.engine == "ase":
        atoms.calc = MLFFCalculator(model, params)
        path = args.output / "water.traj"
        dynamics = VelocityVerlet(
            atoms, timestep=dt, trajectory=str(path), logfile="-", loginterval=10
        )
        dynamics.run(args.steps)
    else:
        energy, shift, neighbors = periodic_system(
            model, params, atoms, short_capacity=1.5, cell_multiplier=1.0
        )
        init, step = create_nvt_fn(energy, shift, dt, temperature * units.kB)
        path = args.output / "water.h5"
        atoms = run_md(
            args.steps,
            atoms,
            init,
            step,
            neighbors,
            T_K=temperature,
            step_stride=10,
            output_path=path,
            state_save_interval=100,
        )
    if not np.isfinite(atoms.positions).all():
        raise FloatingPointError("Nonfinite positions")
    print(f"Trajectory: {path}")


if __name__ == "__main__":
    main()
