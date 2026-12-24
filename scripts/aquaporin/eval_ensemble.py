"""Predict all SPICE test forces and 100 AQP1 snapshots for one Small seed."""

import argparse
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import jax_md
import numpy as np

from so3_mlff.inference.jax_md import create_energy_fn
from scripts.models import load_model
from scripts.spice.dataset import TEST_SUBSETS
from scripts.spice.evaluation import evaluate


def membrane(model, params, trajectory, output):
    with h5py.File(trajectory) as h5:
        frames = h5["traj/frames"]
        numbers = h5["traj/static/atomic_numbers"][:]
        if not np.array_equal(frames["step"][:], 1000 * np.arange(5001)):
            raise ValueError("Expected the 5 ns SO3Former trajectory sampled every ps")
        indices = np.rint(np.linspace(0, 5000, 100)).astype(int)
        cell = frames["cell"][0]
        if not np.allclose(frames["cell"][indices], np.diag(np.diag(cell))):
            raise ValueError("Expected a fixed orthorhombic cell")
        positions = np.stack([frames["positions"][i] for i in indices]).astype(np.float32)

    # Build edges in fractional coordinates, differentiate in Cartesian Å.
    box = jnp.asarray(cell)
    fractional, _ = jax_md.space.periodic_general(box, fractional_coordinates=True)
    cartesian, _ = jax_md.space.periodic_general(box, fractional_coordinates=False)
    build = jax_md.partition.neighbor_list(
        fractional,
        box,
        model.cutoff,
        format=jax_md.partition.Sparse,
        dr_threshold=0.0,
        capacity_multiplier=1.15,
        fractional_coordinates=True,
        minimum_cell_size_multiplier=1.0,
    )
    energy = create_energy_fn(model, params, numbers, cartesian, precision="default")
    gradient = jax.jit(jax.grad(energy))
    neighbors = None
    forces = np.empty_like(positions)
    for i, xyz in enumerate(positions):
        x = jnp.asarray(xyz)
        frac = x / jnp.diag(box)
        if neighbors is not None:
            neighbors = neighbors.update(frac, neighbor=neighbors.idx)
        if neighbors is None or neighbors.did_buffer_overflow:
            neighbors = build.allocate(frac, extra_capacity=2)
            if neighbors.did_buffer_overflow:
                raise RuntimeError(f"Neighbor overflow at frame {indices[i]}")
        forces[i] = -np.asarray(gradient(x, neighbors.idx, box=box))
        if not np.isfinite(forces[i]).all():
            raise FloatingPointError(f"Invalid forces at frame {indices[i]}")
        if (i + 1) % 10 == 0:
            print(f"AQP1 {i + 1}/100", flush=True)
    np.savez(output, frame=indices, numbers=numbers, forces_ev_per_angstrom=forces)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path("data"))
parser.add_argument("--trajectory", type=Path, help="Downward SO3Former-S NVT trajectory")
parser.add_argument("--seed", type=int, required=True, choices=range(5))
parser.add_argument("--output", type=Path, default=Path("outputs/md/aquaporin/ensemble"))
parser.add_argument("--system", choices=("both", "membrane", "spice"), default="both")
args = parser.parse_args()
name = "so3former_small" + (f"_seed{args.seed}" if args.seed else "")
model, params = load_model(args.data / "checkpoints" / name)
out = args.output / f"seed{args.seed}"
out.mkdir(parents=True, exist_ok=True)
if args.system != "spice":
    trajectory = args.trajectory or args.data / "md/aquaporin/trajectories/so3former_small/down/nvt.h5"
    membrane(model, params, trajectory, out / "membrane.npz")
if args.system != "membrane":
    spice = args.data / "spice"
    sources = [spice / "test" / f"test_{key}.xyz" for key in TEST_SUBSETS]
    with jax.default_matmul_precision("highest"):
        evaluate(
            model, params, sources, out, 64, spice / "energy_shifts.json", exclude_pubchem=False
        )
