"""Small CPU checks for periodic dynamics and driven AQP1."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from ase import Atoms, units
from jax_md import partition, space

from so3_mlff.inference.jax_md import create_nvt_fn, run_md
from scripts.aquaporin.protocol import driving_terms
from scripts.aquaporin.transport import CENTERS, Bilayer


class Dynamics(unittest.TestCase):
    def test_external_force_in_both_thermostats(self):
        x = jnp.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        bias = jnp.array([[0.0, 0.0, 0.5], [0.0, 0.0, -0.5]])

        def energy(x, **kwargs):
            return jnp.sum(x**2) / 2

        def drive(x, *, box, **kwargs):
            return bias * box[2, 2]

        for gamma in (None, 0.1):
            with self.subTest(gamma=gamma):
                init, _ = create_nvt_fn(
                    energy, space.free()[1], 0.01, 0.03, gamma=gamma, external_force=drive
                )
                state = init(jax.random.PRNGKey(1), x, box=jnp.eye(3) * 3)
                np.testing.assert_allclose(state.force, -x + 3 * bias)

    def test_bilayer_excursions(self):
        # A return, a crossing, a pore visit, a periodic wrap and an unfinished visit.
        tracker = Bilayer(5)
        pos = np.zeros((5, 3))
        for i, z in enumerate(([20] * 5, [52, 52, 52, 99, 52], [20, 80, 80, 1, 53])):
            pos[:, 2] = z
            if i == 1:
                pos[2, :2] = CENTERS[0]
            tracker.update(pos, np.full(3, 100), 30, 70)
        result = tracker.summary(np.arange(5))
        self.assertEqual(result["midplane_oxygen_indices"], [0, 1, 4])
        self.assertEqual(result["crossing_oxygen_indices"], [1])

    def test_aqp_drive_and_restraints(self):
        box = jnp.eye(3) * 20
        # C-alpha, phosphorus, then waters across both sides of the periodic seam.
        xyz = jnp.array(
            [[2.0, 1.0, 19.0], [1.0, 2.0, 1.0], [0.0, 0.0, 3.9], [0.0, 0.0, 10.0], [0.0, 0.0, 16.1]]
        )
        reference = xyz.at[:2].set(jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]))
        for sign in (-1, 1):
            drive, restraint = driving_terms(
                reference,
                (np.array([0]), np.array([1]), np.arange(2, 5)),
                sign,
                np.array([[0, 1], [2, 3]]),
            )
            expected = np.zeros((5, 3))
            expected[[2, 4], 2] = sign * 3.68 * 0.0006241509074
            np.testing.assert_allclose(drive(xyz / 20, box), expected, rtol=1e-6)
            # Only z for CA, all axes for phosphorus, using minimum images.
            self.assertAlmostEqual(
                float(restraint(xyz / 20, box)),
                0.5 * 0.043364114 * (0.12 * 4 + 0.8 * 6 + 20 * (6.1 - 3.2) ** 2),
                places=5,
            )

    def test_langevin_restart(self):
        atoms = Atoms("HHO", positions=[[1, 1, 1], [1, 2, 1], [2, 1, 1]], cell=[10] * 3, pbc=True)
        atoms.set_velocities([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0], [0.0, 0.0, 0.0]])
        box = jnp.asarray(atoms.cell.array)
        displacement, shift = space.periodic_general(box, fractional_coordinates=True)
        neighbors = partition.neighbor_list(
            displacement, box, 3.0, fractional_coordinates=True, format=partition.Sparse
        )

        def energy(x, **kwargs):
            return jnp.sum(displacement(x[0], x[1]) ** 2)

        integrator = create_nvt_fn(energy, shift, units.fs, 300 * units.kB, gamma=0.1)

        def simulate(path, end, seed=7):
            run_md(
                end,
                atoms,
                *integrator,
                neighbors,
                output_path=path,
                step_stride=5,
                rng_seed=seed,
                restart_configuration={"seed": seed},
            )

        with TemporaryDirectory() as tmp:
            full, split = Path(tmp) / "full.h5", Path(tmp) / "split.h5"
            simulate(full, 20)
            simulate(split, 10)
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                simulate(split, 20, seed=8)
            simulate(split, 20)
            with h5py.File(full) as a, h5py.File(split) as b:
                np.testing.assert_array_equal(b["traj/frames/step"][:], [0, 5, 10, 15, 20])
                for key in ("positions", "velocities", "cell"):
                    np.testing.assert_allclose(
                        a[f"traj/frames/{key}"][:], b[f"traj/frames/{key}"][:], atol=1e-6
                    )
