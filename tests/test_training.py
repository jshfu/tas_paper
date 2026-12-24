"""CPU tests for the SPICE loss, optimizer and sample-count schedule."""

import unittest
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from so3_mlff.training.train import make_optimizer, training_schedule, training_step
from scripts.common.training import DEFAULTS, load_recipe


class HarmonicPair:
    def apply(self, params, inputs, training):
        # Two directed edges share one spring; graph 1 is padding.
        energy = params["k"] * jnp.sum(inputs["displacements"] ** 2) / 4
        return {"energy": jnp.array([energy, 0.0])}


class Training(unittest.TestCase):
    def test_force_norm_and_clipped_update(self):
        # Bond length 5, k=2: E=25, force norm 10 at both atoms.
        batch = {
            "positions": jnp.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]),
            "idx_i": jnp.array([0, 1]),
            "idx_j": jnp.array([1, 0]),
            "graph_mask": jnp.array([True, False]),
            "node_mask": jnp.array([True, True, False]),
            "num_nodes": jnp.array([2, 1]),
            "energy": jnp.array([5.0, 0.0]),
            "forces": jnp.array([[3.0, 4.0, 0.0], [-3.0, -4.0, 0.0], [0.0, 0.0, 0.0]]),
        }
        scales = SimpleNamespace(energy_per_atom=2.0, force_scale=2.0)
        optimizer = make_optimizer(DEFAULTS)
        step = training_step(
            HarmonicPair(), optimizer, training_schedule(DEFAULTS, 951005), scales, DEFAULTS
        )
        p = {"k": jnp.array(2.0)}
        new, ema, state, loss, finite = step(p, p, optimizer.init(p), 0, batch)
        self.assertTrue(bool(finite))
        self.assertAlmostEqual(float(loss), 0.01 * 5 + 0.99 * 2.5, places=6)
        self.assertAlmostEqual(float(state[1][0].mu["k"]), 0.1, places=6)
        self.assertAlmostEqual(float(new["k"]), 2 - 0.001 * (1 + 0.002), places=6)
        self.assertAlmostEqual(float(ema["k"]), 2 - 0.001 * 0.001002, places=7)

    def test_schedule_at_stage_boundary(self):
        size = 951005
        _, _, large = load_recipe("scripts/spice/configs/so3former_large.json")
        schedule = training_schedule(large, size)
        before = 110 * size - 1
        rate = 1e-5 + 0.00099 * (1 + np.cos(np.pi * before / (200 * size))) / 2
        np.testing.assert_allclose(schedule(before), [rate, 0.01], rtol=1e-6)
        np.testing.assert_allclose(schedule(before + 1), [1e-4, 0.1])
        np.testing.assert_allclose(schedule(200 * size), [1e-4, 0.1])
        np.testing.assert_allclose(
            training_schedule(DEFAULTS, size)(150 * size), [0.000505, 0.01], rtol=1e-6
        )
