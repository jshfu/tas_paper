"""Independent isolated molecules in one JAX batch, in the paper's RNG order."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import FIRE


def save_npz(path, **arrays):
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **arrays)
    temp.replace(path)


def batched_force(model, params, molecules):
    """All directed intramolecular pairs, with a dynamic short-range mask."""
    numbers = np.concatenate([a.numbers for a in molecules])
    segments = np.repeat(np.arange(len(molecules)), list(map(len, molecules)))
    j, i = map(
        jnp.asarray, np.where((segments[:, None] == segments) & ~np.eye(len(numbers), dtype=bool))
    )
    template = {
        "idx_i": i,
        "idx_j": j,
        "idx_i_lr": i,
        "idx_j_lr": j,
        "atomic_numbers": jnp.asarray(np.r_[numbers, 0]),
        "node_mask": jnp.arange(len(numbers) + 1) < len(numbers),
        "batch_segments": jnp.asarray(np.r_[segments, len(molecules)]),
        "graph_mask": jnp.arange(len(molecules) + 1) < len(molecules),
    }

    def energy(x):
        x = jnp.pad(x, ((0, 1), (0, 0)))
        dr = x[j] - x[i]
        inputs = dict(
            template,
            positions=x,
            displacements=dr,
            edge_mask=jnp.sum(dr**2, axis=1) < model.cutoff**2,
        )
        values = model.apply(params, inputs)["energy"][:-1].reshape(-1)
        return values.sum(), values

    @jax.jit
    def evaluate(x):
        (_, values), gradient = jax.value_and_grad(energy, has_aux=True)(x)
        return values, -gradient

    return evaluate


def run_gas(model, params, molecules, root, settings):
    """Batched FIRE followed by ASE Langevin (fixcm=False) with JAX noise."""
    names = list(molecules)
    atoms = list(molecules.values())
    counts = np.array(list(map(len, atoms)))
    offsets = np.r_[0, counts.cumsum()]
    segments = jnp.asarray(np.repeat(np.arange(len(names)), counts))
    combined = Atoms(
        numbers=np.concatenate([a.numbers for a in atoms]),
        positions=np.concatenate([a.positions for a in atoms]),
    )
    masses = jnp.asarray(combined.get_masses()[:, None])
    evaluate = batched_force(model, params, atoms)
    seed = settings["gas_seed"]
    temperature = settings["temperature_K"]
    state_dir = root / "_gas_batched"
    state_dir.mkdir(parents=True, exist_ok=True)
    restart = state_dir / "restart.npz"
    for name in names:
        (root / name / "gas_batched").mkdir(parents=True, exist_ok=True)

    class BatchCalculator(Calculator):
        implemented_properties = ("energy", "forces")

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            e, f = evaluate(jnp.asarray(atoms.positions))
            self.results = {"energy": float(e.sum()), "forces": np.asarray(f)}

    if restart.exists():
        with np.load(restart) as saved:
            x, v, key = (jnp.asarray(saved[k]) for k in ("x", "v", "key"))
            step = int(saved["step"])
            samples = saved["samples"].tolist()
    else:
        combined.calc = BatchCalculator()
        if settings["optimization_steps"]:
            optimizer = FIRE(combined, maxstep=0.1, logfile=str(state_dir / "optimization.log"))
            if not optimizer.run(fmax=0.05, steps=settings["optimization_steps"]):
                raise RuntimeError("Gas FIRE did not converge")
        x = jnp.asarray(combined.positions)
        for index, mol in enumerate(atoms):
            mol.positions = np.asarray(x[offsets[index] : offsets[index + 1]])
            MaxwellBoltzmannDistribution(
                mol, temperature_K=temperature, rng=np.random.default_rng(seed)
            )
            write(
                root / names[index] / "gas_batched/initial_structure.xyz", mol, write_results=False
            )
        v = jnp.asarray(np.concatenate([a.get_velocities() for a in atoms]))
        key, step, samples = jax.random.PRNGKey(seed), 0, []

    dt = settings["timestep_fs"] * units.fs
    friction = settings["gamma_ps"] / (1000 * units.fs)
    sigma = jnp.sqrt(2 * units.kB * temperature * friction / masses)
    c1 = dt / 2 - dt**2 * friction / 8
    c2 = dt * friction / 2 - dt**2 * friction**2 / 8
    c3 = jnp.sqrt(dt) * sigma / 2 - dt**1.5 * friction * sigma / 8
    c5 = dt**1.5 * sigma / (2 * jnp.sqrt(3))
    c4 = friction * c5 / 2

    def advance(_, state):
        pos, vel, force, rng = state
        rng, a, b = jax.random.split(rng, 3)
        xi, eta = jax.random.normal(a, pos.shape), jax.random.normal(b, pos.shape)
        dx, dv = c5 * eta, c3 * xi - c4 * eta
        vel = vel + c1 * force / masses - c2 * vel + dv
        new_pos = pos + dt * vel + dx
        vel = (new_pos - pos - dx) / dt
        _, force = evaluate(new_pos)
        return new_pos, vel + c1 * force / masses - c2 * vel + dv, force, rng

    @jax.jit
    def block(state, steps):
        return jax.lax.fori_loop(0, steps, advance, state)

    _, force = evaluate(x)
    eq = settings["equilibration_steps"]
    interval = settings["sample_interval"]
    end = eq + settings["production_steps"]
    while step < end:
        remaining = eq - step if step < eq else end - step
        n = min(interval, remaining)
        x, v, force, key = block((x, v, force, key), n)
        step += n
        if step > eq and (step - eq) % interval == 0:
            energy, _ = evaluate(x)
            kinetic = 0.5 * masses[:, 0] * jnp.sum(v * v, axis=1)
            temps = (
                2
                * jax.ops.segment_sum(kinetic, segments, len(names))
                / (3 * jnp.asarray(counts) * units.kB)
            )
            row = np.column_stack([np.full(len(names), step - eq), energy, temps])
            if not np.isfinite(row).all():
                raise ValueError("Nonfinite gas sample")
            samples.append(row.tolist())
        if step % 1000 == 0 or step in (eq, end):
            save_npz(restart, x=x, v=v, key=key, step=step, samples=samples)
            print(f"Gas: {step}/{end}", flush=True)
    for i, mol in enumerate(atoms):
        directory = root / names[i] / "gas_batched"
        mol.positions = np.asarray(x[offsets[i] : offsets[i + 1]])
        mol.set_velocities(np.asarray(v[offsets[i] : offsets[i + 1]]))
        write(directory / "final_structure.xyz", mol, write_results=False)
        save_npz(
            directory / "samples.npz",
            samples=np.asarray(samples).reshape(-1, len(names), 3)[:, i],
            numbers=mol.numbers,
            settings=json.dumps(settings),
        )
