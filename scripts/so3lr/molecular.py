"""Frozen QUID dimers and relaxed harmonic frequencies for QVib v4."""

import json

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read
from ase.optimize import LBFGS
from scipy.constants import atomic_mass, c, electron_volt

from scripts.models import load_model
from scripts.so3lr.protocol import CHECKPOINT

CM = np.sqrt(electron_volt / atomic_mass) * 1e8 / (2 * np.pi * c)
KCAL = 23.06055


def potential(checkpoint):
    """Pad to a small set of shapes; rebuild the 4.5 Å graph at every displacement."""
    if checkpoint.name == "so3lr_release":
        from scripts.models.so3lr_release import load_release

        jax.config.update("jax_enable_x64", True)
        release, _ = load_release(checkpoint, quid=True)

        @jax.jit
        def reference(x, z):
            i, j = map(jnp.asarray, np.where(~np.eye(len(z), dtype=bool)))
            near = jnp.sum((x[j] - x[i]) ** 2, axis=1) < 4.5**2
            a, b = np.triu_indices(len(z), 1)
            return release(
                {
                    "positions": x,
                    "atomic_numbers": z,
                    "idx_i": jnp.where(near, i, -1),
                    "idx_j": jnp.where(near, j, -1),
                    "idx_i_lr": a,
                    "idx_j_lr": b,
                    "total_charge": jnp.zeros(1),
                    "num_unpaired_electrons": jnp.zeros(1, "i"),
                }
            )

        def call_reference(x, z):
            e, f = reference(x.astype(float), z.astype("i"))
            return float(e), np.asarray(f)

        return call_reference
    model, params = load_model(checkpoint, ckpt_step=CHECKPOINT)

    def energy(x, params, z, charge):
        n = len(z)
        i, j = map(jnp.asarray, np.where(~np.eye(n, dtype=bool)))
        dx = x[j] - x[i]
        valid = (z[i] > 0) & (z[j] > 0)
        near = valid & (jnp.sum(dx**2, axis=1) < 4.5**2)
        cap = min(len(i), 65 * n)
        ids = jnp.nonzero(near, size=cap, fill_value=0)[0]
        keep = jnp.arange(cap) < near.sum()
        batch = {
            "positions": x,
            "atomic_numbers": z,
            "node_mask": z > 0,
            "graph_mask": jnp.array([True, False]),
            "batch_segments": (z == 0).astype("i4"),
            "idx_i": jnp.where(keep, i[ids], n - 1),
            "idx_j": jnp.where(keep, j[ids], n - 1),
            "displacements": jnp.where(keep[:, None], dx[ids], 1.0),
            "edge_mask": keep,
            "idx_i_lr": jnp.where(valid, i, n - 1),
            "idx_j_lr": jnp.where(valid, j, n - 1),
            "edge_mask_lr": valid,
            "total_charge": jnp.array([charge, 0.0]),
            "num_unpaired_electrons": jnp.zeros(2, "i4"),
        }
        outputs = model.apply(params, batch)
        q = outputs["partial_charges"] * (z > 0)
        return jnp.where(near.sum() <= cap, outputs["energy"][0], jnp.nan), q.sum()

    predict = jax.jit(jax.value_and_grad(energy, has_aux=True))

    def call(x, z, charge=0):
        n = len(z)
        pad = next(k + 1 - n for k in (24, 48, 72, 168, 300, 700) if n <= k)
        (e, q), grad = predict(
            np.pad(x.astype("f"), ((0, pad), (0, 0))),
            params,
            np.pad(z.astype("i"), (0, pad)),
            np.float32(charge),
        )
        if not np.isfinite(float(e)) or not np.isclose(q, charge, atol=0.001):
            raise ValueError(f"energy={e}, total charge={q}, requested={charge}")
        return float(e), -np.array(grad[:n], float)

    return call


class Molecule(Calculator):
    implemented_properties = ("energy", "forces")

    def __init__(self, call):
        super().__init__()
        self.call = call

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        energy, forces = self.call(atoms.positions, atoms.numbers, atoms.info["charge"])
        self.results = {"energy": energy, "forces": forces}


def frequencies(atoms, step=0.01):
    x = atoms.positions.copy()
    h = np.empty((x.size, x.size))
    for i in range(x.size):
        d = np.zeros_like(x)
        d.flat[i] = step
        atoms.positions = x + d
        plus = atoms.get_forces()
        atoms.positions = x - d
        minus = atoms.get_forces()
        h[:, i] = (minus - plus).ravel() / (2 * step)
    atoms.positions = x
    mass = np.sqrt(np.repeat(atoms.get_masses(), 3))
    values = np.linalg.eigh((h + h.T) / (2 * np.outer(mass, mass)))[0]
    return CM * np.sign(values) * np.sqrt(abs(values))


def quid(root, call, done):
    with h5py.File(root / "QUID.h5") as h:
        if len(h) != 42:
            raise ValueError("Expected 42 equilibrium complexes")
        for key, g in h.items():
            if key in done:
                continue
            energies = []
            for name in ("dimer", "big_monomer", "small_monomer"):
                if abs(g["properties/hCHG/" + name][:].sum()) >= 0.001:
                    raise ValueError(f"{key}: charged fragment")
                energies.append(call(g["positions/" + name][:], g["atoms/" + name][:])[0])
            e, b, s = energies
            yield (
                key,
                {
                    "prediction": KCAL * (e - b - s),
                    "reference": KCAL * g["Eint/PBE0+MBD"][()],
                },
            )


def qvib(root, call, done, reference):
    with h5py.File(reference / "qvib_data.h5") as h:
        for molecule, group in h["harmonic"].items():
            for conf, g in group.items():
                key = f"{molecule}/{conf}"
                if key in done:
                    continue
                ref = g["pbe0_mbd"]
                if call is None:
                    target = ref["frequencies_cm1"][:]
                    freq = g["so3lr/frequencies_cm1"][:]
                    n = min(len(freq), len(target))
                    yield key, {"fig1_mae": float(abs(freq[:n] - target[:n]).mean())}
                    continue
                atoms = read(root / "example_inputs/conformers" / key / "geometry.extxyz")
                np.testing.assert_allclose(atoms.positions, ref["positions_final"][:], atol=1e-8)
                atoms.calc = Molecule(call)
                opt = LBFGS(atoms, logfile=None)
                converged = opt.run(fmax=0.005, steps=10000)
                freq = frequencies(atoms)
                target = ref["frequencies_cm1"][:]
                n = min(len(freq), len(target))
                yield (
                    key,
                    {
                        "fig1_mae": float(abs(freq[:n] - target[:n]).mean()),
                        "converged": bool(converged),
                        "steps": opt.nsteps,
                    },
                )


def run(test, root, checkpoint, path, reference=None):
    """Resume after each complete dimer or conformer, including the relaxation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = {
        "test": test,
        "data": str(root.resolve()),
        "checkpoint": str(checkpoint.resolve()) if checkpoint else "so3lr",
    }
    if test == "qvib":
        settings["reference"] = str((reference or root).resolve())
    state = json.loads(path.read_text()) if path.exists() else {"settings": settings, "results": {}}
    if state["settings"] != settings:
        raise ValueError(f"Different inputs: choose another output directory ({path})")
    results = state["results"]
    total = 42 if test == "quid" else 1366
    with jax.default_matmul_precision("highest"):
        call = None
        if checkpoint:
            call = potential(checkpoint)
        cases = (
            quid(root, call, results)
            if test == "quid"
            else qvib(root, call, results, reference or root)
        )
        for key, row in cases:
            results[key] = row
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, allow_nan=False) + "\n")
            tmp.replace(path)
            if len(results) % 25 == 0:
                print(f"{test}: {len(results)}/{total}", flush=True)
    if len(results) != total:
        raise ValueError(f"Expected {total} cases, found {len(results)}")
    errors = [
        v["fig1_mae"] if test == "qvib" else abs(v["prediction"] - v["reference"])
        for v in results.values()
    ]
    print(test, "MAE", np.mean(errors))
