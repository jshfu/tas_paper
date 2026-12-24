"""SPICE LES molecular fluids: fixed-cell preparation, NPT, and phase averages."""

import csv
import hashlib
import json
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from ase import Atoms, units
from ase.io import read, write
from ase.md.npt import NPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import BFGS

from scripts.models import MLFFCalculator
from so3_mlff.inference.jax_md import create_npt_fn, periodic_system, run_md
from scripts.models import load_model
from scripts.liquids.gas import run_gas, save_npz


def sample_liquid(model, params, atoms, directory):
    """Evaluate the potential energy of each saved float32 frame."""
    cache = directory / "liquid_samples.npz"
    rows = []
    if cache.exists():
        with np.load(cache) as saved:
            if saved["complete"]:
                return
            rows = saved["samples"].tolist()
    with h5py.File(directory / "traj.h5") as source:
        frames = source["traj/frames"]
        atoms = atoms.copy()
        atoms.set_cell(frames["cell"][0])
        energy, _, lists = periodic_system(model, params, atoms)
        evaluate = jax.jit(energy)
        neighbors = [None, None]
        for frame in range(len(rows), len(frames["step"])):
            box = jnp.asarray(frames["cell"][frame])
            x = (jnp.asarray(frames["positions"][frame]) @ jnp.linalg.inv(box)) % 1
            for index, fn in enumerate(lists):
                nb = neighbors[index]
                if nb is not None:
                    nb = nb.update(x, box=box)
                if nb is None or bool(nb.did_buffer_overflow):
                    nb = fn.allocate(x, box=box, extra_capacity=5)
                neighbors[index] = nb
            value = float(evaluate(x, neighbor=tuple(n.idx for n in neighbors), box=box))
            atoms.set_cell(np.asarray(box))
            atoms.set_velocities(frames["velocities"][frame])
            rows.append(
                [int(frames["step"][frame]), value, atoms.get_volume(), atoms.get_temperature()]
            )
            if len(rows) % 100 == 0:
                save_npz(cache, samples=rows, numbers=atoms.numbers, complete=False)
    save_npz(cache, samples=rows, numbers=atoms.numbers, complete=True)


def optimize_liquid(model, params, atoms, directory, steps):
    """Relax the packed box at fixed volume and leave its calculator attached."""
    directory.mkdir(parents=True, exist_ok=True)
    optimized = directory / "opt_structure.xyz"
    if optimized.exists():
        atoms = read(optimized)
    atoms.calc = MLFFCalculator(model, params)
    if not optimized.exists() and steps:
        optimizer = BFGS(atoms, logfile=str(directory / "optimization.log"))
        if not optimizer.run(fmax=0.2, steps=steps):
            raise RuntimeError(f"BFGS did not converge: {directory.name}")
        write(optimized, atoms, write_results=False)
    return atoms


def run_liquid(model, params, atoms, directory, settings):
    directory.mkdir(parents=True, exist_ok=True)
    equilibrated = directory / "equilibrated_structure.xyz"
    seed = settings["liquid_seed"]
    temperature = settings["temperature_K"]
    if equilibrated.exists():
        atoms = read(equilibrated)
    else:
        atoms = optimize_liquid(model, params, atoms, directory, settings["optimization_steps"])
        MaxwellBoltzmannDistribution(
            atoms, temperature_K=temperature, rng=np.random.default_rng(seed)
        )
        if settings["equilibration_steps"]:
            # pfactor=None disables cell dynamics during the ASE phase.
            dyn = NPT(
                atoms,
                timestep=units.fs,
                temperature_K=temperature,
                ttime=10 * units.fs,
                pfactor=None,
                externalstress=0.0,
            )
            dyn.attach(
                lambda: print(
                    f"Equilibration: {dyn.nsteps}/{settings['equilibration_steps']}", flush=True
                ),
                interval=250,
            )
            dyn.run(settings["equilibration_steps"])
        write(equilibrated, atoms, write_results=False)
        atoms.calc = None
    energy, shift, lists = periodic_system(model, params, atoms)
    integrator = create_npt_fn(
        energy,
        shift,
        units.fs,
        units.kB * temperature,
        settings["pressure_bar"] * units.bar,
        barostat_kwargs={"chain_length": 5, "tau": 500 * units.fs, "chain_steps": 2},
        thermostat_kwargs={"chain_length": 5, "tau": 50 * units.fs, "chain_steps": 1},
    )
    run_md(
        settings["production_steps"],
        atoms,
        *integrator,
        lists,
        output_path=directory / "traj.h5",
        step_stride=settings["sample_interval"],
        rng_seed=seed,
        T_K=temperature,
        state_save_interval=10000,
        report_every=1000,
        restart_configuration=settings,
    )
    sample_liquid(model, params, atoms, directory)


GAS_SEEDS = (101, 102, 103)
GAS_STARTS = Path("assets/liquids/gas")


def liquid_start(initial, name):
    if name == "morpholine":
        return Path("assets/liquids/morpholine-chair.extxyz")
    return initial / name / "liquid.extxyz"


def simulate(checkpoint, initial, output, phase, fluid, *, use_splines=False, **options):
    jax.config.update("jax_default_matmul_precision", "highest")
    names = sorted(p.parent.name for p in initial.glob("*/gas.extxyz"))
    if len(names) != 39 or (fluid and fluid not in names):
        raise ValueError("Expected the 39 paper inputs and a valid compound name")
    model, params = load_model(checkpoint, use_splines=False)
    if use_splines:
        from so3_mlff.model.io import with_cutoff_splines

        model = with_cutoff_splines(model, params)
        options.update(use_splines=True, spline_end_A=model.cutoff)
    else:
        if model.model.splines is not None:
            raise RuntimeError("Expected direct radial filters")
        # Legacy runs used splines and have no corresponding restart field.
        options["use_splines"] = False
    print(f"Radial splines: {use_splines}; matmul precision: highest", flush=True)
    if not model.model.use_les:
        raise ValueError("Molecular liquid MD requires an LES checkpoint")
    digest = hashlib.sha256((checkpoint / "hyperparameters.json").read_bytes())
    for array in jax.tree.leaves(params):
        digest.update(np.asarray(array).tobytes())
    for name in names:
        digest.update((GAS_STARTS / f"{name}.xyz").read_bytes())
        digest.update(liquid_start(initial, name).read_bytes())
    digest.update((GAS_STARTS / "morpholine-chair.xyz").read_bytes())
    settings = dict(
        options,
        temperature_K=298.15,
        pressure_bar=1.01325,
        timestep_fs=1.0,
        liquid_seed=99,
        gas_seeds=list(GAS_SEEDS),
        gamma_ps=5.0,
        fluids=names,
        inputs_sha256=digest.hexdigest(),
    )
    output.mkdir(parents=True, exist_ok=True)
    record = output / "params.json"
    if record.exists() and json.loads(record.read_text()) != settings:
        raise ValueError("Output directory belongs to another MD configuration")
    if not record.exists():
        record.write_text(json.dumps(settings, indent=2) + "\n")
    if phase in ("gas", "both"):
        # Preserve the original batch size and hence the noise streams. The
        # isolated chair control replaces morpholine from the 39-molecule batch.
        for seed in GAS_SEEDS:
            replica = output / "gas" / str(seed)
            opts = dict(settings, gas_seed=seed, optimization_steps=0)
            molecules = {name: read(GAS_STARTS / f"{name}.xyz") for name in names}
            run_gas(model, params, molecules, replica, opts)
            chair = {"morpholine": read(GAS_STARTS / "morpholine-chair.xyz")}
            run_gas(model, params, chair, replica / "chair", opts)
    if phase in ("liquid", "both"):
        for name in [fluid] if fluid else names:
            directory = output / name
            if (directory / "complete.txt").exists():
                continue
            print(f"Liquid: {name}", flush=True)
            run_liquid(model, params, read(liquid_start(initial, name)), directory, settings)
            (directory / "complete.txt").write_text("Complete\n")
            jax.clear_caches()


def summarize(root, output):
    """Report density and classical ideal-gas vaporization enthalpy after 200 ps."""
    results = []
    for path in sorted(root.glob("*/liquid_samples.npz"), key=lambda p:p.parent.name.casefold()):
        with np.load(path) as liquid:
            name = path.parent.name
            gas_samples = []
            for seed in GAS_SEEDS:
                replica = root / "gas" / str(seed)
                if name == "morpholine":
                    replica /= "chair"
                with np.load(replica / name / "gas_batched/samples.npz") as gas:
                    np.testing.assert_array_equal(liquid["numbers"], np.tile(gas["numbers"], 64))
                    g = gas["samples"]
                    gas_samples.append(g[g[:, 0] >= 200000])
            lq = liquid["samples"]
            lq = lq[lq[:, 0] >= 200000]
            for phase in (lq, *gas_samples):
                if (
                    not np.array_equal(phase[:, 0], np.arange(200000, 300001, 100))
                    or not np.isfinite(phase).all()
                ):
                    raise ValueError(f"Incomplete or invalid samples for {path.parent.name}")
            count = 64
            mass = Atoms(numbers=liquid["numbers"]).get_masses().sum()
            density = mass / units.mol / (lq[:, 2] * 1e-24)
            enthalpy = (lq[:, 1] + 1.01325 * units.bar * lq[:, 2]) / count
            delta = (
                np.mean([g[:, 1].mean() for g in gas_samples]) + units.kB * 298.15 - enthalpy.mean()
            )
            results.append(
                {
                    "compound": path.parent.name,
                    "density_g_cm3": density.mean(),
                    "heat_of_vaporization_kJ_mol": delta * units.mol / units.kJ,
                }
            )
    if len(results) != 39:
        raise ValueError("Expected both phases for all 39 liquids")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
