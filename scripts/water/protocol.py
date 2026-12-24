"""Water protocol: NVT equilibration followed by isotropic NPT production."""

import hashlib
import json

import jax
import numpy as np
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.units import bar, fs, kB

from so3_mlff.inference.jax_md import create_npt_fn, create_nvt_fn, periodic_system, run_md
from scripts.models import load_model
from so3_mlff.model.io import with_cutoff_splines


def simulate(
    checkpoint,
    box_path,
    protocol,
    output,
    temperature,
    nvt_steps=None,
    npt_steps=None,
    checkpoint_prefix=None,
    checkpoint_step=None,
    repeat=None,
    radial_filters="legacy",
):
    settings = {
        "checkpoint_prefix": "ckpt_epoch",
        "checkpoint_step": None,
        "md_seed": 1,
        "num_nvt_steps": 1000,
        "num_npt_steps": 2200000,
        "time_step_fs": 0.5,
        "pressure_bar": 1.0,
        "repeat": [1, 1, 1],
    }
    if protocol is not None:
        settings.update(json.loads(protocol.read_text()))
        if settings["checkpoint_step"] == 1119000 and checkpoint.name == "so3former_les":
            # Step 1,119,000 and epoch index 299 have identical EMA weights.
            settings.update(checkpoint_prefix="ckpt_epoch", checkpoint_step=299)
    if repeat is not None:
        settings["repeat"] = [repeat] * 3
    settings["temperature_K"] = temperature
    if checkpoint_prefix is not None:
        settings["checkpoint_prefix"] = checkpoint_prefix
    if checkpoint_step is not None:
        settings["checkpoint_step"] = checkpoint_step
    settings["num_nvt_steps"] = settings["num_nvt_steps"] if nvt_steps is None else nvt_steps
    settings["num_npt_steps"] = settings["num_npt_steps"] if npt_steps is None else npt_steps
    for key in ("temperatures_K", "experiment_name", "checkpoint_interval_seconds"):
        settings.pop(key, None)
    settings["box_sha256"] = hashlib.sha256(box_path.read_bytes()).hexdigest()
    jax.config.update("jax_default_matmul_precision", "highest")
    if radial_filters not in ("legacy", "cutoff", "direct"):
        raise ValueError("Unknown radial filter mode")
    model, params = load_model(
        checkpoint,
        settings["checkpoint_prefix"],
        settings["checkpoint_step"],
        use_splines=radial_filters == "legacy",
    )
    if radial_filters == "cutoff":
        model = with_cutoff_splines(model, params)
        settings["spline_end_A"] = model.cutoff
    if radial_filters != "legacy":
        settings.update(use_splines=radial_filters == "cutoff", model_matmul_precision="default")
        if (model.model.splines is not None) != settings["use_splines"]:
            raise ValueError("Unexpected radial filter mode")
    settings["kspace_method"] = "pme" if model.model.use_les else None
    digest = hashlib.sha256((checkpoint / "hyperparameters.json").read_bytes())
    for array in jax.tree.leaves(params):
        digest.update(np.asarray(array).tobytes())
    settings["model_sha256"] = digest.hexdigest()
    settings["checkpoint"] = checkpoint.name
    output.mkdir(parents=True, exist_ok=True)
    record = output / "params.json"
    if record.exists() and json.loads(record.read_text()) != settings:
        raise ValueError("Output directory belongs to another MD configuration")
    record.write_text(json.dumps(settings, indent=2) + "\n")

    atoms = read(box_path).repeat(settings["repeat"])
    print(
        f"Water: {len(atoms)} atoms, filters={radial_filters}, model precision=default", flush=True
    )
    seed = settings["md_seed"]
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature, rng=np.random.default_rng(seed))
    Stationary(atoms)
    energy, shift, neighbors = periodic_system(
        model, params, atoms, precision="default", short_capacity=1.5, cell_multiplier=1.0
    )
    args = energy, shift, settings["time_step_fs"] * fs, temperature * kB
    chain = {"chain_length": 5}
    for phase, integrator in (
        ("nvt", create_nvt_fn(*args, **chain)),
        (
            "npt",
            create_npt_fn(
                *args,
                settings["pressure_bar"] * bar,
                barostat_kwargs=chain.copy(),
                thermostat_kwargs=chain.copy(),
            ),
        ),
    ):
        atoms = run_md(
            settings[f"num_{phase}_steps"],
            atoms,
            *integrator,
            neighbors,
            output_path=output / f"{phase}.h5",
            rng_seed=seed,
            T_K=temperature,
            restart_configuration=dict(settings, phase=phase),
            report_every=1000,
            state_save_interval=1000 if phase == "nvt" else 10000,
        )
