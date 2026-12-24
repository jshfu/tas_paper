"""Pressure-driven AQP1 simulations in a fixed orthorhombic membrane cell."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openmm import XmlSerializer, unit
from openmm.app import CharmmPsfFile

TEMPERATURE = 303.15
SEED = 42030
STRIDE = 1000
SEGMENT = 100_000
DRIVE_PN = 3.68
ARG_K, ARG_LIMIT = 20.0, 3.2  # kcal/mol/Å², Å
HALF_WIDTH = 4.0  # Å on either side of the periodic seam
CA_K, P_K = 0.12, 0.8  # kcal/mol/Å²
CHARMM_FILES = tuple(
    Path(__file__).with_name("charmm36") / name
    for name in (
        "top_all36_prot.rtf", "par_all36m_prot.prm",
        "top_all36_lipid.rtf", "par_all36_lipid.prm",
        "toppar_water_ions.str", "aqp1_pope.prm",
    )
)


@dataclass(frozen=True)
class Sites:
    numbers: np.ndarray
    names: np.ndarray
    resnames: np.ndarray
    resids: np.ndarray
    resindices: np.ndarray

    @classmethod
    def load(cls, initial):
        with np.load(initial / "atoms.npz", allow_pickle=False) as data:
            if any(data[key].shape != (84552,) for key in data.files):
                raise ValueError("Expected 84,552 AQP1 sites in trajectory order")
            return cls(**data)

    def groups(self):
        ca = np.flatnonzero(self.names == "CA")
        phosphorus = np.flatnonzero(self.numbers == 15)
        oxygen = np.flatnonzero((self.resnames == "TIP3") & (self.numbers == 8))
        if (len(ca), len(phosphorus), len(oxygen)) != (996, 183, 15535):
            raise ValueError("Expected the AQP1 tetramer with 183 POPE lipids and 15,535 waters")
        return tuple(indices.astype(np.int32) for indices in (ca, phosphorus, oxygen))

    def arg197_pairs(self):
        arg = (self.resids == 197) & (self.resnames == "ARG")
        pairs = np.stack([np.flatnonzero(arg & (self.names == name)) for name in ("NH1", "O")], axis=1)
        if pairs.shape != (4, 2) or not np.all(self.resindices[pairs[:, 0]] == self.resindices[pairs[:, 1]]):
            raise ValueError("Expected one Arg197 contact per AQP1 monomer")
        return pairs.astype(np.int32)

    def pore_markers(self):
        markers = np.array([
            np.flatnonzero((self.resids == resid) & (self.names == name))
            for resid, name in [(78, "ND2"), (194, "ND2"), (197, "CZ")]
        ])
        if markers.shape != (3, 4):
            raise ValueError("Expected two NPA asparagines and Arg197 in each monomer")
        return markers


def driving_terms(reference, indices, sign, pairs):
    """The boundary force is nonconservative; only the springs contribute energy."""
    import jax.numpy as jnp
    from jax_md import space

    ca, phosphorus, oxygen = indices
    reference = jnp.asarray(reference)

    def drive(position, box, **kwargs):
        real = space.transform(box, position)
        length = box[2, 2]
        z = real[oxygen, 2] % length
        inside = (z < HALF_WIDTH) | (z >= length - HALF_WIDTH)
        force = sign * DRIVE_PN * 0.0006241509074  # pN to eV/Å
        return jnp.zeros_like(real).at[oxygen, 2].add(jnp.where(inside, force, 0.0))

    def restraint(position, box):
        xyz = space.transform(box, position)
        delta = xyz - reference
        lengths = jnp.diag(box)
        delta -= jnp.round(delta / lengths) * lengths
        dr = xyz[pairs[:, 0]] - xyz[pairs[:, 1]]
        dr -= jnp.round(dr / lengths) * lengths
        excess = jnp.sqrt(jnp.maximum(jnp.sum(dr**2, axis=1), ARG_LIMIT**2)) - ARG_LIMIT
        return (
            0.5
            * 0.043364114
            * (
                CA_K * jnp.sum(delta[ca, 2] ** 2)
                + P_K * jnp.sum(delta[phosphorus] ** 2)
                + ARG_K * jnp.sum(excess**2)
            )
        )

    return drive, restraint


def run_so3former(sites, state, model, params, sign, output, steps, settings):
    import jax
    from ase import Atoms, units

    from so3_mlff.inference.jax_md import create_nvt_fn, periodic_system, run_md

    jax.config.update("jax_default_matmul_precision", "highest")
    xyz = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    cell = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
    velocity = state.getVelocities(asNumpy=True).value_in_unit(unit.angstrom / unit.picosecond)
    atoms = Atoms(
        numbers=sites.numbers,
        positions=xyz,
        cell=cell,
        pbc=True,
    )
    # Both production directions retained the restart's center-of-mass motion.
    atoms.set_velocities(velocity / (1000 * units.fs))
    drive, restraint = driving_terms(xyz, sites.groups(), sign, sites.arg197_pairs())
    # Keep restraint centers at the restart coordinates, then prepare the MD state.
    atoms.wrap()
    energy, shift, neighbors = periodic_system(
        model,
        params,
        atoms,
        precision="default",
        short_capacity=1.15,
        cell_multiplier=1.0,
    )

    def restrained(x, neighbor, **kwargs):
        return energy(x, neighbor, **kwargs) + restraint(x, kwargs["box"])

    integrator = create_nvt_fn(
        restrained,
        shift,
        units.fs,
        TEMPERATURE * units.kB,
        gamma=1 / (1000 * units.fs),
        external_force=drive,
    )
    run_md(
        steps,
        atoms,
        *integrator,
        neighbors,
        output_path=output / "nvt.h5",
        step_stride=STRIDE,
        report_every=STRIDE,
        state_save_interval=10_000,
        rng_seed=SEED,
        T_K=TEMPERATURE,
        neighbor_extra_capacity=2,
        restart_configuration=settings,
    )


def simulate(initial, output, method, direction, steps, checkpoint, platform, psf_path=None):
    sites = Sites.load(initial)
    state = XmlSerializer.deserialize((initial / "equilibrated_state.xml").read_text())
    sign = {"up": 1, "down": -1}[direction]
    digest = hashlib.sha256()
    for path in (initial / "atoms.npz", initial / "equilibrated_state.xml"):
        digest.update(path.read_bytes())
    if method == "so3former_small":
        import jax

        from scripts.models import load_model

        model, params = load_model(checkpoint, use_splines=False)
        digest.update((checkpoint / "hyperparameters.json").read_bytes())
        for array in jax.tree.leaves(params):
            digest.update(np.asarray(array).tobytes())
    else:
        if psf_path is None:
            raise ValueError("CHARMM36m requires the original AQP1 PSF via --psf")
        psf_bytes = psf_path.read_bytes()
        if hashlib.sha256(psf_bytes).hexdigest() != (
            "6ae0b4e1bbbc63d4d256dce86fe3d66abba67787ae8fd45f18e6250333a38973"
        ):
            raise ValueError("PSF does not match the equilibrated AQP1 system")
        digest.update(psf_bytes)
        psf = CharmmPsfFile(str(psf_path))
        box = state.getPeriodicBoxVectors()
        psf.setBox(box[0][0], box[1][1], box[2][2])
        for path in CHARMM_FILES:
            digest.update(path.read_bytes())
    settings = {
        "method": method,
        "drive_pN": sign * DRIVE_PN,
        "lipid_restraint_axes": "xyz",
        "arg197_max_distance_A": ARG_LIMIT,
        "arg197_k_kcal_mol_A2": ARG_K,
        "temperature_K": TEMPERATURE,
        "seed": SEED,
        "step_fs": 1,
        "steps": steps,
        "stride": STRIDE,
        "inputs_sha256": digest.hexdigest(),
    }
    if method == "so3former_small":
        settings["remove_com_motion"] = False
    output.mkdir(parents=True, exist_ok=True)
    record = output / "params.json"
    if record.exists():
        if json.loads(record.read_text()) != settings:
            raise ValueError("Output directory belongs to another MD configuration")
    elif any(output.iterdir()):
        raise ValueError("Use an empty output directory for a new simulation")
    else:
        record.write_text(json.dumps(settings, indent=2) + "\n")
    if method == "so3former_small":
        run_so3former(sites, state, model, params, sign, output, steps, settings)
    else:
        from scripts.aquaporin.charmm import run_charmm

        run_charmm(psf, sites, state, sign, output, steps, platform)
