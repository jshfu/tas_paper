# TAS: atom-wise scaling for molecular force fields

Code and results for [*Atom-Wise Capacity Scaling Shifts the Accuracy–Cost Frontier for Machine Learning Force Fields*](https://arxiv.org/abs/2612.37931).

The [SO3-MLFF library](https://github.com/jshfu/so3_mlff) provides the JAX
implementations of SO3krates and SO3Former, data loaders, training and MD.
This repository contains the paper's experiments, benchmark adapters and results.

## Contents

- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Usage Examples](#usage-examples)
  - [Energies and forces](#energies-and-forces)
  - [Training a model](#training-a-model)
  - [Using an ASE calculator](#using-an-ase-calculator)
  - [Molecular dynamics with ASE and JAX-MD](#molecular-dynamics-with-ase-and-jax-md)
- [Reproducing the paper results](#reproducing-the-paper-results)
  - [OMol-4M](#omol-4m)
  - [SO3LR](#so3lr)
  - [SPICE (Fig. 3a)](#spice-fig-3a)
  - [Molecular dynamics](#molecular-dynamics)
- [Figures and tables](#figures-and-tables)
- [Tests](#tests)
- [Citation and license](#citation-and-license)

## Repository structure
```text
├── examples/                # Prediction and MD with paper checkpoints
├── scripts/                 # Experiments, in paper order
│   ├── models/              # Benchmark adapters and checkpoint loading
│   ├── omol/                # OMol-4M scaling, ablations and application
│   ├── so3lr/               # Crambin, QVib and QUID
│   ├── spice/               # Neutral SPICE training and evaluation
│   ├── water/               # Bulk water at five temperatures
│   ├── liquids/             # 39 molecular liquids
│   ├── aquaporin/           # Water transport through AQP1
│   ├── benchmarks/          # Inference time and memory
│   ├── figures/             # Multi-panel figure assembly
│   └── common/              # Shared training and plotting utilities
├── data/                    # Input manifest, datasets, checkpoints and initial structures
├── results/                 # Published measurements, tracked in Git
├── outputs/                 # Your checkpoints, trajectories, measurements and figures
├── assets/                  # Illustrations and reference data
├── tests/                   # Self-contained CPU tests
├── vendor/                  # Third-party code
├── reproduce.py             # Render figures and tables from measurements
├── pyproject.toml           # Dependencies and optional extras
├── requirements-gpu.txt     # GPU and benchmark installation with pip
└── uv.lock                  # Pinned environment
```

## Installation

Use Python 3.12 and Git. Run the commands from the repository root.
Both installers fetch the SO3-MLFF revision pinned in `pyproject.toml`.
The basic installation supports CPU analysis and [figure generation](#figures-and-tables).
The full installation adds GPU support and the local MACE-JAX and MLIP packages with TAS support.
For single-GPU runs, select a device with `export CUDA_VISIBLE_DEVICES=0`.

### uv (recommended)

[uv](https://docs.astral.sh/uv/) uses `uv.lock` and updates it if needed.
For the full installation, run:

```bash
uv sync --extra cuda --extra benchmark
. .venv/bin/activate
```

For the basic installation, use `uv sync` before activating the environment.

### pip

For the full installation, run the following in an activated Python 3.12 virtual environment:

```bash
python -m pip install -r requirements-gpu.txt
```

For the basic installation, use `python -m pip install -e .` instead.

## Usage Examples

The [examples](examples/) run on one GPU. Download the SO3Former-S checkpoint
for prediction from [GitHub Releases](https://github.com/jshfu/tas_paper/releases):

```bash
python scripts/download.py so3former_small
```

The script verifies the files against `data/manifest.json` and installs them
in `data/checkpoints/so3former_small/`. Each of the 60 paper checkpoints
contains the model configuration and the exponential moving average (EMA)
weights used for evaluation. To resume training, use a local training
checkpoint with optimizer state. For the MD example, also run
`python scripts/download.py so3former_les`. The initial water box is included.

### Energies and forces

`so3_mlff.model` keeps the architecture and its parameters separate.
`load_model` reconstructs the Flax model from `hyperparameters.json` and
loads the exponential moving average of the weights from `checkpoints/`.
For example, to evaluate an ethanol molecule with SO3Former-S:

```python
from ase.build import molecule
from so3_mlff.model import load_model
from so3_mlff.predict import make_batch, energy_forces

model, params = load_model("data/checkpoints/so3former_small")
atoms = molecule("CH3CH2OH")
batch = make_batch(atoms, model.cutoff)
energies, forces = energy_forces(model, params, batch)
print(energies[0], forces[:len(atoms)])
```

`make_batch` builds a neighbor graph from an ASE `Atoms` object. The last
graph and atom are padding. `energy_forces` differentiates the energy with
respect to positions, returning one energy per graph and a force vector
per atom.

[`examples/predict.py`](examples/predict.py) uses `jax.vmap` and `jax.jit`
to evaluate 1,024 distorted ethanol geometries in batches of 64. It writes
the predictions to `outputs/examples/ethanol.extxyz`.

```bash
python -m examples.predict
```

### Training a model

The [SO3-MLFF examples](https://github.com/jshfu/so3_mlff#examples) fit
SO3Former and SO3krates to analytic energies and forces, then use the
checkpoints for a bond scan and molecular dynamics. For the paper's training
recipes, follow the [dataset guides](#reproducing-the-paper-results).

### Using an ASE calculator

`MLFFCalculator` attaches a checkpoint to an ASE `Atoms` object. ASE then
handles calls from optimizers and MD integrators in the usual way.

```python
from ase.build import molecule
from ase.optimize import BFGS
from scripts.models import MLFFCalculator

atoms = molecule("CH3CH2OH")
atoms.calc = MLFFCalculator.from_checkpoint("data/checkpoints/so3former_small")
print(atoms.get_potential_energy(), atoms.get_forces())
BFGS(atoms).run(fmax=0.05, steps=50)
```

If you already loaded the model, use `MLFFCalculator(model, params)`.
The calculator selects the short- and long-range interactions from the
model. For charge- and spin-dependent models, set `atoms.info["charge"]`
and `atoms.info["multiplicity"]` (defaults: 0 and 1).

The calculator builds neighbor lists with matscipy and reuses them until
an atom moves more than half the skin distance (`skin=0.4` Å). It reserves
extra space for edges (`capacity_multiplier=1.2`) so small changes in
neighbor count do not trigger JAX recompilation.

### Molecular dynamics with ASE and JAX-MD

[`examples/md.py`](examples/md.py) runs 200 steps in a periodic box of
1,185 atoms using SO3Former-LES.

```bash
python -m examples.md ase
python -m examples.md jax-md
```

With ASE, `MLFFCalculator` supplies energies and forces to the velocity
Verlet integrator. With JAX-MD, `periodic_system` builds the energy function,
periodic coordinate update and neighbor lists. `create_nvt_fn` constructs
the thermostat and `run_md` advances the simulation.

ASE writes `outputs/examples/water.traj`. JAX-MD writes `water.h5` and a
restart file in the same directory. To continue the JAX-MD run to 1,000
steps, use `python -m examples.md jax-md --steps 1000`.

## Reproducing the paper results

You can start at any stage for which you have the inputs:

| Start with | Inputs |
|---|---|
| Training | Original datasets linked below |
| Evaluation | Checkpoints in `data/checkpoints/` and the validation or test data |
| Simulation | Checkpoints in `data/checkpoints/` and initial structures in `data/md/` |
| Trajectory analysis | Your simulations in `outputs/trajectories/` |
| [Figures and tables](#figures-and-tables) | Measurements in `results/`, included in the repository |

The examples use checkpoints from local training runs in `outputs/checkpoints/`.
To skip training, substitute `data/checkpoints/` in the same command.
For example, with the MACE + TAS checkpoint and the
OMol validation data:

```bash
python -m scripts.omol.evaluate mace_tas_l --weights data/checkpoints
```

The OMol and SPICE energy references, water box, water analysis references
and starting structures for all 39 liquids are included in Git. Verify these
files with `python scripts/verify_data.py`.

See [shared setup](scripts/benchmarks/README.md#shared-setup) for checkpoints
and initial structures. The MD scripts generate the trajectories
locally. To plot the reported observables without running MD, use the
[measurements included here](#figures-and-tables).

## OMol-4M

### Data preparation

Download the training and validation splits from
[OMol25](https://facebookresearch.github.io/fairchem/omol25/) ([download](https://huggingface.co/facebook/OMol25)) and arrange
the `.aselmdb` shards as follows:

```text
data/omol/
├── train_4M/
├── val/
├── neutral_val/
└── element_references.yaml
```

### Architectural scaling (Fig. 1b)

We provide [training configurations](scripts/omol/configs/) for eSEN,
ViSNet, MACE and SO3Former. For example, to train MACE with its native
atom-wise update and with the tensor-attention stack (TAS):

```bash
python -m scripts.omol.train mace_native
python -m scripts.omol.train mace_tas_l
```

Both models use 32 message channels and train for ten epochs.
The [TAS-L](scripts/omol/configs/mace_tas_l.json) configuration sets
`variant` to `"tas"` and `tas_size` to `"L"`. This replaces the
[native](scripts/omol/configs/mace_native.json) MACE product branch with
an atom-wise update after message aggregation, retaining the skip connection.
See `MaceTASProduct` in [scaling.py](scripts/models/scaling.py) and
`SelfInteractionBlock` in [SO3-MLFF](https://github.com/jshfu/so3_mlff/blob/9de726165afb140e2482a3df22858439cd576841/so3_mlff/nn/layer/so3former_layer.py).

| Configuration suffix | Atom-wise update | Message width |
|---|---|---|
| `native` | Original | Baseline |
| `wide` | Original | Increased |
| `tas_s` | TAS-S | Baseline |
| `tas_m` | TAS-M | Baseline |
| `tas_l` | TAS-L | Baseline |

To evaluate the trained model on the validation set and measure inference time:

```bash
python -m scripts.omol.evaluate mace_tas_l --weights outputs/checkpoints
python -m scripts.benchmarks.transfer omol_mace_tas_l --weights outputs/checkpoints
```

### SO3Former (Fig. 2, Table I)

The SO3Former models in the OMol-4M application benchmark train for
80 epochs. The configurations `small`, `medium` and `large` correspond
to SO3Former-S, M and XL. For example, to train and evaluate SO3Former-XL:

```bash
python -m scripts.omol.train large
python -m scripts.omol.evaluate large --weights outputs/checkpoints
```

The [OMol guide](scripts/omol/README.md) includes the full scaling series,
the atom-wise ablations and the comparison with MACE-OMOL-0 and eSEN.

## SO3LR

Unpack the [SO3LR dataset](https://zenodo.org/records/14779793) in
`data/so3lr/` and convert the training structures to HDF5:

```bash
python -m scripts.so3lr.prepare data/so3lr/so3lr_train.extxyz
```

### Small-to-large transfer (Fig. 1c)

We train on small molecules and evaluate force errors on fragments of
solvated Crambin. Place `gems_crambin.xyz` in `data/so3lr/test/`.
The two series in Fig. 1c are `mp_xs`, `mp_s`, `mp_m`, `mp_l` and
`tas_xs`, `tas_s`, `tas_m`, `tas_l`. For example, MP-XS and TAS-L
have the same message width:

```bash
python -m scripts.so3lr.train mp_xs
python -m scripts.so3lr.train tas_l
python -m scripts.so3lr.evaluate mp_xs --weights outputs/checkpoints
python -m scripts.so3lr.evaluate tas_l --weights outputs/checkpoints
```

### Vibrational frequencies and intermolecular energies (Fig. 1d–e)

The same checkpoints can be evaluated on [QVib](https://doi.org/10.1038/s41467-026-79241-x)
and [QUID](https://doi.org/10.1038/s41467-025-63587-9). Place `qvib_data.h5`
and `example_inputs/` in `data/qvib/` and `QUID.h5` in `data/quid/`.

```bash
python -m scripts.so3lr.molecular_tests qvib tas_l --data data/qvib --weights outputs/checkpoints
python -m scripts.so3lr.molecular_tests quid tas_l --data data/quid --weights outputs/checkpoints
```

For the original SO3LR baseline, fetch the authors' weights with
`python scripts/download.py so3lr_release`. See the [SO3LR guide](scripts/so3lr/README.md)
for the other model sizes and evaluation protocols.

## SPICE (Fig. 3a)

We use the [neutral MACE-OFF23 subset of SPICE](https://doi.org/10.17863/CAM.107498).
Unpack the training XYZ into `data/spice/` and keep the test archive in the
same directory.

```bash
python -m scripts.spice.prepare --data data/spice --xyz data/spice/train_large_neut_no_bad_clean.xyz
python -m scripts.spice.prepare_test --archive data/spice/test_large_neut_all.tar.gz --output data/spice/test
```

To train SO3Former-S, evaluate it on the seven test subsets and measure
inference time:

```bash
python -m scripts.spice.train so3former_small --seed 0
python -m scripts.spice.evaluate --checkpoint outputs/checkpoints/so3former_small
python -m scripts.benchmarks.spice --models so3former_s --checkpoints outputs/checkpoints
```

The [SPICE guide](scripts/spice/README.md) also shows how to load a
checkpoint and compute energies and forces with ASE and JAX.

## Molecular dynamics

### Liquid water (Fig. 3b–d)

The [water simulations](scripts/water/README.md) start from a periodic cell
of 395 molecules in `data/md/water/initial_coordinates.xyz`. For example,
to simulate water at 298.15 K with the SPICE model above and calculate the
density and oxygen–oxygen radial distribution:

```bash
python -m scripts.water.simulate --checkpoint outputs/checkpoints/so3former_small --temperature 298.15
python -m scripts.water.analyze --trajectory outputs/trajectories/water/so3former_small/298.15K/npt.h5
```

### Molecular liquids (Fig. 3e–f)

We use SO3Former-LES for the [39 molecular liquids](scripts/liquids/README.md).
The following example trains the model on SPICE and simulates liquid
methanol starting from the packed box in `data/md/liquids/initial/`.

```bash
python -m scripts.spice.train so3former_les
python -m scripts.liquids.simulate --checkpoint outputs/checkpoints/so3former_les --phase liquid --fluid methanol
```

The density and enthalpy of vaporization for all 39 compounds can be
calculated directly from the supplied liquid- and gas-phase samples:

```bash
python -m scripts.liquids.simulate --summarize results/liquids/samples
```

### Water transport through aquaporin (Fig. 4)

For [aquaporin](scripts/aquaporin/README.md) we use the same SO3Former-S
checkpoint as in the water example. Download the atom labels and equilibrated
OpenMM state before running the simulation.
The classical baseline also requires a separately supplied PSF. Its
[CHARMM36m parameters](scripts/aquaporin/charmm36/README.md) are included.

```bash
python scripts/download.py aqp1_initial
python -m scripts.aquaporin.simulate --method so3former_small --direction down \
    --checkpoint outputs/checkpoints/so3former_small
```

After running [both pressure directions](scripts/aquaporin/README.md),
calculate SO3Former-S permeability from the trajectories in `outputs/trajectories/aquaporin/`:

```bash
python -m scripts.aquaporin.analyze --method so3former_small
```

## Figures and tables

After [installation](#installation), render all figures and table fragments on CPU:

```bash
python reproduce.py
```

`reproduce.py` reads the measurements in `results/` and illustrations in
`assets/` and writes to `outputs/`. Figure 3 and the SI tables fetch the
[MACELES-OFF liquid reference data](https://github.com/ChengUCB/les_fit/tree/a886785caa4182a0effb95d95f0e402881adfc4d/MD_Simulations/Organic_Fluids_Simulations/Results)
on first use. To render offline, cache the file beforehand with
`python scripts/download.py maceles_liquids`. No training data, checkpoints,
MD trajectories or TeX installation are needed.

For an individual figure, pass its name, e.g. `python reproduce.py figure1`.

| Target | Contents |
|---|---|
| `figure1` | Architectural scaling, Crambin, QVib and QUID |
| `figure2` | OMol-4M application benchmark and Table I |
| `figure3` | SPICE, water and molecular liquids |
| `figure4` | Water transport through AQP1 |
| `si` | Supplementary figures and tables |

See [figure assembly](scripts/benchmarks/README.md#plotting-new-measurements)
for plotting results from your own runs.

## Tests

Run the tests from the repository root after the basic installation:

```bash
JAX_PLATFORMS=cpu python -m unittest discover -s tests -v
```

The tests use small synthetic systems and the included model configurations.
They check rotational symmetry, force and strain derivatives, training updates,
ASE neighbor lists and MD restarts. No checkpoints, datasets or GPU are required.

## Citation and license

Joshua Futterer, Johannes Maeß, J. Thorben Frank, Klaus-Robert Müller,
Wolfgang Wenzel and Stefan Chmiela. *Atom-Wise Capacity Scaling Shifts the
Accuracy–Cost Frontier for Machine Learning Force Fields* (2026).
[arXiv:2612.37931](https://arxiv.org/abs/2612.37931).

If you use any of the following models or checkpoints, please also cite
the corresponding implementation ([BibTeX](vendor/citations.bib)):

- **eSEN and ViSNet**, including their TAS variants: [MLIP](vendor/README.md#mlip),
  [Brunken et al. (2026)](https://arxiv.org/abs/2605.22698).
- **MACE**, including MACE-TAS and models converted with [MACE-JAX](vendor/README.md#mace-jax):
  Batatia et al., [MACE](https://arxiv.org/abs/2206.07697) and
  [The Design Space of E(3)-Equivariant Atom-Centered Interatomic Potentials](https://arxiv.org/abs/2205.06643).
- **SO3LR** and its [reference checkpoint](vendor/README.md#so3lr):
  [Kabylda et al. (2025)](https://doi.org/10.1021/jacs.5c09558) and
  [Frank et al. (2024)](https://doi.org/10.1038/s41467-024-50620-6).

The code is available under the [MIT license](LICENSE). See
[Third-party code](vendor/README.md) for upstream revisions, modifications
and licenses.
