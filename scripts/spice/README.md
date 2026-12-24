# Neutral SPICE experiments

Run the commands from the **repository root** after [installation](../../README.md#installation).
For optional training logs with `--wandb`, install `wandb` separately.

See [shared setup and figure assembly](../benchmarks/README.md) for input bundles, checkpoint paths and timing options.

## SPICE accuracy and speed

**Figure 3a · Data preparation.** Download the neutral
[MACE-OFF23 subset of SPICE](https://doi.org/10.17863/CAM.107498).
Unpack the training XYZ and retain the test archive. Training uses 951,005
structures; the 5% monitoring sample is separate from the seven test subsets.

```bash
python -m scripts.spice.prepare --data data/spice --xyz data/spice/train_large_neut_no_bad_clean.xyz
python -m scripts.spice.prepare_test --archive data/spice/test_large_neut_all.tar.gz --output data/spice/test
```

**Training.** Run five Small seeds and the remaining [recipes](../../scripts/spice/configs/).
Seed 0 is stored as `so3former_small`, without a suffix.

```bash
for seed in 0 1 2 3 4; do
    python -m scripts.spice.train so3former_small --seed "$seed"
done
for m in so3former_medium so3former_large so3former_les so3krates; do
    python -m scripts.spice.train "$m"
done
```

**Evaluation.** Score each checkpoint, then time all eleven architectures.
For newly trained models, download the comparison weights into the same
checkpoint root. The plot weights the seven subset MAEs equally.

```bash
weights=data/checkpoints
for m in so3former_small so3former_small_seed{1..4} so3former_medium so3former_large so3former_les so3krates; do
    python -m scripts.spice.evaluate --checkpoint "$weights/$m"
done
python -m scripts.benchmarks.download_mace --checkpoints "$weights"
python -m scripts.benchmarks.spice --checkpoints "$weights"
```

**Figure.** The new panel reads `outputs/spice/scores/` and
`outputs/spice/benchmarks/inference.json`. Run `python -m scripts.spice.supplement`
to collect the subset tables for the SI.

```bash
python reproduce.py figure3
python -m scripts.figures.fresh spice
```

## Inspect a SPICE checkpoint

With the release weights installed, predict a water molecule with the
neutral SPICE Medium model. `make_batch` appends a padding graph and atom;
select the first energy and the physical force rows.

```python
from ase.build import molecule
from scripts.models import load_model
from so3_mlff.predict import make_batch, energy_forces

model, params = load_model("data/checkpoints/so3former_medium")
atoms = molecule("H2O")
batch = make_batch(atoms, model.cutoff)
energy, forces = energy_forces(model, params, batch)
print(energy[0], forces[:len(atoms)])
```

`load_model` reads the architecture from `hyperparameters.json` and the
EMA variables from Orbax. Pass `use_ema_params=False` for the current
optimizer parameters. Use splines only with fixed weights. See [liquid water](../water/README.md#liquid-water)
for MD and [aquaporin](../aquaporin/README.md#aquaporin) for a protein system.
