# AQP1 transport and ensemble analysis

Run the commands from the **repository root** after [installation](../../README.md#installation).

See [shared setup and figure assembly](../benchmarks/README.md) for input bundles, checkpoint paths and timing options.

## Aquaporin

**Figure 4 · Data preparation.** Run `python scripts/download.py aqp1_initial`
to download and verify the two starting files:
`atoms.npz` and `equilibrated_state.xml` under `data/md/aquaporin/initial/`.
The NPZ stores atomic numbers (`numbers`), atom and residue names (`names`,
`resnames`), residue numbers (`resids`) and unique residue indices
(`resindices`) in trajectory order. The OpenMM state supplies positions,
velocities and the periodic box. Neither MLFF dynamics nor analysis needs a PSF.
The learned potential is the seed-0
[SPICE](../spice/README.md#spice-accuracy-and-speed) Small checkpoint.

We prepared the system from [PDB 1J4N](https://www.rcsb.org/structure/1J4N)
with [CHARMM-GUI Membrane Builder](https://www.charmm-gui.org/?doc=input/membrane).
The [CHARMM36m parameters and POPE torsion](charmm36/README.md) are included
in the repository. Verify them with `python scripts/verify_data.py --scope charmm`.

**SO3Former-S simulation and analysis.**

```bash
python scripts/download.py so3former_small
for direction in up down; do
    python -m scripts.aquaporin.simulate --method so3former_small --direction "$direction"
done
python -m scripts.aquaporin.analyze --method so3former_small
```

**Classical baseline.** Running CHARMM36m also requires the original
system-specific PSF, which is not distributed. The script checks its SHA-256
against the exact topology used for equilibration. If you have this file:

```bash
for direction in up down; do
    python -m scripts.aquaporin.simulate --method charmm36m --direction "$direction" \
        --psf /path/to/step5_input.psf
done
```

**Combined analysis.** Analyze all four runs under
`outputs/trajectories/aquaporin/`. The command writes transport summaries
and water tracks to `outputs/results/aquaporin/`.

```bash
python -m scripts.aquaporin.analyze
```

**Figure.**

```bash
python reproduce.py figure4
python reproduce.py figure4 --results outputs/results --output outputs/fresh
```

<details>
<summary>SI: five-seed force disagreement and calibration</summary>

Use the downward SO3Former-S trajectory generated above, all five Small checkpoints, the
prepared SPICE database and the seven test subsets.

```bash
for seed in 0 1 2 3 4; do
    python -m scripts.aquaporin.eval_ensemble --seed "$seed" \
        --trajectory outputs/trajectories/aquaporin/so3former_small/down/nvt.h5
done
python -m scripts.aquaporin.analyze_ensemble
python -m scripts.aquaporin.count_groups --output outputs/results/aquaporin/groups.json
python - <<'PY'
from pathlib import Path
from shutil import copyfile
from scripts.aquaporin.spatial_ensemble import collect

ensemble = Path("outputs/md/aquaporin/ensemble")
out = Path("outputs/results/aquaporin")
for name in ("calibration.json", "heavy_atoms.npz"):
    copyfile(ensemble / name, out / name)
trajectory = Path("outputs/trajectories/aquaporin/so3former_small/down/nvt.h5")
collect(Path("data/md/aquaporin"), ensemble, out / "groups.json", out, trajectory=trajectory)
PY
```

</details>
