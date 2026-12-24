# Bulk water campaign

Run the commands from the **repository root** after [installation](../../README.md#installation).

See [shared setup and figure assembly](../benchmarks/README.md) for input bundles, checkpoint paths and timing options.

## Liquid water

**Figure 3b–d · Data preparation.** Use `data/md/water/initial_coordinates.xyz`
(395 water molecules, 1,185 atoms) and the [SPICE](../spice/README.md#spice-accuracy-and-speed)
Small, Medium and LES checkpoints. `--repeat 2` selects a larger box.

**Simulation.** Run five temperatures for each of seven checkpoints.

<details>
<summary>Run all 35 NVT/NPT simulations</summary>

```bash
weights=data/checkpoints
for m in so3former_small so3former_small_seed{1..4} so3former_medium so3former_les; do
    for T in 273.15 277.15 298.15 313.15 333.15; do
        python -m scripts.water.simulate --checkpoint "$weights/$m" --temperature "$T"
    done
done
```

</details>

**Analysis.** Analyze the five NPT trajectories for each model. The analyzer
maps `so3former_small` to seed 0.

```bash
for m in so3former_small so3former_small_seed{1..4} so3former_medium so3former_les; do
    python -m scripts.water.analyze --campaign "outputs/trajectories/water/$m"
done
```

**Figure.** Density, diffusion and oxygen–oxygen radial distributions come
from `outputs/results/water/`.

```bash
python reproduce.py figure3
python -m scripts.figures.fresh water
```
