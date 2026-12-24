# Liquid and gas simulations

Run the commands from the **repository root** after [installation](../../README.md#installation).

See [shared setup and figure assembly](../benchmarks/README.md) for input bundles, checkpoint paths and timing options.

## Molecular liquids

**Figure 3e–f · Data preparation.** Use the packed boxes and isolated molecules
in `data/md/liquids/initial/` and the [SPICE](../spice/README.md#spice-accuracy-and-speed) LES
checkpoint. To recompute the observables on CPU, start with the supplied samples.

**Simulation.** Optimize and simulate both phases for the 39 compounds:

```bash
python -m scripts.liquids.simulate --checkpoint data/checkpoints/so3former_les --phase both
```

**Analysis.** For a new run, substitute `outputs/trajectories/liquids` for
`results/liquids/samples`. The summary averages gas seeds 101–103 and uses
the separate chair control for morpholine.

```bash
python -m scripts.liquids.simulate --summarize results/liquids/samples
```

**Figure.** The new panels read `outputs/results/liquids/so3former_les.csv`.
To include the preceding two experiments, use `fresh spice water liquids`.

```bash
python reproduce.py figure3
python -m scripts.figures.fresh liquids
```
