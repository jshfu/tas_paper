# Inference benchmarks and figure assembly

Run the commands from the **repository root** after [installation](../../README.md#installation).

## Shared setup

Start at **Data preparation** to train from scratch, **Evaluation** with
prepared test data and pretrained weights, or **Figure** with the published
measurements. For MD, start at **Analysis** if you have the trajectories.

**Inputs.** Download [checkpoints](../../README.md#usage-examples) into
`data/checkpoints/` with `python scripts/download.py NAME`. The inference benchmarks use
`data/md/water/initial_coordinates.xyz`. See the [main README](../../README.md)
for the training datasets.

The downloader verifies each checkpoint against [the manifest](../../data/manifest.json).
Generate trajectories with the [water](../water/README.md),
[liquids](../liquids/README.md) or [AQP1](../aquaporin/README.md) scripts.

**Environment.** Use Bash from the repository root. For training, GPU evaluation,
timing and MD, activate the [full installation](../../README.md#installation)
created with pip or uv.

```bash
export CUDA_VISIBLE_DEVICES=0
set -e
```

Model names are JSON filenames without `.json` in `scripts/<task>/configs/`.
Repeat a training command to resume. Examples read `data/checkpoints/` by
default in the detailed guides. To evaluate your own runs, change `weights` to
`outputs/checkpoints` after training. Keep the original data and published
measurements intact. Use a clean `outputs/` when switching between runs.

## Timing a model

The [benchmark](inference.py) builds a periodic water graph before timing,
compiles and warms up the prediction, then measures ten samples of five
evaluations by default. Compare `median_us_per_atom` on the same GPU.
Graph construction and compilation are excluded.

```bash
# OMol scaling: energy and forces on 9,480 atoms
python -m scripts.benchmarks.transfer omol_mace_tas_l --weights outputs/checkpoints

# OMol application: energy alone (9,480 atoms), then energy and forces (7,110)
python -m scripts.benchmarks.transfer omol_large --energy-only
python -m scripts.benchmarks.transfer omol_large

# SPICE: time one model, or omit --models for the full comparison
python -m scripts.benchmarks.spice --models so3former_s
```

`transfer` writes one JSON file per model in `outputs/benchmarks/transfer/`,
with energy-only results in `energy/`. Direct-force eSEN proxies use the
checkpoint neighbor limit; the conservative proxy uses the full cutoff graph.
`spice` launches a separate process per model and writes a single report to
`outputs/spice/benchmarks/inference.json`. Run the full comparison before
collecting Figure 3a. See the [SPICE guide](../spice/README.md) for the
comparison weights.

## Plotting new measurements

Each task guide shows the published render first. The second command
uses new measurements for the named topics and published values for the other
panels, writing to `outputs/fresh/figures/`. Combine topics in one call to keep
all your changes, e.g. `python -m scripts.figures.fresh scaling transfer molecular`.
Use the same GPU for all timings in a comparison. Figure 1c checks for the
paper's NVIDIA H200 NVL. For transfer, application or SPICE, skip timing and
add `--published-times` to reuse the paper's timings with new errors.

## Supplementary results

```bash
python reproduce.py si
```

`--results` expects a complete measurement tree for the selected target.
To update the SI with newly collected files, start with a clean copy of
the published measurements, then overlay the outputs you want to compare.
For example, after the node-wise ablation:

```bash
mkdir -p outputs/review
cp -R results outputs/review/
cp outputs/results/omol/nodewise.json outputs/review/results/omol/
python reproduce.py si --results outputs/review/results --output outputs/review/rendered
```

For all new SPICE and water measurements together, run
`python -m scripts.spice.collect` after scoring, timing and campaign analysis.
Copy `outputs/results/spice/` and any other recomputed topic files into the
corresponding review directories. See [the renderer](../../reproduce.py) for the
inputs to each SI figure and table.
