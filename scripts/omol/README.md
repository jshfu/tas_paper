# OMol-4M experiments

Run the commands from the **repository root** after [installation](../../README.md#installation).

See [shared setup and figure assembly](../benchmarks/README.md) for input bundles, checkpoint paths and timing options.

## OMol-4M scaling

**Figure 1b · Data preparation.** Place the original
[OMol25](https://facebookresearch.github.io/fairchem/omol25/) ([download](https://huggingface.co/facebook/OMol25)) `.aselmdb`
shards under `data/omol/train_4M/` and `data/omol/val/`. Keep
`data/omol/element_references.yaml` beside these directories. The evaluator
selects 138,101 structures from the complete validation split with seed 0.

**Training.** The 24 [scaling recipes](../../scripts/omol/configs/) use ten epochs.
Combine a prefix and suffix with `_`, e.g. `so3former_tas_l` for SO3Former TAS-L.
The checkpoint directory adds the dataset prefix: `omol_so3former_tas_l/`.

| Architecture | Prefix | Native | Wide | TAS-S | TAS-M | TAS-L |
|---|---|---|---|---|---|---|
| eSEN-64 | `esen` | `native` | `wide` | `tas_s` | `tas_m` | `tas_l` |
| eSEN-32 | `esen32` | `native` | — | `tas_s` | `tas_m` | `tas_l` |
| ViSNet | `visnet` | `native` | `wide` | `tas_s` | `tas_m` | `tas_l` |
| MACE | `mace` | `native` | `wide` | `tas_s` | `tas_m` | `tas_l` |
| SO3Former | `so3former` | `native` | `wide` | `tas_s` | `tas_m` | `tas_l` |

If you use the eSEN or ViSNet models or checkpoints, please cite MLIP.
For MACE, please cite the MACE-JAX references.
[Citations](../../README.md#citation-and-license) · [BibTeX](../../vendor/citations.bib)

```bash
python -m scripts.omol.train so3former_tas_l
```

<details>
<summary>Train all 24 models</summary>

```bash
for m in $(cut -d, -f1 results/omol/scaling.csv | tail -n +2); do
    python -m scripts.omol.train "${m#omol_}"
done
```

</details>

**Evaluation.** The epoch-10 EMA is `omol_<model>/checkpoints/ckpt_epoch_9`
under the checkpoint root. The following commands score the full series,
time energy and forces on periodic water, and collect `outputs/results/omol/scaling.csv`.

```bash
weights=data/checkpoints
for m in $(cut -d, -f1 results/omol/scaling.csv | tail -n +2); do
    python -m scripts.omol.evaluate "${m#omol_}" --weights "$weights"
    python -m scripts.benchmarks.transfer "$m" --weights "$weights"
done
python -m scripts.omol.collect scaling
```

**Figure.** Matched-accuracy speedups interpolate on log–log axes between
measured TAS points at fixed message width. The plot requires a bracket
around the wide model's error; it does not extrapolate.

```bash
python reproduce.py figure1
python -m scripts.figures.fresh scaling
```

<details>
<summary>SI: node-wise ablation at 20 epochs</summary>

Use the same OMol data. Skip the first loop for archived weights.

```bash
models=$(python -c 'import json; print(*json.load(open("results/omol/nodewise.json"))["models"])')
for m in $models; do
    python -m scripts.omol.train "$m"
done
weights=data/checkpoints
for m in $models; do
    python -m scripts.omol.evaluate "$m" --weights "$weights"
    python -m scripts.benchmarks.transfer "omol_$m" --weights "$weights"
done
python -m scripts.omol.collect nodewise
```

Render the new `nodewise.json` using the [SI instructions](../benchmarks/README.md#supplementary-results).

</details>

## OMol application

**Figure 2 and Table I · Data preparation.** Use the [OMol shards](#omol-4m-scaling)
and add `data/omol/neutral_val/`. Fetch the MACE-OMOL-0 XL reference if missing:

```bash
python -m scripts.benchmarks.download_mace --omol
```

**Training.** Here `small`, `medium` and `large` denote SO3Former-S, M
and XL. These are separate 80-epoch models (`ckpt_epoch_79`).

```bash
for m in small medium large; do
    python -m scripts.omol.train "$m"
done
```

**Evaluation.** Total uses all 2,762,021 Val-Comp structures. The neutral
organics column uses a separate 27,697 structures. eSEN errors come from
OMol25 Table 13; the timing runs use architecture proxies.

```bash
weights=data/checkpoints
for m in small medium large; do
    python -m scripts.omol.evaluate "$m" --weights "$weights"
done
python -m scripts.omol.evaluate mace
for m in small medium large mace esen_sm_d esen_sm_cons esen_md_d; do
    root=$weights
    case "$m" in mace|esen_*) root=data/checkpoints ;; esac
    python -m scripts.benchmarks.transfer "omol_$m" --weights "$root" --energy-only
    python -m scripts.benchmarks.transfer "omol_$m" --weights "$root"
done
```

**Figure and table.** Both commands write the plot and `omol4m.tex`.

```bash
python reproduce.py figure2
python -m scripts.figures.fresh application
```
