# Transfer and molecular properties

Run the commands from the **repository root** after [installation](../../README.md#installation).

See [shared setup and figure assembly](../benchmarks/README.md) for input bundles, checkpoint paths and timing options.

## SO3LR transfer

**Figure 1c · Data preparation.** Unpack the [SO3LR data](https://zenodo.org/records/14779793)
into `data/so3lr/`. Place the GeMS test file at `data/so3lr/test/gems_crambin.xyz`.
For training, convert the XYZ to `so3lr_train_fixed.h5`:

```bash
python -m scripts.so3lr.prepare data/so3lr/so3lr_train.extxyz
```

**Training.** The [recipes](configs/) use the sizes in Figure 1c.
For example, `tas_s` writes the checkpoint directory `so3lr_tas_s/`.

| Scaling | XS | S | M | L |
|---|---|---|---|---|
| Message passing | `mp_xs` | `mp_s` | `mp_m` | `mp_l` |
| Atom-wise | `tas_xs` | `tas_s` | `tas_m` | `tas_l` |

The loop also trains `tas_half_rank`, a separate ablation outside the plotted series.
The original SO3LR model is a pretrained reference. If you use its code or
checkpoint, please cite [Kabylda et al. and Frank et al.](../../README.md#citation-and-license)
([BibTeX](../../vendor/citations.bib)).

```bash
for config in scripts/so3lr/configs/*.json; do
    python -m scripts.so3lr.train "$(basename "$config" .json)"
done
```

**Evaluation.** Pool force components over 5,624 Crambin structures using
the 40-epoch EMA (`so3lr_<model>/checkpoints/ckpt_epoch_39`). The reference
uses the [original SO3LR weights](https://github.com/general-molecular-simulations/so3lr/tree/71f929f4a30926b8babc5458da1f980f86636470/so3lr/models/so3lr).
The downloader verifies `params.pkl` and stores it in `data/checkpoints/so3lr_release/`.

```bash
python scripts/download.py so3lr_release
weights=data/checkpoints
for config in scripts/so3lr/configs/*.json; do
    m=$(basename "$config" .json)
    python -m scripts.so3lr.evaluate "$m" --weights "$weights"
    python -m scripts.benchmarks.transfer "so3lr_$m" --weights "$weights"
done
python -m scripts.so3lr.evaluate release
python -m scripts.benchmarks.transfer so3lr_release
```

**Figure.** The new panel reads `outputs/so3lr/evaluation/` and
`outputs/benchmarks/transfer/`.

```bash
python reproduce.py figure1
python -m scripts.figures.fresh transfer
```

## QVib and QUID

**Figure 1d–e · Data preparation.** Put [QVib](https://doi.org/10.1038/s41467-026-79241-x)
`qvib_data.h5` and its `example_inputs/conformers/` tree under `data/qvib/`.
Put [QUID](https://doi.org/10.1038/s41467-025-63587-9) `QUID.h5` under `data/quid/`.

**Training.** Reuse `tas_l` and `mp_l` from [SO3LR transfer](#so3lr-transfer).

**Evaluation.** Compare frequencies for 1,366 conformers and interaction
energies for 42 equilibrium dimers. The SO3LR baseline uses QVib's supplied
frequencies and the released weights for QUID.

```bash
python scripts/download.py so3lr_release
weights=data/checkpoints
for test in qvib quid; do
    for m in tas_l mp_l; do
        python -m scripts.so3lr.molecular_tests "$test" "$m" --data "data/$test" --weights "$weights"
    done
    python -m scripts.so3lr.molecular_tests "$test" so3lr --data "data/$test"
done
```

**Figure.** The two panels read `outputs/so3lr/molecular/{qvib,quid}/`.

```bash
python reproduce.py figure1
python -m scripts.figures.fresh molecular
```
