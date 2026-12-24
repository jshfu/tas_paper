# Third-party code

The directories below contain selected files from the indicated revisions.
The [project environment](../pyproject.toml) supplies their dependencies.
[`scripts/models/scaling.py`](../scripts/models/scaling.py) adapts the shared
[SO3-MLFF TAS layers](https://github.com/jshfu/so3_mlff/blob/9de726165afb140e2482a3df22858439cd576841/so3_mlff/nn/layer/so3former_layer.py)
to MACE, eSEN and ViSNet.

For models and checkpoints based on these libraries, please use the
[references listed by implementation](../README.md#citation-and-license).
The [BibTeX entries](citations.bib) come from the upstream READMEs at the revisions below.

## MACE-JAX

[ACEsuit/mace-jax, `fe19806`](https://github.com/ACEsuit/mace-jax/tree/fe19806ad8077a90975eeb83fdd777a9513e9f0c)
· [MIT license](mace-jax/MIT.md)

- `modules/models.py` and `tools/model_builder.py` accept a product factory
  so that TAS can replace the product block. `modules/blocks.py` adds the
  species-independent linear residual path used in the scaling experiments.
- `adapters/e3nn/nn/_gate.py` preserves separate gate terms for the OMol
  model. `modules/embeddings.py` bounds categorical indices, and the model
  masks charge and spin embeddings on padded nodes.
- The Torch converter retains the functions used for checkpoint conversion.
  The standalone CLI and model downloader are omitted.

## MLIP

[instadeepai/mlip, `0687d03`](https://github.com/instadeepai/mlip/tree/0687d03ecd354737a9867f22d3706deebf56bfb2)
· [Apache License 2.0](mlip/LICENSE)

The package under `src/mlip` is installed here from `mlip/mlip`. Dataset
construction and unrelated architectures are omitted.

- eSEN and ViSNet accept a node-wise update factory for TAS, spin
  multiplicity embeddings and optional fused GPU message reductions.
- ViSNet uses a scaled norm to stabilize differentiation of the force loss.
- eSEN selects coefficients from the full Wigner basis when the maximum
  order is smaller than the maximum degree. Its optional system embedding
  and direct-force head support the OMol benchmarks.

## SO3LR

[general-molecular-simulations/so3lr, `a551e62`](https://github.com/general-molecular-simulations/so3lr/tree/a551e621d19ff80dced554665747be9affce6d6c)
· [MIT license](so3lr/LICENSE)

The sparse inference modules and reference arrays match the upstream
`so3lr/mlff` files. Only `so3lr/__init__.py`, `so3lr/mlff/__init__.py` and
`so3lr/mlff/utils/__init__.py` have reduced imports. The adapter for the
original weights is in [`scripts/models/so3lr_release.py`](../scripts/models/so3lr_release.py).
The weights are downloaded from the authors' repository, separately from the code.

## JAX-MD

The environment installs [kabylda/jax-md, `c7c4f58`](https://github.com/kabylda/jax-md/tree/c7c4f58db4f11a53bfe38bac50bead87ddb5d303)
directly from Git. This revision supports the neighbor-list cell sizing and
initial momenta used in the simulations. [`create_nvt_fn`](https://github.com/jshfu/so3_mlff/blob/9de726165afb140e2482a3df22858439cd576841/so3_mlff/inference/jax_md.py)
adds the AQP1 driving force to the conservative forces before passing them
to the thermostat.
