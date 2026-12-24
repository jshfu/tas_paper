#!/usr/bin/env python
"""Convert a pre-trained Torch MACE foundation model to MACE-JAX parameters."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from mace_jax.modules.wrapper_ops import CuEquivarianceConfig

warnings.filterwarnings(
    'ignore',
    message='Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected.*',
    category=UserWarning,
)

from flax import nnx

from mace_jax.nnx_utils import state_to_serializable_dict

from mace_jax.tools.import_from_torch import import_from_torch
from mace_jax.tools.model_builder import (
    _as_irreps,
    _build_jax_model,
    _prepare_template_data,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch


def _maybe_update_hidden_irreps_from_torch(
    torch_model: torch.nn.Module, config: dict[str, Any]
) -> None:
    try:
        num_interactions = int(config.get('num_interactions', 0))
    except Exception:
        return
    if num_interactions != 1:
        return

    if 'hidden_irreps' not in config:
        return

    torch_hidden = None
    try:
        products = getattr(torch_model, 'products', None)
        if products:
            linear = getattr(products[0], 'linear', None)
            if linear is not None:
                torch_hidden = getattr(linear, 'irreps_out', None)
        if torch_hidden is None:
            torch_hidden = getattr(torch_model, 'hidden_irreps', None)
    except Exception:
        torch_hidden = None

    if torch_hidden is None:
        return

    try:
        torch_irreps = _as_irreps(torch_hidden)
        config_irreps = _as_irreps(config['hidden_irreps'])
    except Exception:
        return

    # Torch started collapsing single-interaction hidden irreps in
    # mace commit f599b0e ("fix the 1 layer model cueq"); switch to legacy
    # mode when the Torch model still carries multiple irreps.
    collapse_hidden = len(torch_irreps) <= 1
    config['collapse_hidden_irreps'] = collapse_hidden

    if torch_irreps != config_irreps:
        config['hidden_irreps'] = str(torch_irreps)


def convert_model(
    torch_model,
    config: dict[str, Any],
    *,
    cueq_config: CuEquivarianceConfig | None = None,
):
    _maybe_update_hidden_irreps_from_torch(torch_model, config)

    try:
        jax_model = _build_jax_model(
            config,
            cueq_config=cueq_config,
            rngs=nnx.Rngs(0),
        )
    except TypeError as exc:
        if 'cueq_config' in str(exc):
            jax_model = _build_jax_model(
                config,
                rngs=nnx.Rngs(0),
            )
        else:
            raise
    template_data = _prepare_template_data(config)
    graphdef, state = nnx.split(jax_model)
    import_from_torch(jax_model, torch_model, state)
    variables = state_to_serializable_dict(state)
    consts_loaded = None
    if isinstance(variables, dict) or hasattr(variables, 'get'):
        consts_loaded = variables.get('_normalize2mom_consts_var')
    if consts_loaded:
        config['normalize2mom_consts'] = {
            key: float(np.asarray(val)) for key, val in consts_loaded.items()
        }
    return graphdef, state, template_data
