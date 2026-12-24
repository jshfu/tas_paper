"""OMol width controls and TAS branches for MLIP and MACE."""

from functools import cache, partial

import e3nn_jax as e3nn
import e3x
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from so3_mlff.model.registry import register_model
from so3_mlff.nn.layer.so3former_layer import EquivariantLayerNorm, SelfInteractionBlock
from so3_mlff.utils.mask import safe_scale


@cache
def basis_change(l_max):
    """Orthogonal change from e3nn harmonics to the m-ordered e3x basis."""
    with jax.ensure_compile_time_eval(), jax.default_matmul_precision("highest"):
        vectors = np.random.default_rng(4863).normal(size=(128, 3))
        vectors = jnp.asarray(vectors / np.linalg.norm(vectors, axis=1, keepdims=True), jnp.float32)
        source = np.asarray(
            e3x.so3.spherical_harmonics(
                vectors, max_degree=l_max, cartesian_order=False, r_is_normalized=True
            )
        )
        irreps = e3nn.Irreps([(1, (l, (-1) ** l)) for l in range(l_max + 1)])
        target = np.asarray(
            e3nn.spherical_harmonics(irreps, vectors, normalize=True, normalization="norm").array
        )
        matrix = np.zeros(((l_max + 1) ** 2,) * 2, np.float32)
        for l in range(l_max + 1):
            s = slice(l * l, (l + 1) ** 2)
            matrix[s, s] = np.linalg.lstsq(source[:, s], target[:, s], rcond=None)[0]
        np.testing.assert_allclose(source @ matrix, target, atol=2e-6)
        return matrix[1:, 1:]


class TASBranch(nn.Module):
    l_max: int = 2
    scalar_only: bool = False
    natural: bool = True
    tas_size: str | None = None

    @nn.compact
    def __call__(self, x, vectors, node_mask):
        degrees = tuple(range(1, self.l_max + 1))
        widths = (x.shape[-1],) * self.l_max
        # Archived hyperparameters predate the figure labels. In particular,
        # lowercase "s" in those files is the medium model, not TAS-S.
        size = {None: "L", "xs": "S", "s": "M"}.get(self.tas_size, self.tas_size)
        tp, conditioning, rank, block = {
            "L": (64, 256, 16, x.shape[-1] // 4),
            "xxs": (8, 16, 4, 4),
            "S": (16, 32, 4, 4),
            "M": (32, 128, 8, 8),
        }[size]
        ranks = (rank,) * self.l_max
        basis = jnp.asarray(basis_change(self.l_max), vectors.dtype)
        ev = jnp.einsum("ab,nbc->nac", basis, vectors)
        ev = [ev[:, l * l - 1 : (l + 1) ** 2 - 1] for l in degrees]
        x, ev = EquivariantLayerNorm(name="pre_norm")(x, ev)
        _, x, ev = SelfInteractionBlock(
            degrees=degrees,
            degree_dimensions_out=None if self.scalar_only else widths,
            eq_low_rank_dimensions=ranks,
            eq_low_rank_dimensions_out=ranks,
            iv_low_rank_dimension=rank,
            iv_low_rank_dimension_out=block,
            interaction_dimension=conditioning,
            tp_hidden_channels=tp,
            post_tp_hidden_channels=tp,
            tp_channel_mix_before_gate=True,
            post_tp_channel_mix_before_gate=True,
            iv_dynamic_interaction_mode="block_diagonal",
            eq_dynamic_interaction_mode="low_rank",
            separate_mlps=False,
            natural=self.natural,
        )(x, ev)
        x, ev = EquivariantLayerNorm(name="post_norm")(x, ev)
        if ev is not None:
            ev = jnp.einsum("ba,nbc->nac", basis, jnp.concatenate(ev, axis=1))
            ev = safe_scale(ev, node_mask[:, None, None])
        return safe_scale(x, node_mask[:, None]), ev


@register_model
def init_mlip_scaling(*, cutoff, architecture, variant, fused=False, unrestricted_tas=False,
                      esen_num_channels=None, tas_size=None):
    from mlip.data.dataset_info import DatasetInfo
    from mlip.models.esen.config import EsenConfig
    from mlip.models.esen.network import Esen
    from mlip.models.visnet.config import VisnetConfig
    from mlip.models.visnet.network import Visnet

    from scripts.models.esen import MlipEnergyWrapper

    info = DatasetInfo(
        atomic_energies_map={i: 0.0 for i in range(108)},
        graph_cutoff_angstrom=cutoff,
        avg_num_neighbors=1.0,
        avg_r_min_angstrom=None,
        spin_multiplicity_set=set(range(1, 13)),
        total_charge_set=set(range(-10, 11)),
    )
    width = {"esen": 128, "visnet": 256}[architecture] if variant == "wide" else 64
    if esen_num_channels is not None:
        if architecture != "esen" or esen_num_channels < 1:
            raise ValueError("A channel override requires eSEN and a positive width")
        width = esen_num_channels
    common = {
        "l_max": 2,
        "num_species": 108,
        "num_rbf": 32,
        "use_total_charge_embedding": True,
        "use_spin_embedding": True,
    }
    factory = partial(TASBranch, natural=False) if unrestricted_tas else TASBranch
    if tas_size is not None:
        factory = partial(factory, tas_size=tas_size)
    options = {
        "dataset_info": info,
        "nodewise_factory": factory if variant == "tas" else None,
        "fused_message_reduction": fused,
    }
    if architecture == "esen":
        cfg = EsenConfig(
            **common,
            num_layers=2,
            m_max=2,
            sphere_channels=width,
            hidden_channels=width,
            edge_channels=width,
            radial_basis="gauss",
        )
        net = Esen(config=cfg, nodewise_uses_native_prenorm=variant != "tas", **options)
    elif architecture == "visnet":
        cfg = VisnetConfig(**common, num_layers=3, num_channels=width, num_heads=8)
        net = Visnet(config=cfg, **options)
    else:
        raise ValueError(architecture)
    return MlipEnergyWrapper(model=net, cutoff=cutoff)


class MaceTASProduct(nnx.Module):
    """Replace the product branch, retaining MACE's projected skip."""

    def __init__(self, *, node_feats_irreps, target_irreps, use_sc, cueq_config, rngs, tas_size=None, **kwargs):
        terms = list(node_feats_irreps)
        channels, _ = terms[0]
        self.use_sc = use_sc
        self.ir_mul = cueq_config is not None and cueq_config.layout_str == "ir_mul"
        self.l_max = len(terms) - 1
        branch = TASBranch(l_max=self.l_max, scalar_only=len(target_irreps) == 1, tas_size=tas_size)
        self.branch = nnx.bridge.ToNNX(branch, rngs=rngs).lazy_init(
            jnp.zeros((2, channels)),
            jnp.zeros((2, (self.l_max + 1) ** 2 - 1, channels)),
            jnp.ones(2, bool),
        )
        self.branch.to_nnx__rngs = None

    def __call__(self, node_feats, sc, node_attrs, node_attrs_index=None):
        packed = node_feats if self.ir_mul else node_feats.swapaxes(1, 2)
        x, ev = self.branch(packed[:, 0], packed[:, 1:], jnp.any(node_attrs != 0, axis=-1))
        parts = [x]
        if ev is not None:
            for l in range(1, self.l_max + 1):
                block = ev[:, l * l - 1 : (l + 1) ** 2 - 1]
                if not self.ir_mul:
                    block = block.swapaxes(1, 2)
                parts.append(block.reshape(block.shape[0], -1))
        update = jnp.concatenate(parts, axis=-1)
        return update + sc if self.use_sc and sc is not None else update


def init_mace_scaling(*, cutoff, variant, channels, fused=False, tas_size=None):
    # Initialize the device and its CUDA libraries before loading the MACE adapters.
    jax.devices()
    from mace_jax.modules.wrapper_ops import CuEquivarianceConfig
    from mace_jax.nnx_utils import state_to_pure_dict
    from mace_jax.tools import model_builder

    from scripts.models.mace import LoadedMaceJaxModel

    skip = "RealAgnosticLinearResidualInteractionBlock"

    def categorical(size, offset):
        return {"type": "categorical", "per": "graph", "emb_dim": 32, "num_classes": size, "offset": offset}

    config = {
        "r_max": cutoff,
        "num_bessel": 8,
        "num_polynomial_cutoff": 5,
        "max_ell": 3,
        "interaction_cls": skip,
        "interaction_cls_first": skip,
        "num_interactions": 2,
        "hidden_irreps": " + ".join(f"{channels}x{ir}" for ir in ("0e", "1o", "2e", "3o")),
        "MLP_irreps": "16x0e",
        "atomic_numbers": list(range(1, 109)),
        "atomic_energies": [0.0] * 108,
        "avg_num_neighbors": 1.0,
        "correlation": 3,
        "radial_type": "bessel",
        "pair_repulsion": False,
        "gate": "silu",
        "embedding_specs": {"total_charge": categorical(21, 10), "total_spin": categorical(12, -1)},
    }
    cue = CuEquivarianceConfig(enabled=True, optimize_all=True, conv_fusion=fused)

    product = partial(MaceTASProduct, tas_size=tas_size) if tas_size else MaceTASProduct

    def build(seed):
        module = model_builder._build_jax_model(
            config,
            cueq_config=cue,
            rngs=nnx.Rngs(seed),
            product_factory=product if variant == "tas" else None,
        )
        return nnx.split(module, nnx.Param, ...)

    def merge(base, updates):
        # Untemplated Orbax restores stringify NNX list indices.
        result = base.copy()
        for key, value in updates.items():
            if isinstance(key, str) and key.isdecimal():
                key = int(key)
            result[key] = merge(base.get(key, {}), value) if isinstance(value, dict) else value
        return result

    graph, _, fixed = build(0)
    constants = state_to_pure_dict(fixed)

    class TrainableMace(LoadedMaceJaxModel):
        def init(self, rng, batch):
            return state_to_pure_dict(build(rng)[1])

        def apply(self, params, batch, **kwargs):
            return super().apply(merge(constants, params), batch)

    return TrainableMace(graph, config), {
        "init_function": "init_mace_scaling",
        "args": dict(cutoff=cutoff, variant=variant, channels=channels, fused=fused,
                  **({"tas_size": tas_size} if tas_size else {})),
    }
