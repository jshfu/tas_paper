"""Convert MACE-OMOL-0 XL and check neutral and charged predictions against Torch."""

from .mace import mace_batch


def convert_mace(path, *, fused_convolution=False):
    import torch
    from mace.tools.scripts_utils import extract_config_mace_model
    from mace_jax.cli.mace_jax_from_torch import convert_model
    from mace_jax.modules.wrapper_ops import CuEquivarianceConfig

    model = (
        torch.load(path, map_location="cpu", weights_only=False)
        .eval()
        .float()
        .requires_grad_(False)
    )
    radial = model.interactions[0].conv_tp_weights
    if not hasattr(radial, "hs"):
        linear = [m for m in radial.net if isinstance(m, torch.nn.Linear)]
        radial.hs = [linear[0].in_features, *(m.out_features for m in linear)]
    config = extract_config_mace_model(model)
    if "error" in config:
        raise ValueError(config["error"])
    # MACE-Torch 0.3.14 omits the charge/spin embeddings and cutoff flag
    # when extracting the constructor arguments from the OMol checkpoint.
    config["embedding_specs"] = model.embedding_specs
    config["apply_cutoff"] = model.apply_cutoff
    config["torch_model_class"] = type(model).__name__
    # Keep the e3nn feature order expected by the vendored cuEquivariance
    # linear, tensor product, and symmetric contraction adapters.
    cue = CuEquivarianceConfig(
        enabled=False, group="O3_e3nn", layout="mul_ir", conv_fusion=fused_convolution
    )
    graphdef, state, _ = convert_model(model, config, cueq_config=cue)
    # Recover the final scalar basis using the checkpoint's stored CG tensors,
    # rather than assuming its basis matches a freshly constructed Torch model.
    repair_mace_scalar_contraction(model, graphdef, state)
    graphdef, state = restore_mace_readout_biases(model, graphdef, state)
    return model, graphdef, state


def restore_mace_readout_biases(model, graphdef, state):
    import jax.numpy as jnp
    from flax import nnx

    class SingleHeadReadout(nnx.Module):
        def __init__(self, readout, source):
            self.readout = readout
            self.mid_bias = nnx.Param(
                jnp.asarray(source.linear_mid.bias.detach().numpy())
            )
            self.out_bias = nnx.Param(
                jnp.asarray(source.linear_2.bias.detach().numpy())
            )

        def __call__(self, features, heads):
            r = self.readout
            x = r.non_linearity_1(r.linear_1(features))
            x = r.non_linearity_2(r.linear_mid(x) + self.mid_bias[...])
            return r.linear_2(x) + self.out_bias[...]

    converted = nnx.merge(graphdef, state)
    if len(model.heads) != 1 or len(model.readouts) != 1:
        raise ValueError("Expected the single-head MACE-OMOL-0 XL readout")
    converted.readouts[0] = SingleHeadReadout(converted.readouts[0], model.readouts[0])
    return nnx.split(converted)


def repair_mace_scalar_contraction(model, graphdef, state):
    import jax.numpy as jnp
    import numpy as np
    import torch
    from flax import nnx

    last = len(model.products) - 1
    source = model.products[last].symmetric_contractions
    target = nnx.merge(graphdef, state).products[last].symmetric_contractions
    weight = state["products"][last]["symmetric_contractions"]["weight"]
    elements, basis_size, channels = weight.shape
    if elements != 1 or basis_size != 5 or target.feature_dim != 16:
        raise ValueError("Expected the MACE-OMOL-0 XL final scalar contraction")
    probes = np.random.default_rng(0).standard_normal(
        (48, 1, target.feature_dim), dtype=np.float32
    )
    x = np.repeat(probes, channels, axis=1)
    attrs = np.ones((len(x), 1), dtype=np.float32)
    with torch.no_grad():
        expected = source(torch.from_numpy(x), torch.from_numpy(attrs)).numpy()
    cols = []
    for i in range(basis_size):
        basis = np.zeros(weight.shape, dtype=np.float32)
        basis[0, i, :] = 1
        target.weight.set_value(jnp.asarray(basis))
        cols.append(np.asarray(target(jnp.asarray(x), jnp.asarray(attrs)))[:, 0])
    design = np.stack(cols, axis=1).astype(np.float64)
    coefficients, _, rank, _ = np.linalg.lstsq(design[:32], expected[:32], rcond=None)
    if rank != basis_size:
        raise ValueError("The final scalar contraction basis probes are rank-deficient")
    np.testing.assert_allclose(
        design[32:] @ coefficients, expected[32:], rtol=1e-5, atol=3e-6
    )
    weight.set_value(jnp.asarray(coefficients[None], dtype=weight.dtype))


def mace_apply(graphdef, state):
    def apply(batch):
        result, _ = graphdef.apply(state)(
            batch, compute_force=True, compute_stress=False, compute_node_feats=False
        )
        return result["energy"], result["interaction_energy"], result["forces"]

    return apply


def verify_mace(torch_model, apply, atoms):
    import jax
    import numpy as np

    torch_batch, jax_batch = mace_batch(torch_model, atoms)
    torch_result = torch_model(
        torch_batch.to_dict(), training=False, compute_force=True, compute_stress=False
    )
    e, interaction_e, f = jax.jit(apply)(jax_batch)
    np.testing.assert_allclose(
        np.asarray(e), torch_result["energy"].detach().numpy(), rtol=0, atol=1e-2
    )
    np.testing.assert_allclose(
        np.asarray(interaction_e),
        torch_result["interaction_energy"].detach().numpy(),
        rtol=3e-4,
        atol=3e-3,
    )
    np.testing.assert_allclose(
        np.asarray(f), torch_result["forces"].detach().numpy(), rtol=2e-3, atol=2e-3
    )


def verify_mace_cases(torch_model, apply):
    from ase.build import molecule

    neutral = molecule("H2O")
    verify_mace(torch_model, apply, neutral)
    charged = neutral.copy()
    charged.info.update(charge=1, spin=2)
    charged.positions[1, 0] += 0.17
    verify_mace(torch_model, apply, charged)
