"""Load MACE-OFF23 and MACELES-OFF weights into MACE-JAX for inference."""

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
from mace_jax.nnx_utils import state_to_pure_dict

from so3_mlff.predict import make_batch


def _edge_vectors(batch: dict[str, jax.Array], cutoff: float) -> jax.Array:
    if "displacements" in batch:
        vectors = batch["displacements"]
    else:
        vectors = batch["positions"][batch["idx_j"]] - batch["positions"][batch["idx_i"]]

    edge_mask = batch.get("edge_mask")
    if edge_mask is None:
        return vectors

    # A padded edge must not be a zero-length edge: move it outside the cutoff.
    far_vector = jnp.asarray([cutoff + 1.0, 0.0, 0.0], dtype=vectors.dtype)
    return jnp.where(edge_mask[:, None], vectors, far_vector)


def _batch_to_mace_data(
    batch: dict[str, jax.Array],
    *,
    atomic_numbers: Sequence[int],
    cutoff: float,
    head: int | None = None,
) -> dict[str, jax.Array]:
    positions = jnp.asarray(batch["positions"])
    receivers = jnp.asarray(batch["idx_i"], dtype=jnp.int32)
    senders = jnp.asarray(batch["idx_j"], dtype=jnp.int32)
    node_mask = jnp.asarray(batch["node_mask"], dtype=positions.dtype)
    graph_mask = jnp.asarray(batch["graph_mask"])
    num_graphs = graph_mask.shape[0]

    def graph_feature(value, default):
        if value is None:
            return jnp.full((num_graphs,), default, dtype=positions.dtype)
        value = jnp.asarray(value, dtype=positions.dtype)
        if value.ndim == 0:
            value = value[None]
        return jnp.broadcast_to(value.reshape(-1), (num_graphs,))

    total_charge = graph_feature(batch.get("total_charge", batch.get("charge")), 0.0)
    total_spin_value = batch.get("total_spin")
    if total_spin_value is None:
        total_spin_value = batch.get(
            "spin_multiplicity", batch.get("multiplicity", batch.get("spin"))
        )
    if total_spin_value is None and batch.get("num_unpaired_electrons") is not None:
        total_spin_value = jnp.asarray(batch["num_unpaired_electrons"]) + 1
    total_spin = graph_feature(total_spin_value, 1.0)

    elements = jnp.asarray(atomic_numbers, dtype=jnp.int32)
    z = jnp.asarray(batch["atomic_numbers"], dtype=jnp.int32)
    node_attrs = (z[:, None] == elements[None, :]).astype(positions.dtype)
    node_attrs = node_attrs * node_mask[:, None]
    node_attrs_index = jnp.argmax(node_attrs, axis=1).astype(jnp.int32)

    # Project batches store r_j-r_i, while MACE-JAX constructs its vector as
    # r_receiver-r_sender+shift for edge_index=(j, i).
    vectors = _edge_vectors(batch, cutoff)
    shifts = vectors - (positions[receivers] - positions[senders])

    segments = jnp.asarray(batch["batch_segments"], dtype=jnp.int32)
    n_node = jax.ops.segment_sum(jnp.ones_like(segments), segments, num_segments=num_graphs)
    ptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(n_node)])

    data = {
        "positions": positions,
        "node_attrs": node_attrs,
        "node_attrs_index": node_attrs_index,
        "edge_index": jnp.stack([senders, receivers], axis=0),
        "shifts": shifts,
        "unit_shifts": jnp.zeros_like(shifts),
        "batch": segments,
        "ptr": ptr,
        # Generic graph-feature embeddings must not activate padded MLFF nodes.
        "node_mask": node_mask,
        # OMol conditions on molecular charge and spin multiplicity (2S + 1).
        "total_charge": total_charge,
        "total_spin": total_spin,
        # The explicit Cartesian shifts above contain all periodic information.
        "cell": jnp.repeat(jnp.eye(3, dtype=positions.dtype)[None], num_graphs, axis=0),
    }
    if head is not None:
        data["head"] = jnp.full((num_graphs,), head, dtype=jnp.int32)
    return data


def _format_output(output: dict[str, jax.Array], batch: dict) -> dict[str, jax.Array]:
    graph_mask = jnp.asarray(batch["graph_mask"])
    node_mask = jnp.asarray(batch["node_mask"])
    result = {"energy": output["energy"] * graph_mask}
    if output.get("node_energy") is not None:
        result["per_atom_energy"] = output["node_energy"] * node_mask
    return result


class LoadedMaceJaxModel:
    """Functional wrapper used for converted and serialized MACE-JAX weights."""

    def __init__(self, graphdef, config: dict[str, Any], head: int | None = None):
        self.graphdef = graphdef
        self.config = config
        self.cutoff = float(config["r_max"])
        self.head = head

    def apply(self, params, batch, **kwargs):
        data = _batch_to_mace_data(
            batch,
            atomic_numbers=self.config["atomic_numbers"],
            cutoff=self.cutoff,
            head=self.head,
        )
        output, _ = self.graphdef.apply(params)(data, compute_node_feats=False)
        return _format_output(output, batch)


def mace_batch(model, atoms):
    import numpy as np
    from mace import data
    from mace.tools import AtomicNumberTable, torch_geometric

    atoms = atoms.copy()
    atoms.calc = None
    atoms.info.setdefault("charge", 0)
    atoms.info.setdefault("spin", 1)
    keys = data.KeySpecification(info_keys={"total_spin": "spin", "total_charge": "charge"})
    cfg = data.config_from_atoms(atoms, key_specification=keys, head_name=model.heads[0])
    cfg.pbc = tuple(map(bool, cfg.pbc))
    graph = data.AtomicData.from_config(
        cfg,
        z_table=AtomicNumberTable(list(map(int, model.atomic_numbers))),
        cutoff=float(model.r_max),
        heads=model.heads,
    )
    batch = torch_geometric.batch.Batch.from_data_list([graph])
    needed = (
        "positions",
        "edge_index",
        "shifts",
        "unit_shifts",
        "cell",
        "node_attrs",
        "batch",
        "ptr",
        "head",
        "total_charge",
        "total_spin",
    )
    return batch, {k: np.asarray(batch[k]) for k in needed}


def repair_mace_contraction_basis(source, graphdef, state, *, product_index=0):
    """Map a legacy product using its serialized CG basis."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from flax import nnx

    module = nnx.merge(graphdef, state).products[product_index].symmetric_contractions
    n_elements, n_basis, channels = module.weight.shape
    # Each weight channel acts independently. Probe the cue basis in channel 0,
    # then solve for all checkpoint channels and elements with the same design.
    rng = np.random.default_rng(42)
    n_components = sum(term.ir.dim for term in module.irreps_out)
    n_fit = max(120, (2 * n_basis + n_components - 1) // n_components)
    probes = rng.standard_normal((n_fit + 40, module.feature_dim), dtype=np.float32)
    x = np.broadcast_to(probes[:, None, :], (len(probes), channels, module.feature_dim)).copy()
    component_indices = []
    offset = 0
    for term in module.irreps_out:
        component_indices.extend(range(offset, offset + term.ir.dim))
        offset += term.mul * term.ir.dim

    @nnx.jit
    def evaluate(contraction, inputs, selector):
        return contraction(inputs, selector)

    cue_x = jnp.asarray(x.swapaxes(1, 2) if module.input_layout == "ir_mul" else x)
    selector = jnp.zeros(len(probes), dtype=jnp.int32)
    cols = []
    for i in range(n_basis):
        weights = np.zeros(module.weight.shape, dtype=np.float32)
        weights[0, i, 0] = 1
        module.weight.set_value(jnp.asarray(weights))
        cols.append(np.asarray(evaluate(module, cue_x, selector))[:, component_indices])
    split = n_fit * len(component_indices)
    design = np.stack(cols, axis=-1).reshape(-1, n_basis).astype(np.float64)
    inverse = np.linalg.pinv(design[:split], rcond=1e-6)
    fitted = []
    for z in range(n_elements):
        attrs = np.eye(n_elements, dtype=np.float32)[np.full(len(probes), z)]
        with torch.no_grad():
            native = source(torch.from_numpy(x), torch.from_numpy(attrs)).numpy()
        # Convert the flat mul_ir output to (probe, irrep component, channel).
        components = []
        offset = 0
        for term in module.irreps_out:
            end = offset + term.mul * term.ir.dim
            components.append(native[:, offset:end].reshape(len(probes), channels, -1))
            offset = end
        expected = np.concatenate(components, axis=-1).swapaxes(1, 2).reshape(-1, channels)
        coeff = inverse @ expected[:split]
        np.testing.assert_allclose(design[split:] @ coeff, expected[split:], rtol=1e-4, atol=3e-4)
        fitted.append(coeff)
    state["products"][product_index]["symmetric_contractions"]["weight"].set_value(
        jax.device_put(np.asarray(fitted, dtype=np.float32))
    )


def load_backbone(path, *, accelerate=True, conv_fusion=None):
    import mace.modules.models as legacy_models
    import torch
    from mace.modules.extensions import MACELES
    from mace.tools.scripts_utils import extract_config_mace_model
    from mace_jax.cli.mace_jax_from_torch import convert_model
    from mace_jax.modules.wrapper_ops import CuEquivarianceConfig

    legacy_models.MACELES = MACELES
    source = torch.load(path, map_location="cpu", weights_only=False).float().eval()
    if type(source) is not MACELES:
        raise ValueError(f"Expected a MACELES checkpoint, got {type(source)}")
    config = extract_config_mace_model(source)
    if "error" in config:
        raise ValueError(config["error"])
    # Import the trained ScaleShiftMACE submodel, not the LES charge readouts.
    # Keep the original module for a numerical check against its node energy.
    backbone = legacy_models.ScaleShiftMACE.__new__(legacy_models.ScaleShiftMACE)
    torch.nn.Module.__init__(backbone)
    backbone.__dict__.update(source.__dict__)
    backbone._modules = {
        k: v for k, v in source._modules.items() if k not in ("les", "les_readouts")
    }
    config["torch_model_class"] = "ScaleShiftMACE"
    if conv_fusion is None:
        conv_fusion = accelerate
    if conv_fusion and not accelerate:
        raise ValueError("Convolution fusion requires cuEquivariance")
    cue = CuEquivarianceConfig(
        enabled=accelerate,
        optimize_all=accelerate,
        conv_fusion=conv_fusion,
        group="O3_e3nn",
        layout="mul_ir",
    )
    graphdef, state, _ = convert_model(backbone, config, cueq_config=cue)
    repair_mace_contraction_basis(source.products[0].symmetric_contractions, graphdef, state)

    def predict(batch):
        output, _ = graphdef.apply(state)(
            batch, compute_force=True, compute_stress=False, compute_node_feats=False
        )
        return output["energy"], output["forces"]

    return source, predict, config


def verify_mace(source, predict):
    import jax
    import numpy as np
    import torch
    from ase.build import molecule

    water = molecule("H2O")
    water.positions[1, 0] += 0.13
    dimer = water.copy()
    second = water.copy()
    second.translate([2.7, 0.4, 0.2])
    dimer += second
    checks = []
    for atoms in (water, dimer):
        torch_batch, jax_batch = mace_batch(source, atoms)
        data = torch_batch.to_dict()
        original = source(data, compute_force=False, compute_stress=False)
        energy = original["node_energy"].sum()
        force = -torch.autograd.grad(energy, data["positions"])[0]
        e, f = map(np.asarray, jax.jit(predict)(jax_batch))
        target_e, target_f = energy.detach().numpy(), force.detach().numpy()
        np.testing.assert_allclose(e, target_e, rtol=0, atol=3e-3)
        np.testing.assert_allclose(f, target_f, rtol=2e-3, atol=2e-3)
        checks.append(
            {
                "atoms": len(atoms),
                "energy_abs_error_eV": float(np.abs(e - target_e).max()),
                "force_max_abs_error_eV_A": float(np.abs(f - target_f).max()),
            }
        )
    return checks


def load_mace(path, *, conv_fusion=True):
    """Convert the released model, checking the result against official Torch first."""
    import jax
    import numpy as np
    import torch
    from ase.build import molecule
    from flax import nnx
    from mace.tools.scripts_utils import extract_config_mace_model
    from mace_jax.cli.mace_jax_from_torch import convert_model
    from mace_jax.modules.wrapper_ops import CuEquivarianceConfig

    source = torch.load(path, map_location="cpu", weights_only=False).float().eval()
    if not hasattr(source, "heads"):
        source.heads = ["Default"]  # Official OFF23 checkpoints predate named heads.
    cfg = extract_config_mace_model(source)
    if "error" in cfg:
        raise ValueError(cfg["error"])
    cfg["torch_model_class"] = type(source).__name__
    cue = CuEquivarianceConfig(
        enabled=True, optimize_all=True, conv_fusion=conv_fusion, group="O3_e3nn", layout="mul_ir"
    )
    graph, state, _ = convert_model(source, cfg, cueq_config=cue)
    # Older OFF23 weights can use different CG signs/order from the currently
    # generated Torch basis. Check each imported contraction before inference.
    imported = nnx.merge(graph, state)
    for i, (src, dst) in enumerate(zip(source.products, imported.products, strict=True)):
        native, converted = src.symmetric_contractions, dst.symmetric_contractions
        x = np.random.default_rng(i).standard_normal(
            (12, converted.mul, converted.feature_dim), dtype=np.float32
        )
        elements = int(converted.weight.shape[0])
        z = np.eye(elements, dtype=np.float32)[np.arange(len(x)) % elements]
        with torch.no_grad():
            native_value = native(torch.from_numpy(x), torch.from_numpy(z)).numpy()
        converted_value = np.asarray(converted(x.swapaxes(1, 2), z))
        if not np.allclose(converted_value, native_value, atol=3e-4, rtol=2e-4):
            print(f"Remapping serialized MACE CG basis: {path.name}, product {i}", flush=True)
            repair_mace_contraction_basis(native, graph, state, product_index=i)
    model, params = LoadedMaceJaxModel(graph, cfg), state_to_pure_dict(state)
    from so3_mlff.predict import energy_forces

    for atoms in (molecule("H2O"), molecule("CH4")):
        atoms.positions[1, 0] += 0.13
        torch_batch, _ = mace_batch(source, atoms)
        expected = source(torch_batch.to_dict(), compute_force=True, compute_stress=False)
        batch = make_batch(atoms, model.cutoff)
        energy, forces = jax.jit(lambda b: energy_forces(model, params, b))(batch)
        np.testing.assert_allclose(
            energy[0], expected["energy"].detach().numpy()[0], atol=3e-3, rtol=0
        )
        np.testing.assert_allclose(
            forces[: len(atoms)], expected["forces"].detach().numpy(), atol=2e-3, rtol=2e-3
        )
    return model, params
