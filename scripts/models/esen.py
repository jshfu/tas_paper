"""MLIP eSEN on packed neighbor graphs for architecture timing."""

import flax.linen as nn
import jax
import jax.numpy as jnp
from mlip.data.dataset_info import DatasetInfo
from mlip.graph import Graph, GraphEdges, GraphGlobals, GraphNodes
from mlip.models import Esen
from mlip.models.esen.config import EsenConfig

from so3_mlff.utils.mask import safe_scale


def batch_edge_vectors(batch: dict, cutoff: float) -> jax.Array:
    if "displacements" in batch:
        vectors = batch["displacements"]
    else:
        positions = batch["positions"]
        vectors = positions[batch["idx_j"]] - positions[batch["idx_i"]]

    edge_mask = batch.get("edge_mask")
    if edge_mask is None:
        return vectors

    far_vector = jnp.array([cutoff + 1.0, 0.0, 0.0], dtype=vectors.dtype)
    return jnp.where(edge_mask[:, None] > 0, vectors, far_vector)


def batch_to_mlip_graph(batch: dict, cutoff: float) -> Graph:
    positions = batch["positions"]
    receivers = batch["idx_i"]
    senders = batch["idx_j"]
    num_graphs = batch["graph_mask"].shape[0]
    num_edges = receivers.shape[0]

    num_nodes = batch.get("num_nodes")
    if num_nodes is None:
        num_nodes = jax.ops.segment_sum(
            jnp.ones_like(batch["batch_segments"], dtype=jnp.int32),
            batch["batch_segments"],
            num_segments=num_graphs,
        )

    num_edges_per_graph = batch.get("num_edges")
    if num_edges_per_graph is None:
        num_edges_per_graph = jnp.array([num_edges], dtype=jnp.int32)

    vectors = batch_edge_vectors(batch, cutoff)
    shifts = vectors - (positions[receivers] - positions[senders])
    cell = jnp.repeat(
        jnp.eye(3, dtype=positions.dtype)[None, ...],
        num_graphs,
        axis=0,
    )

    graph = Graph(
        nodes=GraphNodes(
            positions=positions,
            atomic_numbers=batch["atomic_numbers"],
            forces=jnp.zeros_like(positions),
        ),
        edges=GraphEdges(
            shifts=shifts,
            displ_fun=None,
            features={},
        ),
        globals=GraphGlobals(
            cell=cell,
            weight=jnp.ones((num_graphs,), dtype=positions.dtype),
            energy=jnp.zeros((num_graphs,), dtype=positions.dtype),
            charge=batch.get("total_charge"),
            spin_multiplicity=_spin_multiplicity(batch),
            dataset_idx=batch.get("dataset_id"),
        ),
        n_node=num_nodes,
        n_edge=num_edges_per_graph,
        senders=senders,
        receivers=receivers,
    )
    return graph


def _spin_multiplicity(batch: dict):
    if "spin_multiplicity" in batch:
        return batch["spin_multiplicity"]
    if (
        "num_unpaired_electrons" in batch
        and batch["num_unpaired_electrons"] is not None
    ):
        return batch["num_unpaired_electrons"] + 1
    return None


def graph_energy_output(graph: Graph, batch: dict) -> dict[str, jax.Array]:
    node_energies = graph.nodes.features["energy"]
    node_energies = safe_scale(node_energies, batch["node_mask"])
    num_graphs = batch["graph_mask"].shape[0]

    energy = jax.ops.segment_sum(
        node_energies,
        batch["batch_segments"],
        num_graphs,
    )
    energy = safe_scale(energy, batch["graph_mask"])

    return {
        "energy": energy,
        "per_atom_energy": node_energies,
    }


class MlipEnergyWrapper(nn.Module):
    model: nn.Module
    cutoff: float

    @property
    def canonical_edge_order(self):
        # eSEN samples the local frame roll by edge slot, not by atom pair.
        return isinstance(self.model, Esen)

    def __call__(self, batch, **kwargs):
        graph = batch_to_mlip_graph(batch, self.cutoff)
        graph = self.model(graph)
        return graph_energy_output(graph, batch)


class OMolEsenWrapper(MlipEnergyWrapper):
    """FAIRChem's system embedding is additive, unlike MLIP's joint embedding."""

    @nn.compact
    def __call__(self, batch, **kwargs):
        graph = batch_to_mlip_graph(batch, self.cutoff)
        width = self.model.config.sphere_channels
        charge = nn.Embed(201, width, name="charge_embedding")(
            graph.globals.charge + 100
        )
        spin = nn.Embed(101, width, name="spin_embedding")(
            graph.globals.spin_multiplicity
        )
        mixed = nn.Dense(width, name="mix_csd")(
            jnp.concatenate((charge, spin), axis=-1)
        )
        graph = self.model(
            graph, system_embedding=nn.silu(mixed)[batch["batch_segments"]]
        )
        output = graph_energy_output(graph, batch)
        if self.model.direct_forces:
            output["forces"] = safe_scale(
                graph.nodes.features["direct_forces"], batch["node_mask"][:, None]
            )
        return output


def esen(num_layers, *, omol=False, direct_forces=False):
    """Randomly initialized architectures for SPICE and OMol timing only."""
    cutoff = 6.0 if omol else 5.0
    medium = omol and num_layers == 10
    info = DatasetInfo(
        atomic_energies_map={i: 0.0 for i in range(100 if omol else 108)},
        graph_cutoff_angstrom=cutoff,
        avg_num_neighbors=1.0,
        avg_r_min_angstrom=None,
        spin_multiplicity_set=set(range(1, 13)),
        total_charge_set=set(range(-11, 12)),
    )
    config = EsenConfig(
        num_layers=num_layers,
        sphere_channels=128,
        hidden_channels=128,
        edge_channels=128,
        l_max=4 if medium else 2,
        m_max=2,
        num_species=100 if omol else 108,
        num_rbf=(128 if medium else 64) if omol else 10,
        radial_basis="gauss" if omol else "bessel",
        use_total_charge_embedding=False,
        use_spin_embedding=False,
    )
    wrapper = OMolEsenWrapper if omol else MlipEnergyWrapper
    return wrapper(
        Esen(config=config, dataset_info=info, direct_forces=direct_forces),
        cutoff=cutoff,
    )
