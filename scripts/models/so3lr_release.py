"""SO3LR v1 release weights, sparse directed pairs and the PBE0+MBD head."""

import hashlib
import pickle

import jax
import jax.numpy as jnp
from so3lr.mlff.nn import SO3kratesSparse, get_observable_fn_sparse


def _load_energy(root, *, periodic=False, quid=False):
    payload = (root / "params.pkl").read_bytes()
    if (
        hashlib.sha256(payload).hexdigest()
        != "1c481bd2d9280f8b7b131ec65e92d25ff73deda76956bc137754c2acb98d93fd"
    ):
        raise ValueError("Expected the SO3LR v1 parameters")
    params = pickle.loads(payload)
    if quid:
        params = jax.tree.map(lambda x: jnp.asarray(x, jnp.float64), params)
    count = sum(x.size for x in jax.tree.leaves(params))
    # The sparse inference module uses a 16-head readout even for single-level weights.
    head = params["params"]["observables_0"]
    for key in ("atomic_scales", "energy_offset"):
        head[key] = jnp.tile(head[key][:, None], (1, 16))
    for key in ("kernel", "bias"):
        head["energy_dense_final"][key] = jnp.repeat(
            head["energy_dense_final"][key], 16, axis=-1
        )
    net = SO3kratesSparse(
        num_layers=3,
        num_features=128,
        num_heads=4,
        num_features_head=32,
        radial_basis_fn="bernstein",
        num_radial_basis_fn=32,
        cutoff_fn="phys",
        cutoff=4.5,
        cutoff_lr=12.0 if periodic else 100.0 if quid else None,
        degrees=[1, 2, 3, 4],
        residual_mlp_1=True,
        residual_mlp_2=False,
        layer_normalization_1=True,
        layer_normalization_2=True,
        message_normalization="avg_num_neighbors",
        avg_num_neighbors=13.168995780096482,
        qk_non_linearity="identity",
        activation_fn="silu",
        output_is_zero_at_init=False,
        use_charge_embed=True,
        use_spin_embed=True,
        energy_regression_dim=128,
        energy_activation_fn="silu",
        energy_learn_atomic_type_scales=True,
        energy_learn_atomic_type_shifts=True,
        electrostatic_energy_bool=True,
        electrostatic_energy_scale=4.0,
        electrostatic_energy_kspace_method=None,
        dispersion_energy_bool=True,
        dispersion_energy_cutoff_lr_damping=2.0 if periodic or quid else None,
        dispersion_energy_scale=1.2,
        dispersion_energy_kspace_do_ewald_bool=None,
        zbl_repulsion_bool=True,
        legacy_so3lr_bool=True,
        use_final_bias_bool=True,
        input_convention="displacements",
        neighborlist_format_lr="ordered_sparse" if quid else "sparse",
    )
    net.reset_output_convention("per_atom")
    observe = get_observable_fn_sparse(net)

    def energy(x, batch):
        def vectors(suffix):
            i, j = batch["idx_i" + suffix], batch["idx_j" + suffix]
            v = x[j] - x[i]
            if periodic:
                v += batch["cell_offset" + suffix] @ batch["cell"]
            else:
                v = jnp.where((i != j)[:, None], v, 1.0 if quid else 0.0)
            # ASE pads sparse pairs with negative segment IDs. Keep their
            # distances nonzero so inverse powers have finite derivatives.
            if "edge_mask" + suffix in batch:
                v = jnp.where(batch["edge_mask" + suffix][:, None], v, 1.0)
            return v

        out = observe(
            params,
            positions=x,
            atomic_numbers=batch["atomic_numbers"],
            idx_i=batch["idx_i"],
            idx_j=batch["idx_j"],
            displacements=vectors(""),
            idx_i_lr=batch["idx_i_lr"],
            idx_j_lr=batch["idx_j_lr"],
            displacements_lr=vectors("_lr"),
            cell=batch.get("cell"),
            total_charge=batch["total_charge"],
            num_unpaired_electrons=batch["num_unpaired_electrons"],
            batch_segments=batch.get("batch_segments"),
            node_mask=batch.get("node_mask"),
            graph_mask=batch.get("graph_mask"),
            theory_mask=jax.nn.one_hot(
                jnp.full(batch["total_charge"].shape, 5), 16, dtype=x.dtype
            ),
        )
        return out["energy"].sum()

    return energy, count


def load_release(root, *, periodic=False, quid=False):
    energy, count = _load_energy(root, periodic=periodic, quid=quid)

    def predict(batch):
        e, grad = jax.value_and_grad(energy)(batch["positions"], batch)
        return e, -grad

    return predict, count


class SO3LRRelease:
    """Adapt the fixed SO3LR v1 parameters to the MLFF energy interface."""

    cutoff = 4.5
    so3lr = True
    padding_index = -1

    def __init__(self, root):
        self.isolated, _ = _load_energy(root)
        self.periodic, _ = _load_energy(root, periodic=True)

    def apply(self, params, batch):
        energy = self.periodic if "cell" in batch else self.isolated
        return {"energy": jnp.atleast_1d(energy(batch["positions"], batch))}
