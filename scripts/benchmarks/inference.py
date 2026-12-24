"""Synchronized fixed-graph energy and force timings; graph construction is untimed."""

import hashlib
import json
import statistics
from dataclasses import dataclass
from time import perf_counter

import jax
import numpy as np
from ase.build import molecule
from matscipy.neighbours import neighbour_list

from scripts.models import create_model_from_config, load_model
from so3_mlff.model.io import load_model_params
from so3_mlff.predict import energy_forces, make_batch
from scripts.omol.scaling import EVALUATION_EPOCH
from scripts.so3lr.protocol import CHECKPOINT

NATIVE = {
    "so3former_s": "so3former_small",
    "so3former_m": "so3former_medium",
    "so3former_l": "so3former_large",
    "so3krates": "so3krates",
    "so3former_les": "so3former_les",
}
MACE = {
    "mace_off_s": "MACE-OFF23_small.model",
    "mace_off_m": "MACE-OFF23_medium.model",
    "mace_off_l": "MACE-OFF23_large.model",
    "mace_les_off": "MACELES-OFF_small.model",
}
ESEN = {"esen_s": 2, "esen_l": 4}


@dataclass(frozen=True)
class OMolEsen:
    layers: int
    direct_forces: bool
    max_neighbors: int


# model_config.backbone in the released FAIRChem esen_*_all.pt checkpoints.
OMOL_ESEN = {
    "omol_esen_sm_d": OMolEsen(4, True, 30),
    "omol_esen_sm_cons": OMolEsen(4, False, 300),
    "omol_esen_md_d": OMolEsen(10, True, 30),
}
MODELS = (*NATIVE, *MACE, *ESEN)
BACKBONES = ("so3former_les", "mace_les_off")


def tiles(key):
    return 8


def limit_neighbors(batch, maximum):
    """FAIRChem 2.2 get_max_neighbors_mask, non-strict, on squared distances."""
    i, j = batch["idx_i"], batch["idx_j"]
    vectors = batch["positions"][j] - batch["positions"][i] + batch["cell_offset"] @ batch["cell"]
    squared = np.sum(vectors**2, axis=1)
    counts = np.bincount(i, minlength=len(batch["positions"]))
    crowded = counts > maximum
    if not crowded.any():
        return
    # FAIRChem indexes the sorted distances at `maximum` (zero-based), then
    # includes near-degenerate neighbors within 0.01 Å² of that distance.
    order = np.lexsort((squared, i))
    starts = counts.cumsum() - counts
    cutoff = np.full(counts.shape, np.inf, dtype=squared.dtype)
    cutoff[crowded] = squared[order[starts[crowded] + maximum]] + 0.01
    keep = squared <= cutoff[i]
    for field in ("idx_i", "idx_j", "cell_offset"):
        batch[field] = batch[field][keep]


def neutral_singlet(batch):
    """One neutral water box followed by the padding graph."""
    batch.update(total_charge=np.zeros(2, np.int32), num_unpaired_electrons=np.zeros(2, np.int32))
    return batch


def load_backbone(checkpoint):
    config = json.loads((checkpoint / "hyperparameters.json").read_text())
    if not config["args"]["use_les"]:
        raise ValueError("Expected an LES checkpoint")
    config["args"]["use_les"] = False
    model = create_model_from_config(config)
    params = load_model_params(checkpoint / "checkpoints")
    del params["params"]["model"]["observables_1"]
    return model, params


def setup(key, checkpoint, atoms, *, energy_only=False, init_seed=None, ckpt_prefix="ckpt_epoch"):
    gpu = jax.default_backend() == "gpu"
    omol_esen = OMOL_ESEN.get(key)
    if key == "omol_mace":
        from scripts.models.mace_omol import (
            convert_mace,
            mace_apply,
            mace_batch,
            verify_mace_cases,
        )

        source, graph, state = convert_mace(
            checkpoint / "mace-omol-0-extra-large-4M.model", fused_convolution=gpu
        )
        predict = mace_apply(graph, state)
        verify_mace_cases(source, predict)
        if energy_only:

            def predict(batch):
                result, _ = graph.apply(state)(
                    batch, compute_force=False, compute_stress=False, compute_node_feats=False
                )
                return (result["energy"],)

        _, batch = mace_batch(source, atoms)
        return (
            predict,
            batch,
            float(source.r_max),
            batch["edge_index"].shape[1],
            sum(p.numel() for p in source.parameters()),
        )
    if key == "so3lr_release":
        from scripts.models.so3lr_release import load_release

        predict, count = load_release(checkpoint, periodic=True)
        batch = make_batch(atoms, 4.5, neighbors=neighbour_list)
        for field in ("positions", "atomic_numbers"):
            batch[field] = batch[field][:-1]
        for field in ("node_mask", "graph_mask", "batch_segments"):
            del batch[field]
        i, j, offset = neighbour_list("ijS", atoms, 12.0)
        batch.update(
            idx_i_lr=i,
            idx_j_lr=j,
            cell_offset_lr=offset.astype("f"),
            total_charge=np.zeros(1, "f"),
            num_unpaired_electrons=np.zeros(1, "f"),
        )
        return predict, batch, 4.5, len(batch["idx_i"]), count
    if key in MACE:
        from scripts.models import mace

        if key == "mace_les_off":
            source, predict, config = mace.load_backbone(checkpoint, conv_fusion=gpu)
            mace.verify_mace(source, predict)
            _, batch = mace.mace_batch(source, atoms)
            return (
                predict,
                batch,
                float(config["r_max"]),
                batch["edge_index"].shape[1],
                None,
            )
        model, params = mace.load_mace(checkpoint, conv_fusion=gpu)
    elif key in ESEN or key in OMOL_ESEN:
        from scripts.models.esen import esen

        if omol_esen:
            model = esen(omol_esen.layers, omol=True, direct_forces=omol_esen.direct_forces)
        else:
            model = esen(ESEN[key])
        example = make_batch(molecule("H2O"), model.cutoff)
        params = model.init(jax.random.key(0), neutral_singlet(example) if omol_esen else example)
    elif key == "so3former_les":
        model, params = load_backbone(checkpoint)
    elif key and key.startswith(("so3lr_", "omol_")):
        config = json.loads((checkpoint / "hyperparameters.json").read_text())
        if key == "so3lr_mp_l":
            config["args"]["fused_messages"] = gpu
        if key.startswith("omol_mace_"):
            config["args"]["fused"] = gpu
        model = create_model_from_config(config)
        if init_seed is not None:
            example = neutral_singlet(make_batch(molecule("H2O"), model.cutoff))
            example["displacements"] = (
                example["positions"][example["idx_j"]] - example["positions"][example["idx_i"]]
            )
            params = model.init(jax.random.PRNGKey(init_seed), example)
        else:
            params = load_model_params(
                checkpoint / "checkpoints",
                ckpt_prefix=ckpt_prefix,
                ckpt_step=CHECKPOINT
                if key.startswith("so3lr_")
                else (EVALUATION_EPOCH - 1 if key.startswith("omol_mace_") else None),
            )
    else:
        model, params = load_model(checkpoint, use_splines=False)
    batch = (
        make_batch(atoms, model.cutoff, neighbors=neighbour_list)
        if key and key.startswith(("so3lr_", "omol_"))
        else make_batch(atoms, model.cutoff)
    )
    if key and key.startswith(("omol_", "so3lr_")):
        neutral_singlet(batch)
        if key.startswith("so3lr_"):
            i, j, offset = neighbour_list("ijS", atoms, 12.0)
            batch.update(
                idx_i_lr=i,
                idx_j_lr=j,
                cell_offset_lr=offset.astype("f"),
                edge_mask_lr=np.ones(len(i), bool),
            )

    def predict(batch):
        if energy_only or (omol_esen and omol_esen.direct_forces):
            vectors = batch["positions"][batch["idx_j"]] - batch["positions"][batch["idx_i"]]
            vectors += batch["cell_offset"] @ batch["cell"]
            out = model.apply(params, dict(batch, displacements=vectors))
            # Return only energy inside JIT so unused direct-force readouts are pruned.
            return (out["energy"],) if energy_only else (out["energy"], out["forces"])
        return energy_forces(model, params, batch)

    return (
        predict,
        batch,
        model.cutoff,
        len(batch["idx_i"]),
        sum(x.size for x in jax.tree.leaves(params) if isinstance(x, jax.Array)),
    )


def compile_fused(predict, batch):
    """Reject silent fallback to unfused MACE convolution on GPU."""
    from unittest.mock import patch

    from mace_jax.adapters.cuequivariance.tensor_product import TensorProduct

    methods = set()
    original = TensorProduct.__call__

    def checked(layer, *args, **kwargs):
        result = original(layer, *args, **kwargs)
        methods.add(layer._conv_method)
        return result

    with patch.object(TensorProduct, "__call__", checked):
        lowered = jax.jit(predict).lower(batch)
    if methods != {"uniform_1d"}:
        raise RuntimeError(f"Expected fused MACE convolution, got {methods}")
    return lowered.compile()


def benchmark(
    checkpoint,
    atoms,
    repeats=10,
    loops=5,
    *,
    key=None,
    checkpoint_neighbors=False,
    energy_only=False,
):
    if energy_only and key not in (
        "omol_small",
        "omol_medium",
        "omol_large",
        "omol_mace",
        *OMOL_ESEN,
    ):
        raise ValueError("Energy-only timing requires an OMol application model")
    predict, batch, cutoff, edges, parameters = setup(
        key, checkpoint, atoms, energy_only=energy_only
    )
    if checkpoint_neighbors:
        limit_neighbors(batch, OMOL_ESEN[key].max_neighbors)
        edges = len(batch["idx_i"])
    n = len(atoms)
    transfer = bool(key and key.startswith(("omol_", "so3lr_")))
    denominator = n
    batch = jax.block_until_ready(jax.device_put(batch))
    fused = (key in MACE or key == "omol_mace") and jax.default_backend() == "gpu"
    predict = compile_fused(predict, batch) if fused else jax.jit(predict).lower(batch).compile()
    warm = jax.block_until_ready(predict(batch))
    if not all(np.isfinite(value).all() for value in warm):
        raise FloatingPointError("Nonfinite predictions during warm-up")
    del warm
    for _ in range(4):
        jax.block_until_ready(predict(batch))
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        for _ in range(loops):
            jax.block_until_ready(predict(batch))
        samples.append(1000 * (perf_counter() - start) / loops)
    device = jax.devices()[0]
    return {
        "model": key,
        "checkpoint": str(checkpoint) if checkpoint and key not in OMOL_ESEN else None,
        **(
            {"weights": f"ckpt_epoch_{CHECKPOINT}"}
            if key and key.startswith("so3lr_") and key != "so3lr_release"
            else {}
        ),
        "timing_proxy": key in ESEN or key in OMOL_ESEN,
        "forward_only": energy_only,
        **(
            {
                "weights": "random_seed_0",
                "direct_forces": OMOL_ESEN[key].direct_forces,
                "max_neighbors": OMOL_ESEN[key].max_neighbors if checkpoint_neighbors else None,
                "neighbor_policy": "fairchem_2.2_non_strict"
                if checkpoint_neighbors
                else "full_cutoff",
            }
            if key in OMOL_ESEN
            else {}
        ),
        "backbone_only": key in BACKBONES,
        "mace_fused": fused,
        "normalization_atoms": denominator,
        "device": device.device_kind,
        "jax": jax.__version__,
        "precision": jax.config.jax_default_matmul_precision,
        "physical_atoms": n,
        "geometry_sha256": hashlib.sha256(
            atoms.numbers.tobytes() + atoms.positions.tobytes() + atoms.cell.array.tobytes()
        ).hexdigest(),
        "edges": edges,
        **(
            {"long_range_pairs": len(batch["idx_i_lr"])} if transfer and "idx_i_lr" in batch else {}
        ),
        "cutoff": cutoff,
        "parameters": parameters,
        "process_peak_bytes": (device.memory_stats() or {}).get("peak_bytes_in_use"),
        "loops": loops,
        "samples_ms": samples,
        "median_us_per_atom": statistics.median(samples) * 1000 / denominator,
        "mean_us_per_atom": statistics.mean(samples) * 1000 / denominator,
        "std_us_per_atom": statistics.stdev(samples) * 1000 / denominator if repeats > 1 else 0.0,
    }
