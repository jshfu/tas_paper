"""Stratified OMol validation with the MACE-OMOL-0 XL release."""

import json
from time import monotonic

import numpy as np
import torch
from mace import data
from mace.tools import AtomicNumberTable, torch_geometric

from so3_mlff.data.format.ase_db import ShardedASE
from scripts.omol.protocol import metrics, save

SEED = 291126


def group(atoms):
    return atoms.info["data_id"].replace("/", "_")


def stratified_sample(rows):
    # OMol25 validation counts, including sources contributing only to the total.
    counts = {
        "elytes": 1700213,
        "biomolecules": 607622,
        "metal_complexes": 192537,
        "spice": 9630,
        "orbnet_denali": 19359,
        "geom_orca6": 5955,
        "reactivity": 223753,
        "ani2x": 2952,
    }
    if len(rows) != sum(counts.values()):
        raise ValueError("Expected complete OMol25 validation shards")
    quota = {key: n // 20 for key, n in counts.items()}
    remaining = sum(quota.values())
    sample = []
    for i in np.random.default_rng(SEED).permutation(len(rows)):
        label = group(rows.get_atoms(i))
        if label not in quota:
            raise ValueError(f"Unexpected OMol subset {label}")
        if quota[label] > 0:
            sample.append(int(i))
            quota[label] -= 1
            remaining -= 1
            if remaining == 0:
                break
    if remaining:
        raise ValueError(f"Failed to sample all quotas: {quota}")
    return sorted(sample)


class EvaluationDataset(torch.utils.data.Dataset):
    def __init__(self, rows, indices, species, cutoff, heads, refs):
        self.rows, self.indices, self.cutoff, self.heads = rows, indices, cutoff, heads
        self.species = AtomicNumberTable(species)
        self.supported = frozenset(species)
        self.refs = refs
        self.key_spec = data.KeySpecification(
            info_keys={"total_spin": "spin", "total_charge": "charge"}
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.rows.get_atoms(self.indices[i])
        return self.evaluate_row(row)

    def evaluate_row(self, row):
        atoms = row
        unsupported = sorted(set(map(int, atoms.numbers)) - self.supported)
        if unsupported:
            return None, group(row), 3 * len(atoms), unsupported
        forces = atoms.get_forces()
        energy = float(atoms.get_potential_energy()) - self.refs[atoms.numbers].sum(
            dtype=np.float64
        )
        atoms.calc = None
        cfg = data.config_from_atoms(
            atoms, head_name=self.heads[0], key_specification=self.key_spec
        )
        cfg.pbc = tuple(map(bool, cfg.pbc))
        atomic = data.AtomicData.from_config(
            cfg, z_table=self.species, cutoff=self.cutoff, heads=self.heads
        )
        return atomic, group(row), energy, forces


def collate(items):
    skipped = [
        (label, components, elements)
        for graph, label, components, elements in items
        if graph is None
    ]
    supported = [item for item in items if item[0] is not None]
    if not supported:
        return None, (), None, None, skipped
    atoms, labels, energies, forces = zip(*supported, strict=True)
    # Batch.get_example constructs an empty instance of the input graph class.
    # AtomicData requires constructor arguments; plain Data has the same
    # batching rules and enables lossless reconstruction for OOM recovery.
    graphs = []
    for graph in atoms:
        plain = torch_geometric.data.Data.from_dict(graph.to_dict())
        plain.num_nodes = graph.num_nodes  # AtomicData stores coordinates as positions, not pos.
        graphs.append(plain)
    return (
        torch_geometric.batch.Batch.from_data_list(graphs),
        labels,
        np.asarray(energies),
        np.concatenate(forces),
        skipped,
    )


def add_exclusions(excluded, skipped):
    for label, components, elements in skipped:
        row = excluded.setdefault(
            label, {"num_structures": 0, "num_force_components": 0, "by_atomic_number": {}}
        )
        row["num_structures"] += 1
        row["num_force_components"] += components
        for element in elements:
            key = str(element)
            row["by_atomic_number"][key] = row["by_atomic_number"].get(key, 0) + 1


def add_batch(sums, labels, energy, force, ptr):
    f_abs = np.add.reduceat(np.abs(force).sum(axis=1), ptr[:-1])
    f_sq = np.add.reduceat(np.square(force).sum(axis=1), ptr[:-1])
    components = 3 * np.diff(ptr)
    for key, e, a, s, c in zip(labels, energy, f_abs, f_sq, components, strict=True):
        row = sums.setdefault(key, [0.0, 0.0, 0.0, 0, 0])
        row[0] += float(e)
        row[1] += float(a)
        row[2] += float(s)
        row[3] += 1
        row[4] += int(c)


def predict_batch(model, embedding, batch):
    embedding.clear()
    # Keep the input Batch on the host: it must remain splittable after an OOM.
    device_batch = {
        k: v.to("cuda", non_blocking=True) if torch.is_tensor(v) else v
        for k, v in batch.to_dict().items()
    }
    pred = model(device_batch, training=False, compute_force=True, compute_stress=False)
    if len(embedding) != 1:
        raise RuntimeError("Expected one OMol embedding readout per forward pass")
    embedding_e = np.add.reduceat(
        embedding[0].double().cpu().numpy().reshape(-1), batch.ptr.numpy()[:-1]
    )
    return (
        pred["interaction_energy"].detach().cpu().numpy() + embedding_e,
        pred["forces"].detach().cpu().numpy(),
    )


def predict_with_splitting(predict, batch, release_failed_batch):
    try:
        return predict(batch)
    except RuntimeError as exc:
        # e3nn's TorchScript tensor products can wrap the CUDA allocator
        # exception in a generic RuntimeError. Do not retry other failures.
        oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA out of memory" in str(exc)
        if not oom or batch.num_graphs <= 1:
            raise
    # Leave the exception handler before retrying so its traceback does not
    # retain GPU tensors from the failed forward/backward pass.
    release_failed_batch()
    graphs = batch.to_data_list()
    middle = len(graphs) // 2
    print(
        f"Splitting oversized MACE batch: {len(graphs)} -> {middle} + {len(graphs) - middle}",
        flush=True,
    )
    chunks = [
        torch_geometric.batch.Batch.from_data_list(part)
        for part in (graphs[:middle], graphs[middle:])
    ]
    parts = [predict_with_splitting(predict, chunk, release_failed_batch) for chunk in chunks]
    return tuple(np.concatenate(values) for values in zip(*parts, strict=True))


def evaluate(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    path = args.weights / "omol_mace" / "mace-omol-0-extra-large-4M.model"
    model = torch.load(path, map_location="cpu", weights_only=False).eval()
    if model.heads != ["omol"]:
        raise ValueError("Expected MACE-OMOL-0 XL")
    species = list(map(int, model.atomic_numbers))
    refs = np.zeros(max(species) + 1)
    refs[species] = model.atomic_energies_fn.atomic_energies.detach().numpy().reshape(-1)
    cutoff = float(model.r_max)
    model.requires_grad_(False).float().cuda()
    # The global embedding energy is separate from the interaction energy.
    embedding = []
    model.embedding_readout.register_forward_hook(lambda m, x, y: embedding.append(y.detach()))

    def release():
        embedding.clear()
        torch.cuda.empty_cache()

    folder = args.output / "mace"
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    for split in ("neutral_val", "val"):
        state = folder / f"{split}.progress.json"
        rows = ShardedASE(args.data / split, cutoff)
        try:
            if state.exists():
                saved = json.loads(state.read_text())
                if saved["data"] != str(args.data.resolve()):
                    raise ValueError("Choose a separate output directory for different data")
            else:
                indices = stratified_sample(rows) if split == "val" else list(range(len(rows)))
                saved = {
                    "indices": indices,
                    "n": 0,
                    "sums": {},
                    "excluded": {},
                    "data": str(args.data.resolve()),
                }
                save(state, saved)
            dataset = EvaluationDataset(
                rows, saved["indices"][saved["n"] :], species, cutoff, model.heads, refs
            )
            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=args.batch_size,
                num_workers=args.workers,
                multiprocessing_context="spawn" if args.workers else None,
                collate_fn=collate,
                pin_memory=True,
            )
            last = monotonic()
            for batch, labels, e, f, skipped in loader:
                if batch is not None:
                    pred, forces = predict_with_splitting(
                        lambda g: predict_batch(model, embedding, g), batch, release
                    )
                    add_batch(
                        saved["sums"],
                        labels,
                        abs(pred - e),
                        forces - f,
                        batch.ptr.numpy(),
                    )
                add_exclusions(saved["excluded"], skipped)
                saved["n"] += len(labels) + len(skipped)
                if monotonic() - last > 60:
                    print(split, saved["n"], flush=True)
                    save(state, saved)
                    last = monotonic()
            save(state, saved)
            results[split] = metrics(saved["sums"])
            expected = 138094 if split == "val" else 27697
            if results[split]["total"]["num_structures"] != expected:
                raise ValueError(f"Unexpected supported count for {split}")
        finally:
            rows.close()
    table = {k: results["val"][k] for k in ("biomolecules", "elytes", "metal_complexes", "total")}
    table["neutral_organics"] = results["neutral_val"]["total"]
    save(args.output / "mace.json", table)
