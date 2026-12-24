"""OMol-4M: residual energies, deterministic splits and componentwise metrics."""

import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic

import jax
import numpy as np

from so3_mlff.data.dataset import ResidualEnergyDataset
from so3_mlff.data.format.ase_db import ShardedASE
from so3_mlff.data.loader import DataLoader, DatasetScales
from so3_mlff.model.io import load_model_params
from so3_mlff.predict import energy_forces
from so3_mlff.utils.batch import atoms_to_jraph, graph_to_batch_fn

CONFIGS = Path(__file__).resolve().parents[2] / "scripts/omol/configs"
APPLICATION = {"small": "so3former_s", "medium": "so3former_m", "large": "so3former"}
VARIANTS = tuple(sorted(p.stem for p in CONFIGS.glob("*.json")))


def references(path):
    """The supplied YAML is a flat mapping of atomic numbers to energies in eV."""
    values = {}
    for line in path.read_text().splitlines():
        number, energy = line.split(":")
        values[int(number)] = float(energy)
    return values


@contextmanager
def training_data(root, reference, cutoff, batch_size, workers):
    shifts = references(reference)
    with ExitStack() as stack:
        loaders = {}
        for key, split in (("train", "train_4M"), ("valid", "val")):
            data = ShardedASE(root / split, cutoff, matscipy=True)
            stack.callback(data.close)
            options = {}
            if key == "valid":
                idx = np.random.default_rng(0).choice(
                    len(data), int(len(data) * 0.05), replace=False
                )
                options = {"idx": idx, "graph_limits": loaders["train"].graph_limits}
            loader = DataLoader(
                ResidualEnergyDataset(data, shifts),
                batch_size=batch_size,
                num_workers=workers,
                queue_batch_size=64,
                max_queue_size=64,
                graph_to_batch_fn=graph_to_batch_fn,
                **options,
            )
            stack.callback(loader.close)
            loaders[key] = loader
        metadata = {
            "train": len(loaders["train"]),
            "valid": len(loaders["valid"]),
            "references": {str(k): v for k, v in shifts.items()},
        }
        yield loaders, DatasetScales(1.0, 1.0), metadata


class Validation(ShardedASE):
    def get_graph(self, idx):
        atoms = self.get_atoms(idx)
        graph, pairs = atoms_to_jraph(atoms, self.cutoff, electronic=True)
        group = atoms.info["data_id"].replace("/", "_").encode()
        if len(group) > 96:
            raise ValueError(f"Unexpected group {group!r}")
        graph.globals["group"] = np.frombuffer(group.ljust(96, b"\0"), np.uint8)[None, :]
        return graph, pairs


def accumulate(sums, graph, batch, energies, forces, shifts, per_atom=False):
    mask = batch["graph_mask"]
    nodes = batch["node_mask"]
    ids = batch["batch_segments"][nodes]

    def reduce(values):
        return np.bincount(ids, weights=values, minlength=len(mask))

    target = graph.globals["energy"] - reduce(shifts[batch["atomic_numbers"][nodes]])
    de = abs(np.asarray(energies, float) - target)
    if per_atom:
        de /= np.maximum(graph.n_node, 1)
    df = np.asarray(forces, float)[nodes] - graph.nodes["forces"][nodes]
    columns = [
        de,
        reduce(abs(df).sum(1)),
        reduce((df**2).sum(1)),
        np.ones(len(mask)),
        3 * graph.n_node,
    ]
    if per_atom:
        columns.extend((de**2, reduce(np.linalg.norm(df, axis=1))))
    stats = np.column_stack(columns)[mask]
    if not np.isfinite(stats).all():
        raise FloatingPointError("Nonfinite OMol prediction or reference")
    for key, row in zip(graph.globals["group"][mask], stats, strict=True):
        group = key.tobytes().rstrip(b"\0").decode()
        sums[group] = (sums.get(group, np.zeros_like(row)) + row).tolist()


def metrics(sums):
    def mean(row):
        energy, force, squared, n, components = row[:5]
        if len(row) == 7:
            return {
                "energy_mae_mev_per_atom": 1000 * energy / n,
                "energy_rmse_mev_per_atom": 1000 * (row[5] / n) ** 0.5,
                "force_mae_mev_per_angstrom": 1000 * force / components,
                "mean_euclidean_force_error_mev_per_angstrom": 3000 * row[6] / components,
                "force_rmse_mev_per_angstrom": 1000 * (squared / components) ** 0.5,
            }
        return {
            "energy_mae": energy / n,
            "force_mae": force / components,
            "force_rmse": (squared / components) ** 0.5,
            "num_structures": int(n),
            "num_force_components": int(components),
        }

    return {
        **{k: mean(v) for k, v in sums.items()},
        "total": mean(np.sum(list(sums.values()), axis=0)),
    }


def save(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def evaluate(model, args):
    ablation = args.model not in APPLICATION
    recipe = json.loads((CONFIGS / f"{args.model}.json").read_text())
    completed = recipe["training_config"]["epochs"]
    epoch = completed - 1
    directory = args.checkpoint or (
        args.weights / f"omol_{args.model}" / "checkpoints" / f"ckpt_epoch_{epoch}"
    )
    prefix, step = directory.name.rsplit("_", 1)
    params = load_model_params(directory.parent, prefix, int(step))
    shifts = np.full(119, np.nan)
    for number, energy in references(args.references).items():
        shifts[number] = energy
    predict = jax.jit(lambda p, b: energy_forces(model, p, b))
    output = args.output / args.model
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for split in ["val"] if ablation else args.splits:
        with ExitStack() as stack:
            data = Validation(args.data / split, model.cutoff)
            stack.callback(data.close)
            if ablation:
                if len(data) != 2762021:
                    raise ValueError("Expected complete OMol validation data")
                indices = np.sort(np.random.default_rng(0).choice(len(data), 138101, replace=False))
            else:
                indices = np.arange(len(data))
            indices = indices[: args.limit]
            count = len(indices)
            state = output / f"{split}.progress.json"
            settings = {
                "checkpoint": str(directory.resolve()),
                "size": count,
                "data": str((args.data / split).resolve()),
                "references": args.references.read_text(),
            }
            sums = {}
            if ablation:
                settings["metrics_version"] = 2
            if state.exists():
                saved = json.loads(state.read_text())
                if saved["settings"] != settings:
                    raise ValueError(
                        f"Different evaluation settings: choose another --output ({state})"
                    )
                sums = saved["sums"]
            done = int(sum(row[3] for row in sums.values()))
            if done < count:
                loader = DataLoader(
                    data,
                    idx=indices,
                    num_workers=args.workers,
                    batch_size=args.batch_size,
                    queue_batch_size=32,
                    max_queue_size=32,
                )
                stack.callback(loader.close)
                last = monotonic()
                for g in loader.start_epoch(None, to_gpu=False, skip_samples=done):
                    batch = graph_to_batch_fn(g)
                    energies, forces = jax.device_get(predict(params, batch))
                    accumulate(sums, g, batch, energies, forces, shifts, per_atom=ablation)
                    done += int(batch["graph_mask"].sum())
                    if monotonic() - last >= 60 or done == count:
                        print(f"{split}: {done:,}/{count:,}", flush=True)
                        save(state, {"settings": settings, "sums": sums})
                        last = monotonic()
            if done != count:
                raise ValueError(f"Incomplete evaluation: {done}/{count}")
            results[split] = metrics(sums)
            print(split, results[split]["total"], flush=True)
            save(output / f"{split}.json", results[split])
    if ablation and args.limit is None:
        save(args.output / f"{args.model}.json", results["val"]["total"])
    if set(results) == {"val", "neutral_val"} and args.limit is None:
        standard = results["val"]
        if (
            standard["total"]["num_structures"] != 2762021
            or results["neutral_val"]["total"]["num_structures"] != 27697
        ):
            raise ValueError("Expected complete OMol validation splits")
        combined = {k: standard[k] for k in ("biomolecules", "elytes", "metal_complexes", "total")}
        combined["neutral_organics"] = results["neutral_val"]["total"]
        save(args.output / f"{APPLICATION[args.model]}.json", combined)
