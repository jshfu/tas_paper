"""Pool Cartesian force errors across the full GeMS crambin set."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from so3_mlff.data.loader import DataLoader
from so3_mlff.model.io import load_model_params
from so3_mlff.predict import energy_forces
from so3_mlff.utils.batch import graph_to_batch_fn
from scripts.so3lr.protocol import CHECKPOINT, EPOCHS, VARIANTS, Crambin, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*VARIANTS, "release"))
    parser.add_argument("--data", type=Path, default=Path("data/so3lr/test/gems_crambin.xyz"))
    parser.add_argument("--weights", type=Path, default=Path("data/checkpoints"))
    parser.add_argument("--output", type=Path, default=Path("outputs/so3lr/evaluation"))
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.model == "release":
        from scripts.models.so3lr_release import load_release

        potential, _ = load_release(args.weights / "so3lr_release")
        predict = jax.jit(lambda b: potential(b)[1])
    else:
        model, _, _ = build(args.model)
        params = load_model_params(
            args.weights / f"so3lr_{args.model}" / "checkpoints", ckpt_step=CHECKPOINT
        )
        predict = jax.jit(lambda b: energy_forces(model, params, b)[1])
    dataset = Crambin(args.data, 4.5)
    if len(dataset) != 5624:
        raise ValueError("Expected 5,624 GeMS crambin fragments")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=0,
        graph_to_batch_fn=graph_to_batch_fn,
    )
    n = count = 0
    squared = 0.0
    try:
        with jax.default_matmul_precision("highest"):
            for batch in loader.start_epoch(None):
                pred = np.asarray(predict(batch), float)
                diff = (pred - batch["forces"])[batch["node_mask"]]
                squared += np.sum(diff**2)
                count += diff.size
                n += int(batch["graph_mask"].sum())
    finally:
        loader.close()
    if n != len(dataset) or not np.isfinite(squared):
        raise ValueError("Incomplete evaluation or nonfinite predictions")
    result = {
        "model": args.model,
        "epoch": None if args.model == "release" else EPOCHS,
        "structures": n,
        "components": count,
        "force_rmse_mev_per_angstrom": 1000 * np.sqrt(squared / count),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{args.model}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
