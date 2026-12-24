"""Time one OMol or SO3LR checkpoint on the periodic water system."""

import argparse
import json
from pathlib import Path

import jax
from ase.io import read

from scripts.benchmarks.inference import OMOL_ESEN, benchmark
from scripts.common.cuda import configure_libraries
from scripts.omol.protocol import VARIANTS as OMOL
from scripts.so3lr.protocol import VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    keys = [
        "so3lr_release",
        "omol_mace",
        *OMOL_ESEN,
        *(f"omol_{v}" for v in OMOL),
        *(f"so3lr_{v}" for v in VARIANTS),
    ]
    parser.add_argument("model", choices=keys)
    parser.add_argument(
        "--energy-only", action="store_true", help="Time the OMol energy forward pass."
    )
    parser.add_argument(
        "--checkpoint-neighbors",
        action="store_true",
        help="Apply the OMol eSEN checkpoint neighbor limit instead of the full cutoff graph.",
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, help="Override the checkpoint root")
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmarks/transfer"))
    args = parser.parse_args()
    if args.model in OMOL_ESEN and OMOL_ESEN[args.model].direct_forces:
        args.checkpoint_neighbors = True
    if args.energy_only:
        args.output /= "energy"
    if args.checkpoint_neighbors:
        if args.model not in OMOL_ESEN:
            parser.error("--checkpoint-neighbors requires an OMol eSEN reference model")
        args.output /= "checkpoint_neighbors"
    configure_libraries()
    if len(jax.devices()) != 1:
        parser.error("Select a single device with CUDA_VISIBLE_DEVICES")
    application = args.model in ("omol_small", "omol_medium", "omol_large", "omol_mace", *OMOL_ESEN)
    repeats = 6 if application and not args.energy_only else 8
    water = read(args.data / "md/water/initial_coordinates.xyz", index=0)
    if len(water) != 1185 or not water.pbc.all():
        raise ValueError("Expected the periodic 1,185-atom water cell")
    with jax.default_matmul_precision("highest"):
        result = benchmark(
            (args.weights or args.data / "checkpoints") / args.model,
            water.repeat((repeats, 1, 1)),
            key=args.model,
            checkpoint_neighbors=args.checkpoint_neighbors,
            energy_only=args.energy_only,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{args.model}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        args.model,
        result["device"],
        result["edges"],
        "edges",
        result["median_us_per_atom"],
        "µs/atom",
    )


if __name__ == "__main__":
    main()
