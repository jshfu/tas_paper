"""Evaluate one epoch-40 transfer model on QUID or QVib."""

import argparse
from pathlib import Path

from scripts.so3lr.molecular import run
from scripts.so3lr.protocol import VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=["quid", "qvib"])
    parser.add_argument("model", choices=(*VARIANTS, "so3lr"))
    parser.add_argument(
        "--reference",
        type=Path,
        help="Directory with qvib_data.h5 (defaults to --data)",
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("data/checkpoints"))
    parser.add_argument("--output", type=Path, default=Path("outputs/so3lr/molecular"))
    args = parser.parse_args()
    run(
        args.test,
        args.data,
        args.weights / f"so3lr_{args.model}"
        if args.model != "so3lr"
        else (args.weights / "so3lr_release" if args.test == "quid" else None),
        args.output / args.test / f"{args.model}.json",
        args.reference,
    )


if __name__ == "__main__":
    main()
