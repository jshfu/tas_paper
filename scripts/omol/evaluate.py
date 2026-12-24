"""Evaluate one OMol SO3Former EMA on validation structures."""

import argparse
from pathlib import Path

import jax

from scripts.common.cuda import configure_libraries
from scripts.common.training import load_recipe
from scripts.omol.protocol import VARIANTS, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*VARIANTS, "mace"))
    parser.add_argument("--data", type=Path, default=Path("data/omol"))
    parser.add_argument(
        "--references", type=Path, default=Path("data/omol/element_references.yaml")
    )
    parser.add_argument("--weights", type=Path, default=Path("data/checkpoints"))
    parser.add_argument("--checkpoint", type=Path, help="Specific Orbax checkpoint directory")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("val", "neutral_val"),
        default=["neutral_val", "val"],
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=Path("outputs/omol/evaluation"))
    args = parser.parse_args()
    configure_libraries()
    if args.batch_size is None:
        args.batch_size = (
            32 if args.model.startswith("mace") or args.model.endswith("_wide") else 128
        )
    if args.model == "mace":
        from scripts.omol.mace import evaluate as score_mace

        if args.limit or args.checkpoint or len(args.splits) != 2:
            parser.error("MACE requires the release weights and both complete splits")
        return score_mace(args)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    model, _, _ = load_recipe(Path(__file__).parent / "configs" / f"{args.model}.json")
    with jax.default_matmul_precision("highest"):
        evaluate(model, args)


if __name__ == "__main__":
    main()
