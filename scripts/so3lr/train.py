"""Fit a SO3LR transfer model through the 40-epoch evaluation point."""

import argparse
from pathlib import Path

from so3_mlff.training.train import train_model
from scripts.so3lr.protocol import VARIANTS, build, training_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=VARIANTS)
    parser.add_argument("--data", type=Path, default=Path("data/so3lr/so3lr_train_fixed.h5"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    model, config, recipe = build(args.model)
    if args.seed is not None:
        recipe["seed"] = args.seed
    output = args.output or Path("outputs/checkpoints") / f"so3lr_{args.model}"
    with training_data(args.data, args.workers) as (loaders, scales, metadata):
        train_model(
            model,
            config,
            loaders,
            output,
            recipe,
            scales=scales,
            dataset_metadata=metadata,
            max_steps=args.max_steps,
        )


if __name__ == "__main__":
    main()
