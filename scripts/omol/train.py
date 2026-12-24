"""Train an OMol-4M application or ablation model."""

import argparse
from pathlib import Path

from so3_mlff.training.train import train_model
from scripts.common.cuda import configure_libraries
from scripts.common.training import load_recipe
from scripts.omol.protocol import VARIANTS, training_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=VARIANTS)
    parser.add_argument("--data", type=Path, default=Path("data/omol"))
    parser.add_argument(
        "--references", type=Path, default=Path("data/omol/element_references.yaml")
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    configure_libraries()
    overrides = {} if args.seed is None else {"seed": args.seed}
    model, config, recipe = load_recipe(
        Path(__file__).parent / "configs" / f"{args.model}.json", overrides
    )
    output = args.output or Path("outputs/checkpoints") / f"omol_{args.model}"
    with training_data(
        args.data, args.references, model.cutoff, recipe["batch_size"], args.workers
    ) as (loaders, scales, metadata):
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
