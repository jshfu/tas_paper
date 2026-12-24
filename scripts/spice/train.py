"""Train a SPICE model from scratch or resume its checkpoint directory."""

import argparse
from contextlib import ExitStack
from pathlib import Path

from so3_mlff.training.train import train_model
from scripts.common.training import load_recipe
from scripts.spice.dataset import get_spice_dset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model",
        nargs="?",
        choices=sorted(p.stem for p in Path("scripts/spice/configs").glob("*.json")),
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/spice"),
        help="SPICE root containing SPICE.aselmdb and energy_shifts.json",
    )
    parser.add_argument(
        "--num_workers", type=int, default=4, help="Loader processes; 0 reads in-process"
    )
    parser.add_argument("--output", "--checkpoint_dir", dest="checkpoint_dir", type=Path)
    parser.add_argument("--wandb", action="store_true", help="Log training and EMA metrics to W&B")
    parser.add_argument(
        "--max-steps", "--max_steps", type=int, help="Stop after this many total optimizer steps"
    )
    parser.add_argument(
        "--stop-after-epochs",
        type=int,
        help="Stop at a completed epoch without changing the schedule",
    )
    options = {
        "seed": int,
        "epochs": int,
        "batch_size": int,
        "learning_rate": float,
        "ema_decay": float,
    }
    for name, kind in options.items():
        parser.add_argument("--" + name, type=kind)
    args = parser.parse_args()
    if bool(args.model) == bool(args.config):
        parser.error("Provide a model name or --config")
    args.config = args.config or Path("scripts/spice/configs") / f"{args.model}.json"
    suffix = f"_seed{args.seed}" if args.seed else ""
    args.checkpoint_dir = args.checkpoint_dir or Path("outputs/checkpoints") / (
        args.config.stem + suffix
    )
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max_steps must be positive")
    overrides = {k: vars(args)[k] for k in options if vars(args)[k] is not None}
    model, config, training = load_recipe(args.config, overrides)
    database = args.data / "SPICE.aselmdb"
    if not database.is_file():
        parser.error(
            f"Missing {database}; run python -m scripts.spice.prepare --data {args.data} --xyz PATH first"
        )
    with ExitStack() as stack:
        log_metrics = None
        if args.wandb:
            import wandb

            run = stack.enter_context(wandb.init(config={"model": config, **training}))
            log_metrics = run.log
        loaders, scales, metadata = stack.enter_context(
            get_spice_dset(
                database,
                args.data / "energy_shifts.json",
                model,
                training["batch_size"],
                args.num_workers,
            )
        )
        train_model(
            model,
            config,
            loaders,
            args.checkpoint_dir,
            training,
            scales=scales,
            dataset_metadata=metadata,
            log_metrics=log_metrics,
            max_steps=args.max_steps,
            stop_after_epochs=args.stop_after_epochs,
        )


if __name__ == "__main__":
    main()
