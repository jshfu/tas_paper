"""Run SPICE LES molecular liquids and the shared gas batch, or replay phase samples."""

import argparse
from pathlib import Path

from scripts.liquids.protocol import simulate, summarize

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, default=Path("data/checkpoints/so3former_les"))
parser.add_argument("--initial", type=Path, default=Path("data/md/liquids/initial"))
parser.add_argument("--output", type=Path)
parser.add_argument("--phase", choices=("both", "gas", "liquid"), default="both")
parser.add_argument("--fluid", help="One compound directory for the liquid phase")
filters = parser.add_mutually_exclusive_group()
filters.add_argument(
    "--no-splines",
    dest="use_splines",
    action="store_false",
    help="Evaluate radial filters directly in both phases (paper default)",
)
filters.add_argument(
    "--cutoff-splines",
    dest="use_splines",
    action="store_true",
    help="Tabulate radial filters to the model cutoff",
)
parser.set_defaults(use_splines=False)
parser.add_argument("--summarize", type=Path, help="Read saved phase samples instead of running MD")
parser.add_argument("--optimization-steps", type=int, default=1000)
parser.add_argument("--equilibration-steps", type=int, default=5000)
parser.add_argument("--production-steps", type=int, default=300000)
parser.add_argument("--sample-interval", type=int, default=100)
args = parser.parse_args()
if args.summarize:
    summarize(args.summarize, args.output or Path("outputs/results/liquids/so3former_les.csv"))
else:
    if args.fluid and args.phase != "liquid":
        parser.error("--fluid requires --phase liquid; gas uses all 39 compounds together")
    if (
        min(args.optimization_steps, args.equilibration_steps) < 0
        or not 1 <= args.sample_interval <= args.production_steps
    ):
        parser.error("Invalid MD step counts or sample interval")
    simulate(
        args.checkpoint,
        args.initial,
        args.output or Path("outputs/trajectories/liquids"),
        args.phase,
        args.fluid,
        use_splines=args.use_splines,
        optimization_steps=args.optimization_steps,
        equilibration_steps=args.equilibration_steps,
        production_steps=args.production_steps,
        sample_interval=args.sample_interval,
    )
