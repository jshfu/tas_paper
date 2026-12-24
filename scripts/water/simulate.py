"""Run or resume one temperature of the water campaign."""

import argparse
from pathlib import Path

from scripts.spice.settings import BOX, CHECKPOINT
from scripts.water.protocol import simulate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
parser.add_argument("--checkpoint-prefix")
parser.add_argument("--checkpoint-step", type=int)
parser.add_argument("--box", type=Path, default=BOX)
parser.add_argument("--protocol", type=Path, help="Optional campaign params.json")
parser.add_argument(
    "--repeat",
    type=int,
    choices=(1, 2),
    help="Override replication along each axis (use 1 for the published 395-molecule cell)",
)
parser.add_argument("--temperature", type=float, default=298.15)
filters = parser.add_mutually_exclusive_group()
filters.add_argument("--no-splines", dest="radial_filters", action="store_const", const="direct")
filters.add_argument(
    "--cutoff-splines", dest="radial_filters", action="store_const", const="cutoff"
)
parser.add_argument("--nvt-steps", type=int)
parser.add_argument("--npt-steps", type=int)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
if args.radial_filters is None:
    direct = args.checkpoint.name == "so3former_les" and args.temperature in (
        277.15,
        313.15,
        333.15,
    )
    args.radial_filters = "direct" if direct else "legacy"
simulate(
    args.checkpoint,
    args.box,
    args.protocol,
    args.output
    or Path("outputs/trajectories/water") / args.checkpoint.name / f"{args.temperature:.2f}K",
    args.temperature,
    args.nvt_steps,
    args.npt_steps,
    args.checkpoint_prefix,
    args.checkpoint_step,
    args.repeat,
    radial_filters=args.radial_filters,
)
