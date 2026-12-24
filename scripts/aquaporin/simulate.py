"""Run or resume one pressure-driven aquaporin-1 trajectory."""

import argparse
from pathlib import Path

from scripts.aquaporin.protocol import simulate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--method", choices=("so3former_small", "charmm36m"), required=True)
parser.add_argument("--direction", choices=("up", "down"), required=True)
parser.add_argument("--psf", type=Path, help="Original AQP1 PSF (CHARMM36m only)")
parser.add_argument("--initial", type=Path, default=Path("data/md/aquaporin/initial"))
parser.add_argument("--checkpoint", type=Path, default=Path("data/checkpoints/so3former_small"))
parser.add_argument(
    "--output",
    type=Path,
    default=Path("outputs/trajectories/aquaporin"),
    help="Parent directory for METHOD/DIRECTION",
)
parser.add_argument("--steps", type=int, default=5_000_000)
parser.add_argument("--platform", choices=("CUDA", "CPU"), default="CUDA", help="OpenMM platform")
args = parser.parse_args()
if args.method == "charmm36m" and args.psf is None:
    parser.error("--psf is required for CHARMM36m; the PSF is not distributed")
if args.steps < 1:
    parser.error("--steps must be positive")
simulate(
    args.initial,
    args.output / args.method / args.direction,
    args.method,
    args.direction,
    args.steps,
    args.checkpoint,
    args.platform,
    args.psf,
)
