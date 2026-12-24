"""Collect new SPICE and water measurements for Figure 3."""

import argparse
from pathlib import Path

from scripts.figures.figure3 import collect

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path("data"))
parser.add_argument("--output", type=Path, default=Path("outputs/results/spice"))
parser.add_argument(
    "--predictions",
    type=Path,
    default=Path("outputs/spice/scores"),
    help="Directory of per-model test scores from scripts.spice.evaluate",
)
parser.add_argument(
    "--benchmark",
    type=Path,
    default=Path("outputs/spice/benchmarks/inference.json"),
    help="Complete scripts.benchmarks.spice JSON report",
)
water = parser.add_mutually_exclusive_group()
water.add_argument("--water", type=Path, help="Recompute water properties from NPT trajectories")
water.add_argument(
    "--water-analysis", type=Path, help="Use scripts.water.analyze --campaign results"
)
args = parser.parse_args()
collect(
    args.data,
    args.output,
    predictions=args.predictions,
    timings=args.benchmark,
    water=args.water,
    water_analysis=None if args.water else args.water_analysis or Path("outputs/results/water"),
)
