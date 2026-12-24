"""Rebuild SPICE supplementary tables and the subset error figure."""

import argparse
from pathlib import Path

from scripts.spice.tables import collect

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path("data"))
parser.add_argument("--output", type=Path, default=Path("outputs"))
args = parser.parse_args()
collect(args.data, args.output / "spice/scores", args.output / "results/spice")
