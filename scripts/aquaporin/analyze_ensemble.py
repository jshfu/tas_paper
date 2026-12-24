"""Compute membrane disagreement and SPICE calibration for all five seeds."""

import argparse
from pathlib import Path

from scripts.aquaporin.ensemble import analyze

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path("data"))
parser.add_argument("--ensemble", type=Path, default=Path("outputs/md/aquaporin/ensemble"))
args = parser.parse_args()
analyze(args.data, args.ensemble)
