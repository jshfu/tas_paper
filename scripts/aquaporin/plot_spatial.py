"""Compare calibrated ensemble errors and SPICE coverage in AQP1."""

import argparse
from pathlib import Path

from scripts.aquaporin.spatial_ensemble import collect

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path("data/md/aquaporin"))
parser.add_argument("--ensemble", type=Path, default=Path("outputs/md/aquaporin/ensemble"))
parser.add_argument("--frequency", type=Path, default=Path("outputs/spice/analysis/groups.json"))
parser.add_argument("--output", type=Path, default=Path("outputs/results/aquaporin"))
args = parser.parse_args()
collect(args.data, args.ensemble, args.frequency, args.output)
