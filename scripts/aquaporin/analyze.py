"""Measure permeability, complete passages and pore hydration from AQP1 trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.aquaporin.protocol import Sites
from scripts.aquaporin.transport import analyze, paired, passage_estimate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--initial", type=Path, default=Path("data/md/aquaporin/initial"))
parser.add_argument("--trajectories", type=Path, default=Path("outputs/trajectories/aquaporin"))
parser.add_argument("--output", type=Path, default=Path("outputs/results/aquaporin"))
parser.add_argument("--method", choices=("charmm36m", "so3former_small"))
args = parser.parse_args()
sites = Sites.load(args.initial)
_, phosphorus, oxygen = sites.groups()
markers = sites.pore_markers()
for offset in (1, 2):
    hydrogen = oxygen + offset
    if not np.all((sites.numbers[hydrogen] == 1) & (sites.resindices[hydrogen] == sites.resindices[oxygen])):
        raise ValueError("Expected contiguous O,H,H water sites")
args.output.mkdir(parents=True, exist_ok=True)
for method in [args.method] if args.method else ["charmm36m", "so3former_small"]:
    results = {}
    for direction, sign in (("down", -1), ("up", 1)):
        results[direction] = analyze(
            args.trajectories / method / direction,
            method,
            sign,
            phosphorus,
            oxygen,
            markers,
            args.output / f"{method}_{direction}.npz",
        )
        print(method, direction, results[direction], flush=True)
    results["paired"] = paired(results["up"], results["down"])
    results["complete_passage_estimate"] = passage_estimate(args.output, method, results)
    print(method, results["paired"], flush=True)
    (args.output / f"{method}.json").write_text(json.dumps(results, indent=2) + "\n")
