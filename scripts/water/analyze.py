"""Analyze one NPT trajectory or all five temperatures for a Figure 3 model."""

import argparse
import json
from pathlib import Path

from scripts.spice.settings import (
    SMALL_CAMPAIGNS,
    SMALL_CHECKPOINTS,
    TRAJECTORY,
    WATER_ANALYSIS,
)
from scripts.water.analysis import summarize, water_properties

parser = argparse.ArgumentParser(description=__doc__)
source = parser.add_mutually_exclusive_group()
source.add_argument("--trajectory", type=Path, default=TRAJECTORY)
source.add_argument("--campaign", type=Path, help="Model directory containing temperature folders")
parser.add_argument("--references", type=Path, default=Path("data/figures/spice.json"))
parser.add_argument("--output", type=Path, help="JSON file, or output directory for --campaign")
args = parser.parse_args()


def save(path, result):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        path,
        "Density (g/cm³): {density_g_cm3:.6f}, block SD {block_sd:.6f}, SE {standard_error:.6f}".format(
            **result
        ),
        flush=True,
    )


if args.campaign:
    model = args.campaign.name
    # The seed-0 checkpoint omits the seed suffix used in the results.
    if model == SMALL_CHECKPOINTS[0]:
        model = SMALL_CAMPAIGNS[0]
    if model not in (*SMALL_CAMPAIGNS, "so3former_medium", "so3former_les"):
        parser.error("Expected a Figure 3 water model directory")
    out = args.output or Path("outputs/results/water") / model
    for t, viscosity in json.loads(args.references.read_text())["viscosity_Pa_s"].items():
        path = args.campaign / f"{float(t):.2f}K/npt.h5"
        save(out / f"{float(t):.2f}K.json", water_properties(path, model, float(t), viscosity))
else:
    save(args.output or WATER_ANALYSIS, summarize(args.trajectory))
