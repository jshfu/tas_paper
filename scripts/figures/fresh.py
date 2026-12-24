"""Render selected new measurements alongside the published companion panels."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "topics",
        nargs="+",
        choices=(
            "scaling",
            "transfer",
            "molecular",
            "application",
            "spice",
            "water",
            "liquids",
        ),
    )
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--published-times",
        action="store_true",
        help="Use paper timings for transfer, application and SPICE",
    )
    args = parser.parse_args()
    topics = set(args.topics)
    root = args.root
    results = root / "results"
    out = root / "fresh/figures"
    timings = None if args.published_times else root / "benchmarks/transfer"
    if topics & {"scaling", "transfer", "molecular"}:
        from scripts.figures.figure1 import figure

        figure(
            results / "omol" if "scaling" in topics else Path("results/omol"),
            Path("results/so3lr"),
            out / "main_figure",
            evaluation=root / "so3lr/evaluation" if "transfer" in topics else None,
            benchmarks=timings if "transfer" in topics else None,
            molecular=root / "so3lr/molecular" if "molecular" in topics else None,
        )
    if "application" in topics:
        from scripts.omol.application import application

        application(
            Path("results/omol"), out / "omol", root / "omol/evaluation", timings
        )
    if topics & {"spice", "water", "liquids"}:
        from scripts.figures.figure3 import (
            render_series,
            update_scores,
            update_timings,
            update_water,
        )

        series = json.loads(Path("results/spice/series.json").read_text())
        if "spice" in topics:
            update_scores(series, root / "spice/scores")
            if not args.published_times:
                update_timings(series, root / "spice/benchmarks/inference.json")
        if "water" in topics:
            update_water(series, None, results / "water")
        liquids = results if "liquids" in topics else Path("results")
        (out / "spice").mkdir(parents=True, exist_ok=True)
        render_series(out / "spice", series, liquids / "liquids/so3former_les.csv")


if __name__ == "__main__":
    main()
