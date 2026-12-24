"""Reproduce the computational figures and tables from one set of measurements."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")


def figure1(results, out):
    from scripts.figures.figure1 import figure

    figure(results / "omol", results / "so3lr", out / "figures/main_figure")


def figure2(results, out):
    from scripts.omol.application import application

    application(results / "omol", out / "figures/omol")


def figure3(results, out):
    from scripts.figures.figure3 import render_series

    folder = out / "figures/spice"
    folder.mkdir(parents=True, exist_ok=True)
    series = json.loads((results / "spice/series.json").read_text())
    render_series(folder, series, results / "liquids/so3former_les.csv")


def figure4(results, out):
    from scripts.figures.figure4 import render

    render(results / "aquaporin", Path("assets/aquaporin-cutaway.pdf"), out / "figures/aquaporin")


def si(results, out):
    from matplotlib import rc_context

    from scripts.aquaporin import ensemble_plot, spatial_ensemble, water_tracks
    from scripts.benchmarks import figures
    from scripts.omol import nodewise, scaling, tables
    from scripts.so3lr.tables import transfer_table
    from scripts.spice import tables as spice

    omol = out / "figures/omol"
    main = out / "figures/main_figure"
    for folder in (main, omol):
        folder.mkdir(parents=True, exist_ok=True)
    node = json.loads((results / "omol/nodewise.json").read_text())
    nodewise.plot_scaling(
        node,
        omol,
        highlight_tas=True,
        legend_pictograms=True,
        timing_error_bars=False,
        connect_narrow_tas=True,
    )
    tables.node_table(node, omol)
    tables.application_table(results / "omol", omol)
    transfer_table(results / "so3lr", main)
    records = scaling.measurements(results / "omol")
    for family in ("esen", "visnet", "mace", "so3former"):
        scaling.hyperparameters(omol, family, records)
    with rc_context():
        scaling.tas_comparison(results / "omol", omol)
    costs = out / "figures/si/benchmarks"
    with rc_context():
        scaling.costs(costs, records)
    figures.render(results / "benchmarks/spice.json", costs)
    spice.render(results, out)
    aqp = results / "aquaporin"
    plots = out / "figures/si/aquaporin"
    with rc_context():
        water_tracks.render(aqp, plots)
    ensemble_plot.render(aqp, aqp / "groups.json", plots)
    spatial_ensemble.render(aqp, plots)


TARGETS = {fn.__name__: fn for fn in (figure1, figure2, figure3, figure4, si)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["all", *TARGETS], nargs="?", default="all")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.results.resolve()):
        parser.error("Choose an output directory outside the input results")
    from matplotlib import rc_context

    for name, render in TARGETS.items():
        if args.target in ("all", name):
            print(f"{name}: {args.results} -> {args.output}", flush=True)
            with rc_context():
                render(args.results, args.output)


if __name__ == "__main__":
    main()
