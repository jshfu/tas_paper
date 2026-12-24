"""Supplementary AQP1 disagreement and held-out force-error plot."""

import itertools
import json

import numpy as np
from matplotlib import pyplot as plt

from scripts.aquaporin.chemical_groups import CHARGE
from scripts.aquaporin.ensemble import EV_TO_KCAL_MOL, MIN_GROUP
from scripts.common.units import FORCE_UNIT

MEDIAN_COLOR = "#1b7f72"
P99_COLOR = "#b7e0da"
MIN_BIN = 50


def _group_scale(report: dict, name: str) -> tuple[float, float]:
    block = report["groups"].get(name)
    if block is None or block.get("used_global") or block.get("scale_median") is None:
        block = report["global"]
    median = float(block["scale_median"])
    tail = block.get("scale_p99")
    return median, float(tail if tail is not None else median)


def _style_ticks(axis, names: list[str], counts: list[int], charge: dict) -> None:
    labels = []
    for name, count in zip(names, counts):
        sign = charge.get(name)
        labels.append(f"{name} ({sign})  ({count})" if sign else f"{name}  ({count})")
    axis.set_yticks(np.arange(len(names)), labels)
    for tick, name in zip(axis.get_yticklabels(), names):
        if charge.get(name) == "+":
            tick.set_color("#9b2335")
        elif charge.get(name) == "−":
            tick.set_color("#1d4e89")


def _bars(axis, medians, tails, title: str, xlabel: str, xmax: float) -> None:
    y = np.arange(len(medians))
    axis.barh(y, tails, color=P99_COLOR)
    axis.barh(y, medians, color=MEDIAN_COLOR)
    axis.set_xlim(0, xmax)
    axis.set_title(title)
    axis.set_xlabel(xlabel)


def _curve(ensemble: np.ndarray, true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positive = (ensemble > 0) & (true > 0)
    ensemble = ensemble[positive]
    true = true[positive]
    low = max(float(np.quantile(ensemble, 0.001)), 1e-4)
    high = float(np.quantile(ensemble, 0.999))
    edges = np.logspace(np.log10(low), np.log10(high), 19)
    centers = np.sqrt(edges[:-1] * edges[1:])
    median = np.full(centers.size, np.nan)
    for index, (left, right) in enumerate(itertools.pairwise(edges)):
        if index < len(centers) - 1:
            chosen = (ensemble >= left) & (ensemble < right)
        else:
            chosen = (ensemble >= left) & (ensemble <= right)
        if int(chosen.sum()) < MIN_BIN:
            continue
        median[index] = float(np.median(true[chosen]))
    keep = np.isfinite(median)
    return centers[keep], median[keep]


def _scatter(axis, ensemble: np.ndarray, true: np.ndarray, report: dict):
    shown = (ensemble > 0) & (true > 0) & np.isfinite(ensemble) & np.isfinite(true)
    finite = np.concatenate([ensemble[shown], true[shown]])
    low = max(float(np.quantile(finite, 0.001)), 1e-3)
    high = float(np.quantile(finite, 0.999)) * 1.15
    limits = (low, high)
    image = axis.hexbin(
        ensemble[shown],
        true[shown],
        gridsize=60,
        bins="log",
        xscale="log",
        yscale="log",
        mincnt=1,
        cmap="magma_r",
        linewidths=0,
        extent=np.log10((low, high, low, high)),
    )
    centers, median = _curve(ensemble, true)
    axis.plot(centers, median, color=MEDIAN_COLOR, lw=2.2, label="binned median")
    axis.plot(limits, limits, color="black", lw=1.0, label="y = x")
    names = sorted(
        name
        for name, block in report["groups"].items()
        if block["true"]["n_atoms"] >= MIN_GROUP and block["ensemble"]["median"]
    )
    colors = {name: plt.colormaps["tab20"](index % 20) for index, name in enumerate(names)}
    factor = EV_TO_KCAL_MOL
    for name in names:
        block = report["groups"][name]
        axis.scatter(
            [block["ensemble"]["median"] * factor],
            [block["true"]["median"] * factor],
            s=36,
            color=colors[name],
            edgecolors="black",
            linewidths=0.3,
            zorder=4,
            label=name,
        )
    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.set_box_aspect(1)
    axis.set_xlabel(f"Ensemble disagreement $s_i$ ({FORCE_UNIT})")
    axis.set_ylabel(f"Mean force error $e_i$ ({FORCE_UNIT})")
    axis.set_title("SPICE test, heavy atoms")
    positive = shown
    log_x = np.log(ensemble[positive])
    log_y = np.log(true[positive])
    correlation = float(np.corrcoef(log_x, log_y)[0, 1])
    scale = float(np.median(true[shown]) / np.median(ensemble[shown]))
    axis.text(
        0.03,
        0.97,
        f"median scale {scale:.2f}\nlog corr {correlation:.2f}",
        transform=axis.transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2},
    )
    return image


def _frequency_panel(axis, y, fractions, xlabel: str, title: str, color: str) -> None:
    plotted = [value if value > 0 else np.nan for value in fractions]
    axis.barh(y, plotted, color=color)
    axis.set_xscale("log")
    axis.set_xlim(0.005, 100)
    for y_position, value in zip(y, fractions):
        if value == 0:
            axis.text(0.006, y_position, "none", va="center", color="#666666", fontsize=8)
    axis.set_xlabel(xlabel)
    axis.set_title(title)


def render(ensemble_dir, frequency, out):
    report = json.loads((ensemble_dir / "calibration.json").read_text())
    if report["seeds"] != list(range(5)):
        raise ValueError("Expected Small seeds 0 through 4")
    rows = report["membrane"]
    names = sorted(rows, key=lambda name: rows[name]["median"])
    medians = [rows[name]["median"] * EV_TO_KCAL_MOL for name in names]
    tails = [rows[name]["p99"] * EV_TO_KCAL_MOL for name in names]
    counts = [rows[name]["n_atoms"] for name in names]
    spice = json.loads(frequency.read_text())
    n_spice = spice["count"]
    fractions = [100 * spice["groups"].get(name, 0) / n_spice for name in names]
    scales = [_group_scale(report, name) for name in names]
    corrected_medians = np.asarray(medians) * np.array(scales)[:, 0]
    corrected_tails = np.asarray(tails) * np.array(scales)[:, 1]
    xmax = 1.02 * max(max(tails), max(corrected_tails))
    with np.load(ensemble_dir / "heavy_atoms.npz") as atoms:
        ensemble = atoms["disagreement"] * EV_TO_KCAL_MOL
        true = atoms["error"] * EV_TO_KCAL_MOL
    fig = plt.figure(figsize=(13.6, 12.2))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.7, 1.15], hspace=0.32, wspace=0.22)
    top_left = fig.add_subplot(grid[0, 0])
    top_mid = fig.add_subplot(grid[0, 1], sharey=top_left)
    top_right = fig.add_subplot(grid[0, 2], sharey=top_left)
    xlabel = FORCE_UNIT + "\nsolid = median, pale = 99th percentile"
    _bars(top_left, medians, tails, "Ensemble disagreement", xlabel, xmax)
    _frequency_panel(
        top_mid,
        np.arange(len(names)),
        fractions,
        f"% of conformers (n={n_spice:,})",
        "SPICE conformers",
        "#4c78a8",
    )
    _bars(
        top_right,
        corrected_medians,
        corrected_tails,
        "Estimated error\nensemble × SPICE-test scale",
        xlabel,
        xmax,
    )
    _style_ticks(top_left, names, counts, CHARGE)
    for axis in (top_mid, top_right):
        axis.tick_params(labelleft=False)
    scatter = fig.add_subplot(grid[1, 1])
    image = _scatter(scatter, ensemble, true, report)
    fig.colorbar(image, ax=scatter, fraction=0.046, pad=0.04, label="atoms per bin")
    handles, labels = scatter.get_legend_handles_labels()
    legend_axis = fig.add_subplot(grid[1, 2])
    legend_axis.axis("off")
    legend_axis.legend(handles, labels, loc="center left", fontsize=8, frameon=False, ncol=2)
    out.mkdir(exist_ok=True, parents=True)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"aqp_error_analysis.{suffix}", dpi=160, bbox_inches="tight")
    plt.close(fig)
