"""SPICE accuracy, water properties and molecular liquid comparisons."""

import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from ase import units
from ase.io import read
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator
from scipy.spatial.transform import Rotation

from scripts.common.drawing import (
    FIGURE_AXES_RC,
    TAS_COLOR,
    draw_projected_molecule,
)
from scripts.download import upstream
from scripts.spice.literature import FORCE_MAE
from scripts.spice.settings import SMALL_CAMPAIGNS, SMALL_CHECKPOINTS

# Coordinates in points, measured from the top left of the printed figure.
WIDTH = 536
ROW_HEIGHT = 132
TOP = 49
BOTTOM = TOP + ROW_HEIGHT + 56
HEIGHT = BOTTOM + ROW_HEIGHT + 29
COLUMN_WIDTH = 138
COLUMNS = (33, 211, 389)
INK = "#263542"
MUTED = "#536374"
SHORT = "#5392BA"
CORAL = "#D45C4C"
PURPLE = "#79549D"
EXPERIMENT = "#414D57"
WATER = {
    "so3former_s": ("SO3Former S", SHORT, "o", "-"),
    "so3former_m": ("SO3Former M", TAS_COLOR, "o", "-"),
    "mace_off": ("MACE-OFF23 M", "#BC8734", "^", "--"),
    "so3former_les": ("SO3Former-LES", CORAL, "o", "-"),
    "mace_les_off": ("MACELES-OFF", PURPLE, "v", "--"),
    "experiment": ("Experiment", EXPERIMENT, "D", (0, (2, 1.5))),
}


# Entries run left to right within each legend row. Panel a uses size as
# well as colour to distinguish variants within each connected series.
TOP_ROW = {
    "so3former_s": WATER["so3former_s"],
    "so3former_m": WATER["so3former_m"],
    "so3former_l": ("SO3Former L", "#074D48", "o", "-"),
    "mace_off_s": ("MACE-OFF23 S", "#DEB975", "^", "--"),
    "mace_off_m": WATER["mace_off"],
    "mace_off_l": ("MACE-OFF23 L", "#865011", "^", "--"),
    "so3krates": ("SO3krates", "#AF476C", "s", "none"),
    "so3former_les": WATER["so3former_les"],
    "mace_les_off": WATER["mace_les_off"],
    "esen_s": ("eSEN 3.2M", "#96A548", "D", "-"),
    "esen_l": ("eSEN 6.5M", "#596B22", "D", "-"),
    "experiment": WATER["experiment"],
}
SERIES = [
    ("so3former_s", "so3former_m", "so3former_l"),
    ("mace_off_s", "mace_off_m", "mace_off_l"),
    ("esen_s", "esen_l"),
]


def marker_size(key):
    if key.endswith("_s"):
        return 4.7
    if key.endswith("_l"):
        return 6.8
    return 5.8


def shared_legend(fig):
    # Matplotlib fills multi-column legends down each column.
    keys = list(TOP_ROW)
    columns = len(keys) // 2
    handles = []
    for pair in zip(keys[:columns], keys[columns:], strict=True):
        for key in pair:
            name, color, marker, ls = TOP_ROW[key]
            handles.append(
                Line2D(
                    [],
                    [],
                    label=name,
                    color=color,
                    ls=ls,
                    marker=marker,
                    ms=0.84 * marker_size(key),
                    mec="white",
                    mew=0.35,
                    lw=1,
                )
            )
    labels = [handle.get_label() for handle in handles]
    handles[0] = (Patch(facecolor=SHORT, alpha=0.25, edgecolor="none"), handles[0])
    fig.legend(
        handles=handles,
        labels=labels,
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.5, 1 - 13 / HEIGHT),
        ncol=columns,
        fontsize=7.3,
        handlelength=2,
        columnspacing=2.3,
        handletextpad=0.45,
        labelspacing=0.45,
    )


def label(fig, x, y, string, *, size=8, weight="normal", color=INK, align="left"):
    fig.text(
        x / WIDTH,
        1 - y / HEIGHT,
        string,
        va="center",
        ha=align,
        fontsize=size,
        weight=weight,
        color=color,
    )


def axes(fig, x, top, width, height):
    return fig.add_axes([x / WIDTH, 1 - (top + height) / HEIGHT, width / WIDTH, height / HEIGHT])


def chart(fig, letter, title, x, top, width, height, *, pad=14):
    ax = axes(fig, x, top, width, height)
    label(fig, x - 25, top - pad, letter, size=10, weight="bold")
    label(fig, x + width / 2, top - pad, title, size=8.8, weight="bold", align="center")
    ax.grid(axis="y", color="#E1E6E9", linewidth=0.48)
    ax.set_axisbelow(True)
    ax.tick_params(pad=2)
    return ax


def scene(fig, bounds, numbers, coords):
    """Fit the same shaded balls and sticks as Figure 1 to a physical rectangle."""
    x, y, w, h = bounds
    ax = axes(fig, x, y, w, h)
    span = np.ptp(coords[:, :2], axis=0)
    center = (coords[:, :2].min(axis=0) + coords[:, :2].max(axis=0)) / 2
    scale = min(w / (span[0] + 0.9), h / (span[1] + 0.9))
    draw_projected_molecule(ax, numbers, coords)
    ax.set(
        xlim=center[0] + np.array([-w, w]) / (2 * scale),
        ylim=center[1] + np.array([-h, h]) / (2 * scale),
        aspect="equal",
    )
    ax.set_axis_off()


def orient(xyz, angles):
    """Rotate along principal axes without reflecting chiral structures."""
    centered = xyz - xyz.mean(axis=0)
    _, _, basis = np.linalg.svd(centered, full_matrices=False)
    if np.linalg.det(basis) < 0:
        basis[-1] *= -1
    return Rotation.from_euler("xyz", angles, degrees=True).apply(centered @ basis.T)


def benchmark(fig, data):
    ax = chart(fig, "a", "SPICE force accuracy", COLUMNS[0], TOP, COLUMN_WIDTH, ROW_HEIGHT)
    points = dict(
        zip(
            data["model_names"],
            zip(data["time_per_atom"], data["pareto_force_mae"], strict=True),
            strict=True,
        )
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(
            min(0.5, min(data["time_per_atom"]) * 0.85),
            max(105, max(data["time_per_atom"]) * 1.15),
        ),
        ylim=(0.038, 0.82),
        xlabel="Inference time (µs/atom)",
        ylabel=r"Force MAE (kcal mol$^{-1}$ Å$^{-1}$)",
    )
    for axis, ticks in [
        (ax.xaxis, [0.5, 1, 2, 5, 10, 20, 50, 100]),
        (ax.yaxis, [0.05, 0.1, 0.2, 0.5]),
    ]:
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FormatStrFormatter("%g"))
    for keys in SERIES:
        _, color, _, ls = TOP_ROW[keys[1]]
        coords = np.array([points[key] for key in keys])
        ax.plot(*coords.T, color=color, ls=ls, lw=1.05)
    for name, (x, y) in points.items():
        _, color, marker, _ = TOP_ROW[name]
        ax.plot(
            x,
            y,
            linestyle="none",
            color=color,
            marker=marker,
            ms=marker_size(name),
            mec="white",
            mew=0.55,
            zorder=4,
        )
    for target, left, right in [("mace_off_l", "s", "m"), ("esen_l", "m", "l")]:
        x, y = points[target]
        x0, y0 = points[f"so3former_{left}"]
        x1, y1 = points[f"so3former_{right}"]
        fraction = np.log(y / y0) / np.log(y1 / y0)
        if not 0 <= fraction <= 1:
            raise ValueError(f"Unbracketed MAE for {target}")
        end = x0 * (x1 / x0) ** fraction
        ax.annotate(
            "",
            (end, y),
            (x, y),
            arrowprops={
                "arrowstyle": "-|>",
                "color": MUTED,
                "ls": (0, (3, 2)),
                "lw": 0.7,
                "shrinkA": 3,
                "shrinkB": 0,
                "mutation_scale": 7,
            },
        )
        ax.annotate(
            f"{x / end:.1f}× faster",
            (end * (x / end) ** (0.60 if left == "s" else 0.35), y),
            xytext=(0, -10 if left == "s" else 4),
            textcoords="offset points",
            ha="center",
            fontsize=6.9,
            weight="bold",
        )


def diffusion_panel(fig, data, *, grid=False):
    x = COLUMNS[1]
    center = x + COLUMN_WIDTH / 2
    label(fig, x - 25, 35, "b", size=10, weight="bold")
    label(fig, center, 35, "Water self-diffusion", size=8.8, weight="bold", align="center")
    label(fig, center, TOP + ROW_HEIGHT + 18, "Temperature (K)", size=7.5, align="center")
    gap = 8
    width = (COLUMN_WIDTH - gap) / 2
    for i, key in enumerate(("so3former_s", "so3former_m")):
        left = x + i * (width + gap)
        ax = axes(fig, left, TOP, width, 78 if grid else ROW_HEIGHT)
        ax.set(xlim=(269, 338), xticks=[280, 300, 320], ylim=(0.6, 6.1), yticks=range(1, 7))
        ax.grid(axis="y", color="#E1E6E9", linewidth=0.48)
        ax.set_axisbelow(True)
        ax.tick_params(pad=2)
        if i:
            ax.tick_params(axis="y", labelleft=False, left=False)
            ax.spines["left"].set_visible(False)
        else:
            ax.set_ylabel(r"$D$ ($10^{-9}$ m$^2$ s$^{-1}$)")
        name, color, marker, _ = WATER[key]
        ax.text(
            0.055,
            0.96,
            name,
            transform=ax.transAxes,
            va="top",
            color=color,
            fontsize=6.6,
            weight="bold",
        )
        t, d, sd = data["diffusion_data"][key]
        if i == 0:
            ax.fill_between(t, np.subtract(d, sd), np.add(d, sd), color=color, alpha=0.22, lw=0)
        else:
            ax.errorbar(t, d, yerr=sd, fmt="none", color=color, elinewidth=0.65, capsize=1.3)
        ax.plot(
            *data["diffusion_data"]["experiment"],
            color=EXPERIMENT,
            ls=(0, (2, 1.5)),
            lw=0.75,
            marker="D",
            ms=2,
            mew=0,
        )
        ax.plot(t, d, color=color, marker=marker, ms=3, mew=0.4, lw=1.15)
        t, periodic, _ = data["periodic_diffusion_data"][key]
        ax.plot(
            t,
            periodic,
            color=color,
            ls=(0, (4, 2)),
            lw=0.95,
            marker=marker,
            ms=2.8,
            mfc="white",
            mew=0.7,
        )
        reference = np.interp(t, *data["diffusion_data"]["experiment"])
        if grid:
            ax.tick_params(labelbottom=False)
            delta = axes(fig, left, TOP + 86, width, ROW_HEIGHT - 86)
            delta.set(
                xlim=ax.get_xlim(),
                ylim=(-0.45, 1.15),
                xticks=ax.get_xticks(),
                yticks=[-0.4, 0, 0.4, 0.8],
            )
            delta.tick_params(pad=2)
            if i:
                delta.tick_params(axis="y", labelleft=False, left=False)
                delta.spines["left"].set_visible(False)
                delta.errorbar(
                    t, d - reference, yerr=sd, fmt="none", color=color, elinewidth=0.65, capsize=1.3
                )
            else:
                delta.set_ylabel(r"$\Delta D$", labelpad=1)
                delta.fill_between(
                    t, d - reference - sd, d - reference + sd, color=color, alpha=0.22, lw=0
                )
        else:
            delta = ax.inset_axes([0.54, 0.082, 0.45, 0.19])
            delta.set(xlim=ax.get_xlim(), ylim=(-0.4, 0.8), xticks=[280, 320], yticks=[0, 0.6])
            delta.tick_params(labelsize=5.3, length=1.5, pad=0.8)
            for side in ("left", "bottom"):
                delta.spines[side].set_color("#9DAAB2")
        delta.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        delta.axhline(0, color="#9EA9B1", lw=0.55)
        delta.plot(
            t,
            d - reference,
            color=color,
            marker=marker,
            ms=3 if grid else 2,
            mew=0.4 if grid else 0,
            lw=1.1 if grid else 0.85,
        )
        delta.plot(
            t,
            periodic - reference,
            color=color,
            marker=marker,
            ms=2.8 if grid else 1.9,
            mfc="white",
            mew=0.7 if grid else 0.5,
            ls=(0, (3, 1.5)),
            lw=0.95 if grid else 0.75,
        )
    fig.legend(
        handles=[
            Line2D([], [], color=MUTED, marker="o", ms=3, lw=1, label="Corrected"),
            Line2D(
                [],
                [],
                color=MUTED,
                marker="o",
                ms=3,
                mfc="white",
                mew=0.7,
                lw=0.95,
                ls=(0, (4, 2)),
                label="Uncorrected",
            ),
        ],
        loc="center",
        bbox_to_anchor=(center / WIDTH, 1 - 44 / HEIGHT),
        ncol=2,
        frameon=False,
        handlelength=2,
        handletextpad=0.5,
        fontsize=6.5,
    )


def water_panels(fig, data, *, grid=False):
    diffusion_panel(fig, data, grid=grid)
    rho = chart(fig, "c", "Water density", COLUMNS[2], TOP, COLUMN_WIDTH, ROW_HEIGHT)
    rho.set(xlim=(269, 340), xticks=[280, 300, 320, 340], xlabel="Temperature (K)")
    rho.set(ylim=(0.965, 1.202), yticks=[1, 1.05, 1.1, 1.15, 1.2], ylabel=r"$\rho$ (g cm$^{-3}$)")
    for key, (_, color, marker, ls) in WATER.items():
        style = {
            "color": color,
            "ls": ls,
            "marker": marker,
            "markersize": 3.1,
            "lw": 1,
            "elinewidth": 0.65,
            "capsize": 1.3,
            "markeredgewidth": 0.45,
        }
        if key == "so3former_s":
            density = data["density_data"][key]
            t, y, sd = density["T"], density["density"], density["seed_sd"]
            rho.fill_between(t, np.subtract(y, sd), np.add(y, sd), color=color, alpha=0.25, lw=0)
            rho.plot(t, y, color=color, marker=marker, ms=3.1, lw=1, mew=0.45)
            continue
        density_key = {"mace_off": "mace_off23", "experiment": "mace_experiment"}.get(key, key)
        series = data["density_data"][density_key]
        yerr = series.get("yerr") if key in ("so3former_m", "so3former_les") else None
        rho.errorbar(series["T"], series["density"], yerr=yerr, **style)
    radial_distribution(fig, data["rdf_data"])


def radial_distribution(fig, curves):
    ref = curves["experiment"]
    sort = np.argsort(ref["r_oo"])
    ref_r, ref_g = np.array(ref["r_oo"])[sort], np.array(ref["g_oo"])[sort]
    keys = ("so3former_s", "so3former_m", "mace_off")
    x, width = COLUMNS[0], COLUMN_WIDTH
    rdf = chart(fig, "d", "Water RDF  ·  Short-range", x, BOTTOM, width, 70)
    rdf.set(
        xlim=(1.5, 8),
        xticks=range(2, 9),
        ylim=(0, 3.2),
        yticks=[0, 1, 2, 3],
        ylabel=r"$g_{\mathrm{OO}}(r)$",
    )
    rdf.tick_params(labelbottom=False)
    rdf.grid(False)
    delta = axes(fig, x, BOTTOM + 80, width, ROW_HEIGHT - 80)
    delta.set(
        xlim=rdf.get_xlim(),
        xticks=range(2, 9),
        ylim=(-0.46, 0.4),
        yticks=[-0.3, 0, 0.3],
        ylabel=r"$\Delta g_{\mathrm{OO}}(r)$",
        xlabel="O–O distance (Å)",
    )
    delta.axhline(0, color="#9EA9B1", lw=0.65)
    delta.tick_params(pad=2)
    peak = rdf.inset_axes([0.32, 0.526, 0.22, 0.48])
    peak.set(xlim=(2.54, 3.16), ylim=(2, 3.035), xticks=[2.6, 2.8, 3], yticks=[2, 2.5, 3])
    peak.tick_params(labelsize=5.8, length=1.6, pad=1)
    peak.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    peak.spines["bottom"].set_color("#9DAAB2")
    peak.spines["left"].set_color("#9DAAB2")
    for key in (*keys, "experiment"):
        name, color, _, ls = WATER[key]
        curve = curves[key]
        r, g = np.array(curve["r_oo"]), np.array(curve["g_oo"])
        rdf.plot(r, g, lw=1.02, color=color, ls=ls, label=name)
        peak.plot(r, g, lw=0.95, color=color, ls=ls)
        if key == "so3former_s":
            sd = np.asarray(curve["g_oo_std"])
            for axis in (rdf, peak):
                axis.fill_between(r, g - sd, g + sd, color=color, alpha=0.25, lw=0)
        if key != "experiment":
            valid = (r >= ref_r.min()) & (r <= ref_r.max())
            if key == "so3former_s":
                residual = g[valid] - np.interp(r[valid], ref_r, ref_g)
                delta.fill_between(
                    r[valid],
                    residual - sd[valid],
                    residual + sd[valid],
                    color=color,
                    alpha=0.25,
                    lw=0,
                )
            delta.plot(
                r[valid], g[valid] - np.interp(r[valid], ref_r, ref_g), color=color, ls=ls, lw=1
            )
    rdf.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.3,
        handletextpad=0.4,
        fontsize=6.1,
        labelspacing=0.24,
        borderaxespad=0,
    )


def callouts(fig, ax, values, names, source, metric):
    examples = {
        "density": [
            ("pyridine", "Pyridine", 0.64, 0.21, 33, 25, (17, 6, 22)),
            ("o-chloroaniline", "2-Chloroaniline", 0.89, 0.51, 37, 28, (13, -19, 135)),
        ],
        "hov": [
            ("pyridine", "Pyridine", 0.53, 0.19, 31, 24, (17, 6, 22)),
            ("1-octanol", "1-Octanol", 0.84, 0.41, 47, 28, (18, -28, 16)),
        ],
    }
    box = ax.get_position()
    for name, title, x, y, w, h, angles in examples[metric]:
        atoms = read(source / name / "gas.extxyz")
        coords = orient(atoms.positions, angles)
        x0 = (box.x0 + x * box.width) * WIDTH
        y0 = (1 - box.y0 - y * box.height) * HEIGHT
        scene(fig, (x0 - w / 2, y0 - h / 2, w, h), atoms.numbers, coords)
        label(fig, x0, y0 + h / 2 + 6, title, align="center", size=6.1)
        t, so, mace = values[:, names.index(name)]
        # Give each example a single leader branching to both predictions.
        low, high = ax.get_xlim()
        center = (np.array([t, (so + mace) / 2]) - low) / (high - low)
        joint = center + np.array([0.045 if metric == "density" else 0.067, 0])
        line = {"arrowstyle": "-", "lw": 0.60, "color": "#748A99"}
        ax.annotate(
            "",
            xy=joint,
            xycoords="axes fraction",
            xytext=(x, y),
            textcoords="axes fraction",
            arrowprops=dict(**line, shrinkA=h * 0.55, shrinkB=0),
            zorder=2,
        )
        for pred in (so, mace):
            ax.annotate(
                "",
                xy=(t, pred),
                xycoords="data",
                xytext=joint,
                textcoords="axes fraction",
                arrowprops=dict(**line, shrinkA=0, shrinkB=3.1),
                zorder=2,
            )
        for pred, style in [(so, "so3former_les"), (mace, "mace_les_off")]:
            _, color, marker, _ = WATER[style]
            ax.scatter(
                t,
                pred,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                s=28,
                zorder=6,
            )


def liquids(fig, reference, results):
    with upstream("maceles_liquids").open() as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["Compound Name"])
    names = [row["Compound Name"] for row in rows]
    with results.open() as stream:
        predictions = {row["compound"]: row for row in csv.DictReader(stream)}
    if len(predictions) != 39 or set(predictions) != set(names):
        raise ValueError("Expected predictions for all 39 molecular liquids")
    values_by_metric = {}
    for metric, exp, pred, mace, scale in (
        ("density", "Rho Exp (g/cm^3)", "density_g_cm3", "Rho MACE-LES-OFF (g/cm^3)", 1),
        (
            "hov",
            "Heat of Vap EXP (kcal/mol)",
            "heat_of_vaporization_kJ_mol",
            "Heat of Vap MACE-LES-OFF (kcal/mol)",
            4.184,
        ),
    ):
        values_by_metric[metric] = np.array(
            [
                (float(row[exp]), float(predictions[name][pred]) / scale, float(row[mace]))
                for name, row in zip(names, rows, strict=True)
            ]
        ).T
    models = [("SO3Former-LES", CORAL, "o"), ("MACELES-OFF", PURPLE, "v")]
    for x, letter, key, title, unit, limits, ticks, digits in [
        (
            COLUMNS[1],
            "e",
            "density",
            "Liquid density",
            r"g cm$^{-3}$",
            (0.66, 1.49),
            [0.7, 0.9, 1.1, 1.3],
            3,
        ),
        (
            COLUMNS[2],
            "f",
            "hov",
            "Enthalpy of vaporization",
            r"kcal mol$^{-1}$",
            (5, 23),
            [5, 10, 15, 20],
            2,
        ),
    ]:
        ax = chart(fig, letter, title, x, BOTTOM, COLUMN_WIDTH, ROW_HEIGHT)
        ax.grid(False)
        values = values_by_metric[key]
        if values.shape != (3, 39) or values.min() < limits[0] or values.max() > limits[1]:
            raise ValueError(
                f"Unexpected data range or count for {key}: {values.min()}, {values.max()}"
            )
        exp = values[0]
        ax.set(
            xlim=limits,
            ylim=limits,
            xticks=ticks,
            yticks=ticks,
            xlabel=f"Experimental ({unit})",
            ylabel=f"Predicted ({unit})",
        )
        ax.plot(limits, limits, ls="--", color="#88949C", lw=0.75)
        # On the same experimental set, minimum squared error wins both metrics.
        sse = np.sum((values[1:] - exp) ** 2, axis=1)
        for j, (name, color, marker) in enumerate(models):
            pred = values[1 + j]
            ax.scatter(
                exp,
                pred,
                marker=marker,
                color=color,
                s=12,
                alpha=0.86,
                edgecolor="white",
                linewidths=0.26,
                zorder=4,
            )
            r2 = 1 - sse[j] / np.sum((exp - exp.mean()) ** 2)
            rmse = np.sqrt(sse[j] / len(exp))
            y = 0.89 - 0.075 * j
            for column, string in [(0.55, f"{r2:.2f}"), (0.75, f"{rmse:.{digits}f}")]:
                ax.text(
                    column,
                    y,
                    string,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=6.0,
                    path_effects=[withStroke(linewidth=0.13, foreground=INK)]
                    if sse[j] == sse.min()
                    else [],
                    color=INK,
                )
            ax.plot(0.037, y, color=color, marker=marker, ms=3.4, mew=0, transform=ax.transAxes)
            ax.text(
                0.07,
                y,
                name,
                transform=ax.transAxes,
                ha="left",
                va="center",
                fontsize=5.8,
                color=color,
            )
        for column, heading in [(0.55, r"$\mathbf{R}^{2}$"), (0.75, "RMSE")]:
            ax.text(
                column,
                0.954,
                heading,
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=6.0,
                weight="bold",
            )

        callouts(fig, ax, values, names, reference, key)


MODELS = {
    "so3former_s": "so3former_small",
    "so3former_m": "so3former_medium",
    "so3former_l": "so3former_large",
    "so3former_les": "so3former_les",
    "so3krates": "so3krates",
}


def update_scores(data, predictions):
    """Average seven equally weighted subsets for both evaluated and published models."""
    from scripts.spice.dataset import TEST_SUBSETS

    def score(name):
        path = predictions / name / "scores.json"
        result = json.loads(path.read_text())
        scores = result["subset_mae_mev_per_angstrom"]
        if (
            set(scores) != {f"test_{s}" for s in TEST_SUBSETS}
            or Path(result["checkpoint"]).name != name
        ):
            raise ValueError(f"Expected all seven SPICE scores for {name}")
        return np.mean(list(scores.values()))

    means = {key: np.mean(row) for key, row in FORCE_MAE.items()}
    small = np.array([score(name) for name in SMALL_CHECKPOINTS])
    data["small_force_sd"] = small.std(ddof=1) / 1000 / (units.kcal / units.mol)
    for key, name in MODELS.items():
        means[key] = small.mean() if key == "so3former_s" else score(name)
    data["pareto_force_mae"] = []
    for key in data["model_names"]:
        if not np.isfinite(means[key]) or means[key] <= 0:
            raise ValueError(f"Invalid MAE for {key}")
        data["pareto_force_mae"].append(means[key] / 1000 / (units.kcal / units.mol))


def water_estimate(runs, field, block_sd):
    """Use between-model spread for replicated models and block SD otherwise."""
    values = np.asarray([run[field] for run in runs])
    sd = values.std(axis=0, ddof=1) if len(runs) > 1 else np.asarray(runs[0][block_sd])
    return values.mean(axis=0).tolist(), sd.tolist()


def update_water(data, trajectories, analysis):
    """Calculate panels b–d from the five NPT trajectories of each model."""
    from scripts.water.analysis import water_properties

    temperatures = [273.15, 277.15, 298.15, 313.15, 333.15]
    data["periodic_diffusion_data"] = {}
    for key in ("so3former_s", "so3former_m", "so3former_les"):
        small = key == "so3former_s"
        models = SMALL_CAMPAIGNS if small else (MODELS[key],)
        series = {"T": temperatures, "density": [], "seed_sd" if small else "yerr": []}
        data["density_data"][key] = series
        if key != "so3former_les":
            data["diffusion_data"][key] = [temperatures, [], []]
            data["periodic_diffusion_data"][key] = [temperatures, [], []]
        for t in temperatures:
            runs = []
            for model in models:
                if analysis:
                    path = analysis / model / f"{t:.2f}K.json"
                    stats = json.loads(path.read_text())
                    if stats["model"] != model or stats["temperature_K"] != t:
                        raise ValueError(f"Wrong model or temperature in {path}")
                else:
                    path = trajectories / model / f"{t:.2f}K/npt.h5"
                    stats = water_properties(path, model, t, data["viscosity_Pa_s"][str(t)])
                runs.append(stats)

            mean, sd = water_estimate(runs, "density_g_cm3", "block_sd")
            series["density"].append(mean)
            series["seed_sd" if small else "yerr"].append(sd)
            if key == "so3former_les":
                continue
            if t == 298.15:
                r = runs[0]["r_oo"]
                if not all(run["r_oo"] == r for run in runs):
                    raise ValueError("Inconsistent RDF grids")
                g, sd = water_estimate(runs, "g_oo", "g_oo_sd")
                data["rdf_data"][key] = {"r_oo": r, "g_oo": g, "g_oo_std": sd}
            for prefix in ("", "periodic_"):
                mean, sd = water_estimate(
                    runs, prefix + "diffusion_1e9_m2_s", prefix + "diffusion_block_sd_1e9_m2_s"
                )
                data[prefix + "diffusion_data"][key][1].append(mean)
                data[prefix + "diffusion_data"][key][2].append(sd)


def update_timings(data, path):
    """Replace the entire timing series so different devices are never mixed."""
    rows = json.loads(path.read_text())
    if set(rows) != set(data["model_names"]) or len({r["device"] for r in rows.values()}) != 1:
        raise ValueError("Expected all eleven Figure 3 benchmarks on the same device")
    data["time_per_atom"], data["time_std"] = [], []
    for key in data["model_names"]:
        row = rows[key]
        median, sd = row["median_us_per_atom"], row["std_us_per_atom"]
        if row["model"] != key or not np.isfinite([median, sd]).all() or median <= 0 or sd < 0:
            raise ValueError(f"Invalid timing for {key}")
        data["time_per_atom"].append(median)
        data["time_std"].append(sd)


def collect(root, out, *, predictions, timings, water=None, water_analysis=None):
    data = json.loads((root / "figures/spice.json").read_text())
    data["model_names"] = [*MODELS, *FORCE_MAE]
    update_scores(data, predictions)
    update_timings(data, timings)
    update_water(data, water or root / "md/water/trajectories", water_analysis)
    out.mkdir(parents=True, exist_ok=True)
    (out / "series.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def render_series(out, data, liquid_csv, *, grid=True):
    """Redraw the figure from saved series and molecular-liquid measurements."""
    (out / "spice_series.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    with mpl.rc_context(
        {
            **FIGURE_AXES_RC,
            "svg.fonttype": "none",
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "axes.labelpad": 3,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "savefig.bbox": None,
        }
    ):
        fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
        fig.add_artist(
            Line2D([0.006, 0.994], [1 - (BOTTOM - 25) / HEIGHT] * 2, color="#CCD6DD", lw=0.55)
        )
        shared_legend(fig)
        benchmark(fig, data)
        water_panels(fig, data, grid=grid)
        liquids(fig, Path("assets"), liquid_csv)
        fig.savefig(out / "spice_multi_panel.png", dpi=360)
        fig.savefig(out / "spice_multi_panel.pdf")
        plt.close(fig)
