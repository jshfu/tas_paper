"""Figure 1b. Match the wide model by interpolation on the plotted log axes."""

import json
from itertools import pairwise
from math import log, sqrt

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, StrMethodFormatter

from scripts.common.drawing import (
    FEATURE_COLOR,
    PARAMETER_COLORS,
    PARAMETER_OPACITY,
    TAS_ARROW,
    TAS_COLOR,
)
from scripts.common.units import FORCE_UNIT
from scripts.omol.scaling import measurements, sizes

TICKS = {
    "ViSNet": ([4, 6, 10, 15, 20], [0.5, 0.7, 0.9, 1.1]),
    "eSEN": ([8, 12, 20, 30], [0.5, 0.6, 0.7, 0.8]),
    "MACE": ([2, 4, 8, 16], [0.8, 1, 1.2, 1.5]),
    "SO3Former": ([2, 4, 8, 16], [0.5, 0.6, 0.7, 0.8]),
}
STYLES = [
    ("Baseline", "D", "#9299A0", "none"),
    ("MP scaling", "s", FEATURE_COLOR, "--"),
    ("TAS scaling", "o", TAS_COLOR, "-"),
]


def matched_time(points, target):
    for (x0, y0), (x1, y1) in pairwise(points):
        if min(y0, y1) <= target <= max(y0, y1) and y0 != y1:
            return x0 * (x1 / x0) ** (log(target / y0) / log(y1 / y0))
    raise ValueError(f"No measured TAS interval brackets {target}")


def scaling(page, root, place):
    records = measurements(root)
    points = {
        key: (r["median_us_atom"], r["force_mae_kcal_mol_angstrom"]) for key, r in records.items()
    }
    breakdown = json.loads((root / "parameter_groups.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(3.165, 3.165 * 1.1))
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.113, top=0.81, wspace=0.33, hspace=0.37)
    marker = {"ms": 4.3, "mec": "white", "mew": 0.45}
    handles = [
        Line2D([], [], marker=m, color=c, lw=0.9, ls=ls, label=l, **marker)
        for l, m, c, ls in STYLES
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.52, 0.896),
        ncol=3,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.2,
        fontsize=6.8,
    )
    result = {}
    for ax, (title, (xticks, yticks)) in zip(axes.flat, TICKS.items(), strict=True):
        family = title.lower()
        ax.set(xscale="log", yscale="log", xticks=xticks, yticks=yticks)
        ax.set_title(title, loc="left", fontsize=7.6, weight="semibold", pad=3)
        ax.tick_params(labelsize=6.5, length=2.5, pad=2)
        ax.set_box_aspect(0.92)
        local = [xy for (f, _), xy in points.items() if f.startswith(family)]
        for values, axis, setter in zip(
            zip(*local), (ax.xaxis, ax.yaxis), (ax.set_xlim, ax.set_ylim)
        ):
            axis.set_minor_locator(NullLocator())
            axis.set_major_formatter(StrMethodFormatter("{x:g}"))
            lo, hi = min(values), max(values)
            margin = (hi / lo) ** 0.11
            setter(lo / margin, hi * margin)
        if family == "so3former":
            for i, (size, label) in enumerate(sizes.items()):
                parts = breakdown[label]
                if sum(parts.values()) != records[family, size]["parameters"]:
                    raise ValueError(f"Incorrect SO3Former-{label} parameter allocation")
                pie = ax.inset_axes([0.78, 0.77 - i * 0.228, 0.2, 0.217], zorder=8)
                pie.pie(
                    [parts[k] for k in PARAMETER_COLORS],
                    colors=list(PARAMETER_COLORS.values()),
                    startangle=90,
                    radius=1.2,
                    wedgeprops={
                        "width": 0.39,
                        "edgecolor": "white",
                        "linewidth": 0.22,
                        "alpha": PARAMETER_OPACITY,
                    },
                )
                pie.text(
                    0, 0, label, color=TAS_COLOR, fontsize=6.5, weight="semibold",
                    ha="center", va="center",
                )
                if label == "S":
                    for text, x, y in (
                        ("GSA", -1.05, 1.05),
                        ("GTC", -1.32, -0.17),
                        ("MP", 0.92, 1.16),
                    ):
                        pie.text(
                            x,
                            y,
                            text,
                            fontsize=4.3,
                            va="center",
                            ha="right" if x < 0 else "left",
                            color="#37434f",
                        )
        if family == "esen":
            for v in sizes:
                ax.plot(
                    *zip(points["esen32", v], points[family, v]),
                    color="#777777",
                    alpha=0.32,
                    ls="--",
                    lw=0.55,
                    zorder=1,
                )
        for f in ["esen", "esen32"] if family == "esen" else [family]:
            native = (f, "native")
            wide = ("esen", "native") if f == "esen32" else (f, "wide")
            series = [points[f, v] for v in sizes]
            if f != "esen32":
                x, y = points[wide]
                xt = matched_time(series, y)
                result[f] = {"speedup": x / xt}
                below = family == "esen"
                ax.annotate(
                    f"{x / xt:.1f}×",
                    (sqrt(x * xt), y),
                    (0, -2 if below else 3),
                    textcoords="offset points",
                    ha="center",
                    va="top" if below else "bottom",
                    fontsize=6.5,
                    color=FEATURE_COLOR,
                    zorder=7,
                )
                ax.annotate(
                    "",
                    (xt, y),
                    (x, y),
                    zorder=3,
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": FEATURE_COLOR,
                        "alpha": 0.42,
                        "lw": 0.65,
                        "ls": "--",
                        "mutation_scale": 5,
                        "shrinkA": 2,
                        "shrinkB": 1,
                    },
                )
            ax.plot(*zip(*series), color=TAS_COLOR, lw=0.9, zorder=3)
            ax.annotate("", series[0], points[native], zorder=4, arrowprops=TAS_ARROW)
            ax.plot(
                *zip(points[native], points[wide]), ls="--", color=FEATURE_COLOR, lw=0.8, zorder=3
            )
            for k, style in [(native, 0), (wide, 1), *(((f, v), 2) for v in sizes)]:
                if style == 1 and f == "esen32":
                    continue
                _, symbol, color, _ = STYLES[style]
                labeled = f == "so3former" and style == 2
                ax.errorbar(
                    *points[k],
                    xerr=records[k]["sd_us_atom"],
                    fmt=symbol,
                    color=color,
                    capsize=1 if style == 2 else 1.5,
                    zorder=6,
                    **marker,
                )
                if labeled:
                    ax.annotate(
                        sizes[k[1]],
                        points[k],
                        xytext=(4, 8 if sizes[k[1]] == "L" else 0),
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        color=TAS_COLOR,
                        fontsize=6.5,
                        zorder=7,
                    )
    fig.text(0.018, 0.478, f"Force MAE ({FORCE_UNIT})", va="center", rotation=90, size=7)
    fig.text(0.555, 0.026, "Inference time (µs/atom)", ha="center", size=7)
    place(page, fig, 290.52, -3.474)
    return result
