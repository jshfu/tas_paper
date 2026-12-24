"""OMol-4M node-wise ablation at epoch 20."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter, StrMethodFormatter

from scripts.common.drawing import (
    FEATURE_COLOR,
    FIGURE_AXES_RC,
    TAS_COLOR,
)
from scripts.common.units import ENERGY_UNIT, FORCE_UNIT, MEV_TO_KCAL_MOL

PLOT_RC = {
    **FIGURE_AXES_RC,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
}


BLOCK_LABELS = {"TP": "GTC", "SI": "GSA"}
COLORS = {"GTC": ("#FBEBD6", "#CD8A37"), "GSA": ("#DFECF8", "#4884B4")}


def validate_width_series(configs, series):
    """Return each sweep in width order, rejecting any non-width difference."""
    allowed = {
        "tp_hidden_channels",
        "node_refinement_channels",
        "interaction_dimension",
    }
    for spec in series:
        key, names = spec["width_key"], spec["members"]
        if key not in allowed or len(set(names)) != len(names) or len(names) < 2:
            raise ValueError(f"Invalid width sweep: {spec}")
        items = []
        baseline = None
        for name in names:
            config = dict(configs[name])
            width = config.pop(key)
            if (
                type(width) is not int
                or width <= 0
                or (baseline is not None and config != baseline)
            ):
                raise ValueError(f"Non-width change or invalid width in {spec['label']}: {name}")
            baseline = config
            items.append((width, name))
        if len({width for width, _ in items}) != len(items):
            raise ValueError(f"Repeated widths in {spec['label']}.")
        yield spec["label"], sorted(items)


class BlockLegendHandler(HandlerBase):
    """Draw a line/marker key followed by a left-to-right block sequence."""

    def create_artists(self, legend, handle, xdescent, ydescent, width, height, fontsize, trans):
        source, blocks, separate = handle
        x, y = -xdescent, height / 2 - ydescent
        key_width, gap = 1.45 * fontsize, 0.6 * fontsize
        chip_width = (width - key_width - 3 * gap) / 3
        chip_height = 1.12 * fontsize
        key = Line2D(
            [x, x + key_width / 2, x + key_width],
            [y] * 3,
            markevery=[1],
            color=source.get_color(),
            marker=source.get_marker(),
            markeredgecolor="white",
            markeredgewidth=0.45,
            linestyle=source.get_linestyle(),
            linewidth=source.get_linewidth(),
            markersize=source.get_markersize(),
            transform=trans,
        )
        artists = [key]
        start = x + key_width + gap + (3 - len(blocks)) * (chip_width + gap) / 2
        for i, block in enumerate(blocks):
            left = start + i * (chip_width + gap)
            label = BLOCK_LABELS[block]
            face, edge = COLORS[label]
            if i:
                artists.append(
                    Text(
                        left - gap / 2,
                        y,
                        "›",
                        ha="center",
                        va="center",
                        fontsize=fontsize,
                        color="#69727C",
                        transform=trans,
                    )
                )
            artists.append(
                FancyBboxPatch(
                    (left, y - chip_height / 2),
                    chip_width,
                    chip_height,
                    boxstyle="round,pad=0,rounding_size=1.5",
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=0.6,
                    transform=trans,
                )
            )
            split = block == "SI" and separate
            if split:
                artists.append(
                    Line2D(
                        [left + chip_width * fraction for fraction in (0.3, 0.5, 0.7)],
                        [y - chip_height * 0.31] * 3,
                        linestyle="none",
                        marker=".",
                        markersize=1.7,
                        color=edge,
                        transform=trans,
                    )
                )
            artists.append(
                Text(
                    left + chip_width / 2,
                    y + (0.10 * fontsize if split else 0),
                    label,
                    ha="center",
                    va="center",
                    color="#182A35",
                    fontsize=0.72 * fontsize,
                    transform=trans,
                )
            )
        return artists


def plot_scaling(
    results,
    output_dir,
    *,
    omit_models=(),
    omit_width_series=(),
    timing_error_bars=True,
    highlight_tas=False,
    legend_pictograms=False,
    connect_narrow_tas=False,
):
    metrics, timings = results["models"], results["timings"]["models"]
    if metrics.keys() != timings.keys() or metrics.keys() != results["configs"].keys():
        raise ValueError("Timing, accuracy and configuration rosters differ")
    series = list(validate_width_series(results["configs"], results["width_series"]))
    connected = {name for _, members in series for _, name in members}
    series.extend(
        (metrics[name]["label"], [(None, name)]) for name in metrics if name not in connected
    )
    colors = (
        "#9C463E",
        "#D27E49",
        "#24695B",
        "#34587A",
        "#6370A9",
        "#695281",
        "#657078",
        "#8A673A",
        "#7A4A5D",
        "#47868A",
        "#444444",
    )
    markers = ("o", "s", "^", "D", "P", "v", "X", ">", "<", "h", "*")
    family_styles = {
        "TAS: GTC width": (TAS_COLOR, "o"),
        "TAS: narrow GSA, half ranks": ("#C06C36", "X"),
        "TAS, separate MLPs": ("#875595", "<"),
        "GSA only": ("#347BB6", "^"),
        "Two GTCs": (FEATURE_COLOR, "D"),
        "Single GTC, mixing": ("#C77A28", "s"),
        "Single GTC, no mixing": ("#A45D52", "v"),
    }
    if len(series) > len(colors):
        raise ValueError("Assign additional styles for these width sweeps.")
    if set(omit_models) - metrics.keys() or set(omit_width_series) - {label for label, _ in series}:
        raise ValueError("An omitted model or width sweep was not in the benchmark.")
    styled_series = []
    for (label, members), color, marker in zip(series, colors, markers):
        members = [(width, name) for width, name in members if name not in omit_models]
        if members and label not in omit_width_series:
            if legend_pictograms:
                color, marker = family_styles.get(label, (color, marker))
            styled_series.append((label, members, color, marker))
    included = {name for _, members, _, _ in styled_series for _, name in members}
    metrics = {name: row for name, row in metrics.items() if name in included}
    timings = {name: row for name, row in timings.items() if name in included}
    if connect_narrow_tas:
        if not {"tas_half", "tas_base"} <= metrics.keys():
            raise ValueError("The TAS line requires both the narrow and reference TAS checkpoints.")
        styled_series = [
            (
                label,
                [(None, "tas_half"), *members] if label == "TAS: GTC width" else members,
                color,
                marker,
            )
            for label, members, color, marker in styled_series
            if members != [(None, "tas_half")]
        ]
    keys = ("energy_mae_mev_per_atom", "force_mae_mev_per_angstrom")
    x_specs = (
        ("mean_us_per_atom", "Inference time (µs/atom)", 1),
        ("num_params", "Parameters (millions)", 1e6),
    )
    with plt.rc_context({**PLOT_RC, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(
            2, 2, figsize=(7.2, 5.0), layout="constrained", sharex="col", sharey="row"
        )
        for row, (key, ylabel) in enumerate(
            zip(
                keys,
                (f"Energy MAE per atom ({ENERGY_UNIT})", f"Force MAE ({FORCE_UNIT})"),
            )
        ):
            axes[row, 0].set_ylabel(ylabel)
            for col, (xkey, xlabel, scale) in enumerate(x_specs):
                ax = axes[row, col]
                if col == 0:
                    times = [t[xkey] for t in timings.values()]
                    pad = 0.08 * (max(times) - min(times))
                    ax.set_xlim(min(times) - pad, max(times) + pad)
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
                else:
                    ax.set_xscale("log")
                    counts = [t[xkey] / scale for t in timings.values()]
                    ax.set_xlim(min(counts) / 1.14, max(counts) * 1.14)
                    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5, 7)))
                    ax.xaxis.set_minor_formatter(NullFormatter())
                ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
                if row == 1:
                    ax.set_xlabel(xlabel)
                ax.margins(x=0.12, y=0.15)
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#E1E6E9", linewidth=0.45)
                for label, members, color, marker in styled_series:
                    x = np.array([timings[name][xkey] / scale for _, name in members])
                    y = np.array([metrics[name][key] for _, name in members]) * MEV_TO_KCAL_MOL
                    if not np.isfinite([x, y]).all() or (x <= 0).any() or (y <= 0).any():
                        raise ValueError(f"Invalid benchmark results for {label}.")
                    dx = (
                        [timings[name]["std_us_per_atom"] for _, name in members]
                        if col == 0 and timing_error_bars
                        else None
                    )
                    highlight = highlight_tas and label.startswith("TAS:")
                    style = {
                        "label": label,
                        "color": color,
                        "marker": marker,
                        "linestyle": "-" if len(members) > 1 else "none",
                        "markersize": 5.7 if highlight else 4.8,
                        "markeredgewidth": 0.45,
                        "markeredgecolor": "white",
                        "linewidth": 1.7 if highlight else 0.95,
                        "alpha": 1 if highlight or not highlight_tas else 0.9,
                        "zorder": 4 if highlight else 2,
                    }
                    # Connecting order is the swept width, not the measured latency.
                    if dx is None:
                        ax.plot(x, y, **style)
                    else:
                        ax.errorbar(x, y, xerr=dx, elinewidth=0.7, capsize=1.7, **style)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if legend_pictograms:
            order = sorted(range(len(labels)), key=lambda i: not labels[i].startswith("TAS"))
            series_members = {label: members for label, members, _, _ in styled_series}
            pictograms = []
            for i in order:
                name = series_members[labels[i]][0][1]
                blocks = tuple(metrics[name]["block_order"])
                separate = results["configs"][name]["self_interaction_separate_mlps"]
                handle = handles[i] if isinstance(handles[i], Line2D) else handles[i].lines[0]
                pictograms.append((handle, blocks, separate))
            display_labels = {
                "TAS, separate MLPs": "TAS, split conditioning",
                "TAS: GTC width": "TAS" if connect_narrow_tas else "TAS: GTC width",
                "TAS: narrow GSA, half ranks": "TAS: GSA48, half ranks",
            }
            legend = fig.legend(
                pictograms,
                [display_labels.get(labels[i], labels[i]) for i in order],
                handler_map={tuple: BlockLegendHandler()},
                loc="outside lower center",
                ncols=3,
                frameon=False,
                fontsize=8,
                handlelength=9.5,
                handleheight=1.4,
                columnspacing=1.1,
                labelspacing=0.5,
            )
        else:
            legend = fig.legend(
                handles,
                labels,
                loc="outside lower center",
                ncols=3,
                frameon=False,
                fontsize=8,
            )
        if highlight_tas:
            for text in legend.get_texts():
                if text.get_text() == "TAS" or text.get_text().startswith("TAS:"):
                    text.set_fontweight("bold")
        output_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(output_dir / f"omol_nodewise_scaling.{ext}", dpi=300)
        plt.close(fig)

    fields = (
        "model",
        "label",
        "width_sweeps",
        "num_params",
        "mean_us_per_atom",
        "std_us_per_atom",
        *keys,
    )
    with (output_dir / "omol_nodewise_scaling.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        for name, row in metrics.items():
            groups = "; ".join(
                label
                for label, members, _, _ in styled_series
                if len(members) > 1
                and any(width is not None and key == name for width, key in members)
            )
            writer.writerow(
                dict(
                    model=name,
                    label=row["label"],
                    width_sweeps=groups,
                    **{key: row[key] for key in keys},
                    **timings[name],
                )
            )
