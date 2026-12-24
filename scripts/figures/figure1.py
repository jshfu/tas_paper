"""Figure 1: OMol capacity scaling and SO3LR small-to-large transfer."""

import csv
import json
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from ase.io import read
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea, VPacker
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import (
    FixedLocator,
    FormatStrFormatter,
    NullLocator,
    ScalarFormatter,
)

from scripts.common.drawing import (
    FEATURE_COLOR,
    FIGURE_AXES_RC,
    TAS_ARROW,
    TAS_COLOR,
    draw_projected_molecule,
)
from scripts.common.units import ENERGY_UNIT, FORCE_UNIT, MEV_TO_KCAL_MOL
from scripts.figures.stack import architecture
from scripts.so3lr.protocol import CHECKPOINT, EPOCHS
from scripts.so3lr.tables import MODELS as TRANSFER_MODELS

TRAIN_COLOR = "#387EB5"
EVAL_COLOR = "#875595"

W, H = 518.4, 276
ROW_TOP = 248  # bp from the top of the assembled figure
EXAMPLE_LEFT, EXAMPLE_RIGHT = 71, 171
PLOT_BOTTOM = 250
SCALING_X, BENCHMARK_X = 184, 366
MODELS = {
    "so3lr": ("SO3LR", "#A26929", "D"),
    "static8": (TRANSFER_MODELS["mp_l"][0], FEATURE_COLOR, "s"),
    "tas": (TRANSFER_MODELS["tas_l"][0], TAS_COLOR, "o"),
}
MUTED = "#536578"


def axes(fig, x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def text(fig, x, y, s, size=7, **kw):
    fig.text(x / W, 1 - y / H, s, fontsize=size, va="center", **kw)


def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def place(page, fig, x, y):
    """Place a vector panel at a position in PDF points from the top left."""
    buf = BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches=None, dpi=480)
    plt.close(fig)
    with pymupdf.open(stream=buf.getvalue(), filetype="pdf") as panel:
        rect = panel[0].rect
        # The architecture leader and panel b heading sit above the chart background.
        page.show_pdf_page(
            pymupdf.Rect(x, y, x + rect.width, y + rect.height), panel, 0, overlay=False
        )


def molecule(ax, atoms, *, dense=False):
    """Draw a depth-sorted, shaded ball-and-stick SVG with vector primitives."""
    xyz = atoms.positions - atoms.positions.mean(axis=0)
    _, _, basis = np.linalg.svd(xyz, full_matrices=False)
    xyz = xyz @ basis.T
    angle = np.deg2rad(14)
    x, y = xyz[:, :2].T.copy()
    xyz[:, 0] = x * np.cos(angle) - y * np.sin(angle)
    xyz[:, 1] = x * np.sin(angle) + y * np.cos(angle)
    draw_projected_molecule(ax, atoms.numbers, xyz, dense=dense)
    ax.set_rasterized(True)
    extent = np.ptp(xyz[:, :2], axis=0)
    center = (xyz[:, :2].max(axis=0) + xyz[:, :2].min(axis=0)) / 2
    span = max(extent) * 0.5 + 0.55
    ax.set(
        xlim=(center[0] - span, center[0] + span),
        ylim=(center[1] - span, center[1] + span),
        aspect="equal",
    )
    ax.set_axis_off()


def example_box(fig, bounds, fill, outline, *, rounding=0.010, linewidth=1.15, zorder=0, header=0):
    card = FancyBboxPatch(
        bounds[:2],
        *bounds[2:],
        transform=fig.transFigure,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        mutation_aspect=fig.get_figwidth() / fig.get_figheight(),
        facecolor=0.07 * fill + 0.93,
        edgecolor=outline,
        linewidth=linewidth,
        zorder=zorder,
    )
    fig.add_artist(card)
    if header:
        x, y, w, h = bounds
        band = Rectangle(
            (x, y + h - header),
            w,
            header,
            transform=fig.transFigure,
            color=fill,
            linewidth=0,
            zorder=zorder + 0.1,
        )
        band.set_clip_path(card)
        fig.add_artist(band)


def size_panel(fig, root, data):
    if data:
        from scripts.so3lr.protocol import structure_counts

        counts = structure_counts(data / "so3lr_train_fixed.h5", data / "test/gems_crambin.xyz")
    else:
        counts = np.loadtxt(root / "structure_counts.csv", delimiter=",", skiprows=1, dtype=int)
    summary = {}
    training = read(root / "training.extxyz", index=":")
    test = read(root / "gems_crambin_frame_89.extxyz")
    if len(training) != 4 or len(test) != 274:
        raise ValueError("Unexpected molecular examples")

    left, right = EXAMPLE_LEFT, EXAMPLE_RIGHT
    center = (left + right) / 2
    train_top, train_bottom = 26, 142
    test_top, test_bottom = 160, 269
    ax = axes(fig, 26, train_top, 33, PLOT_BOTTOM - train_top)
    # A single stepped path outlines the distribution without outlining each bin.
    step = 4
    edges = np.arange(0, counts[:, 0].max() + step + 1, step) - 0.5
    floor = 0.8  # zero-count bins end at the left edge of the logarithmic axis
    for top, bottom, key, title, detail, color, total in [
        (
            train_top,
            train_bottom,
            1,
            "Train",
            "SO3LR training set",
            TRAIN_COLOR,
            3779512,
        ),
        (test_top, test_bottom, 2, "Evaluate", "GeMS · Crambin", EVAL_COLOR, 5624),
    ]:
        bins = np.histogram(counts[:, 0], bins=edges, weights=counts[:, key])[0]
        if bins.sum() != total:
            raise ValueError("Histogram does not reproduce the source split")
        middle = np.searchsorted(
            counts[:, key].cumsum(), [(total - 1) // 2, total // 2], side="right"
        )
        summary[title if key == 1 else "GeMS crambin"] = {
            "count": total,
            "median_atoms": float(counts[middle, 0].mean()),
        }
        # Match each distribution to its example header and frame.
        rgb = np.array(to_rgb(color))
        fill = 0.22 * rgb + 0.78
        outline = 0.66 * rgb + 0.34
        ax.stairs(
            np.maximum(bins, floor),
            edges,
            baseline=floor,
            orientation="horizontal",
            fill=True,
            facecolor=fill,
            edgecolor=outline,
            linewidth=0.55,
        )
        example_box(
            fig,
            (left / W, 1 - bottom / H, (right - left) / W, (bottom - top) / H),
            fill,
            outline,
            rounding=0.008,
            linewidth=0.55,
            header=15 / H,
        )
        text(fig, center, top + 7.5, title, 8, ha="center", weight="bold")
        text(fig, center, top + 22, detail, 7, ha="center", color=MUTED)
        peak = int(bins.argmax())
        atoms = edges[peak] + step / 2
        ax.annotate(
            "",
            xy=((left - 1.5) / W, atoms),
            xycoords=(fig.transFigure, ax.transData),
            xytext=(bins[peak], atoms),
            textcoords="data",
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 0.65,
                "color": color,
                "mutation_scale": 6,
                "shrinkB": 0,
            },
        )
    ax.set(
        xscale="log",
        xlim=(floor, 2e6),
        ylim=(edges[-1], edges[0]),
        yticks=[0, 50, 100, 150, 200, 250, 300],
        xlabel="Structures",
        ylabel="Atoms per structure",
    )
    ax.set_xticks([1, 1e3, 1e6])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.annotate(
        "",
        xy=(center / W, 1 - test_top / H),
        xytext=(center / W, 1 - train_bottom / H),
        xycoords=fig.transFigure,
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 0.75,
            "color": MUTED,
            "mutation_scale": 7,
        },
    )

    # Use the same projection and ball-and-stick style for all five examples.
    grid_top = train_top + 28
    mid = (grid_top + train_bottom) / 2
    for x0, x1, y0, y1 in [
        (left + 6, right - 6, mid, mid),
        (center, center, grid_top + 2, train_bottom - 5),
    ]:
        fig.add_artist(
            Line2D(
                [x0 / W, x1 / W],
                [1 - y0 / H, 1 - y1 / H],
                transform=fig.transFigure,
                color="#D3DFE8",
                lw=0.45,
            )
        )
    for k, atoms in enumerate(training):
        row, col = divmod(k, 2)
        x = left + (col + 0.5) * (right - left) / 2
        y = grid_top + (row + 0.5) * (mid - grid_top)
        molecule(axes(fig, x - 20, y - 20, 40, 40), atoms)
    molecule(axes(fig, center - 40, test_top + 27, 80, 80), test, dense=True)

    return summary


def release_label(ax, xy):
    color = MODELS["so3lr"][1]
    title = HPacker(
        children=[
            TextArea("SO3LR", textprops={"color": color, "weight": "bold", "size": 7}),
            TextArea("(v1)", textprops={"color": color, "alpha": 0.68, "size": 6.5}),
        ],
        align="baseline",
        pad=0,
        sep=2,
    )
    subtitle = TextArea("SO3krates backbone", textprops={"color": MUTED, "size": 5.5})
    label = VPacker(children=[title, subtitle], align="left", pad=0, sep=0.5)
    ax.add_artist(
        AnnotationBbox(
            label,
            xy,
            xybox=(7, 0),
            boxcoords="offset points",
            box_alignment=(0, 0.5),
            frameon=False,
            annotation_clip=False,
        )
    )


def crambin(ax, rows, evaluation=None, benchmarks=None):
    for key, row in rows.items():
        name = "release" if key == "so3krates" else key
        if name != "release" and row["checkpoint"] != f"ckpt_epoch_{CHECKPOINT}":
            raise ValueError(f"Expected epoch-{EPOCHS} weights for {name}")
        if evaluation:
            data = json.loads((evaluation / f"{name}.json").read_text())
            if (
                data["epoch"] != (None if name == "release" else EPOCHS)
                or data["structures"] != 5624
                or data["model"] != name
            ):
                raise ValueError(f"Unexpected GeMS result: {name}")
            row["force_rmse_mev_per_angstrom"] = data["force_rmse_mev_per_angstrom"]
        if benchmarks:
            result = json.loads((benchmarks / f"so3lr_{name}.json").read_text())
            if name != "release" and result["weights"] != row["checkpoint"]:
                raise ValueError(f"Wrong timing checkpoint for {name}")
            if result["physical_atoms"] != 9480 or result["device"] != row["gpu"]:
                raise ValueError(f"Inconsistent benchmark: {name}")
            row["time_us_per_atom"] = result["median_us_per_atom"]
            row["time_std_us_per_atom"] = result["std_us_per_atom"]

    def coordinates(key):
        row = rows[key]
        return float(row["time_us_per_atom"]), float(
            row["force_rmse_mev_per_angstrom"]
        ) * MEV_TO_KCAL_MOL

    minimum = min(int(r["parameters"]) for r in rows.values())

    def marker_area(key):
        return 16 * np.sqrt(int(rows[key]["parameters"]) / minimum)

    highlight_models = {"mp_l", "tas_l", "so3krates"}
    series_labels = ("MP scaling", "TAS scaling")
    tas_keys = ("tas_xs", "tas_s", "tas_m", "tas_l")
    baseline, fastest_tp = coordinates("mp_xs"), coordinates(tas_keys[0])
    ax.annotate("", fastest_tp, baseline, zorder=1.5, arrowprops=TAS_ARROW)
    static_keys = ("mp_xs", "mp_s", "mp_m", "mp_l")
    legend = []
    for label, keys, color, marker, linestyle in (
        (series_labels[0], static_keys, FEATURE_COLOR, "s", "--"),
        (series_labels[1], tas_keys, TAS_COLOR, "o", "-"),
    ):
        x, rmse = zip(*(coordinates(key) for key in keys), strict=True)
        ax.errorbar(
            x,
            rmse,
            xerr=[float(rows[key]["time_std_us_per_atom"]) for key in keys],
            color=color,
            fmt="none",
            elinewidth=0.8,
            capsize=2,
        )
        ax.plot(x, rmse, color=color, linestyle=linestyle, linewidth=0.90, zorder=2)
        filled = [not highlight_models or key in highlight_models for key in keys]
        ax.scatter(
            x,
            rmse,
            s=[marker_area(key) for key in keys],
            edgecolors=color,
            facecolors=[color if solid else "white" for solid in filled],
            marker=marker,
            linewidths=[0 if solid else 0.9 for solid in filled],
            zorder=3,
        )
        legend.append(
            Line2D(
                [],
                [],
                color=color,
                marker=marker,
                linestyle=linestyle,
                markerfacecolor="white" if highlight_models else color,
                markersize=4.3,
                linewidth=0.90,
                label=label,
            )
        )
    for key in static_keys:
        offset = 2 + np.sqrt(marker_area(key)) / 2
        ax.annotate(
            TRANSFER_MODELS[key][0].split("-")[1],
            coordinates(key),
            xytext=(0, offset + 1),
            textcoords="offset points",
            ha="center",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
            weight="bold" if key in highlight_models else "normal",
            color=FEATURE_COLOR,
            fontsize=7,
        )
    for key in tas_keys:
        offset = 3 + np.sqrt(marker_area(key)) / 2
        ax.annotate(
            TRANSFER_MODELS[key][0].split("-")[1],
            coordinates(key),
            xytext=(offset, 0),
            weight="bold" if key in highlight_models else "normal",
            textcoords="offset points",
            va="center",
            color=TAS_COLOR,
            fontsize=7,
        )
    x, y = coordinates("so3krates")
    color = MODELS["so3lr"][1]
    ax.errorbar(
        x,
        y,
        xerr=float(rows["so3krates"]["time_std_us_per_atom"]),
        fmt="none",
        color=color,
        elinewidth=0.8,
        capsize=2,
    )
    ax.scatter(
        x,
        y,
        s=marker_area("so3krates"),
        color=color,
        marker="D",
        linewidths=0,
        zorder=3,
    )
    release_label(ax, (x, y))
    ax.set_xlabel("Inference time (µs/atom)")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=".92", linewidth=0.45)
    ax.legend(handles=legend, loc="upper right", frameon=False, fontsize=7.5, labelspacing=0.5)
    return {
        "tas_s_to_mp_l_time_ratio": float(rows["tas_s"]["time_us_per_atom"])
        / float(rows["mp_l"]["time_us_per_atom"]),
        "crambin_force_rmse_mev_per_angstrom": {
            k: float(row["force_rmse_mev_per_angstrom"]) for k, row in rows.items()
        },
    }


def errors(root, molecular=None):
    qvib = {key: {} for key in MODELS}
    for r in records(root / "qvib.csv"):
        key = (r["molecule"], r["conf"])
        group = qvib[r["model"]]
        if key in group:
            raise ValueError(f"Duplicate QVib conformer {key}")
        group[key] = float(r["fig1_mae"])
    if any(len(g) != 1366 or g.keys() != qvib["tas"].keys() for g in qvib.values()):
        raise ValueError("Expected 1,366 matched QVib conformers")
    quid = records(root / "quid.csv")
    if len(quid) != 42 or len({r["complex"] for r in quid}) != 42:
        raise ValueError("Expected 42 distinct equilibrium dimers")
    if molecular:
        for key, model in (
            ("tas", "tas_l"),
            ("static8", "mp_l"),
            ("so3lr", "so3lr"),
        ):

            def predictions(test, model=model):
                return json.loads((molecular / test / f"{model}.json").read_text())["results"]

            vibrational = predictions("qvib")
            for molecule, conf in qvib[key]:
                qvib[key][molecule, conf] = vibrational[f"{molecule}/{conf}"]["fig1_mae"]
            dimers = predictions("quid")
            for row in quid:
                entry = dimers[row["complex"]]
                np.testing.assert_allclose(entry["reference"], float(row["PBE0+MBD"]))
                row[key] = entry["prediction"]
    return {
        "QVib": {k: [g[i] for i in sorted(g)] for k, g in qvib.items()},
        "QUID": {k: [abs(float(r[k]) - float(r["PBE0+MBD"])) for r in quid] for k in MODELS},
    }


def distribution(fig, values, y, ticks, unit, *, log=False):
    ax = axes(fig, BENCHMARK_X + 33, y, 96, 67)
    if log:
        ax.set_xscale("log")
    ax.set(yticks=[], ylim=(2.5, -0.5), xlim=(ticks[0], ticks[-1]), xlabel=unit)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#e1e6e9", lw=0.45)
    ax.set_axisbelow(True)
    rng = np.random.default_rng(42)
    for i, (key, (name, color, marker)) in enumerate(MODELS.items()):
        ax.text(
            -0.05,
            i,
            name,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            color=color,
            size=7,
            weight="bold",
        )
        v = np.asarray(values[key])
        if not np.isfinite(v).all() or min(v) < ticks[0] or max(v) > ticks[-1]:
            raise ValueError("Missing or out-of-range observations")
        ax.scatter(
            v,
            i + rng.uniform(-0.21, 0.21, len(v)),
            lw=0,
            s=2.8 if log else 6,
            alpha=0.2 if log else 0.52,
            rasterized=log,
            color=color,
        )
        ax.boxplot(
            v,
            positions=[i],
            widths=0.46,
            orientation="horizontal",
            patch_artist=True,
            manage_ticks=False,
            showfliers=False,
            boxprops={"facecolor": color, "edgecolor": color},
            medianprops={"color": "white", "lw": 1},
            whiskerprops={"color": color, "lw": 0.7},
            capprops={"color": color, "lw": 0.7},
        )
        ax.scatter(
            v.mean(),
            i,
            marker=marker,
            s=16,
            color=color,
            edgecolor="white",
            lw=0.5,
            zorder=5,
        )
        ax.text(
            1.04,
            i,
            f"{v.mean():.2f}",
            transform=ax.get_yaxis_transform(),
            color=color,
            va="center",
            fontsize=7,
        )


def figure(
    omol,
    so3lr,
    output,
    evaluation=None,
    benchmarks=None,
    molecular=None,
    data=None,
):
    output.mkdir(parents=True, exist_ok=True)
    series = errors(so3lr, molecular)
    with (
        pymupdf.open(Path("assets/architecture.pdf")) as doc,
        plt.rc_context(
            {
                **FIGURE_AXES_RC,
                "svg.fonttype": "none",
                "savefig.bbox": None,
                "font.size": 7,
                "axes.labelsize": 7.5,
                "xtick.labelsize": 6.8,
                "ytick.labelsize": 6.8,
                "xtick.major.pad": 2,
                "ytick.major.pad": 2,
                "axes.labelpad": 2.5,
            }
        ),
    ):
        page = doc[0]
        architecture(page)
        from scripts.common.drawing import PARAMETER_COLORS, PARAMETER_OPACITY
        from scripts.omol.panel import scaling

        for stage, center in [("GTC", 62.04), ("GSA", 135.54), ("GTC", 210.88)]:
            page.draw_line(
                (283.25, center - 6.75),
                (283.25, center + 6.75),
                color=to_rgb(PARAMETER_COLORS[stage]),
                width=1.15,
                lineCap=1,
                stroke_opacity=PARAMETER_OPACITY,
            )
        with plt.rc_context({"pdf.fonttype": 42, "text.color": "#243541"}):
            result = {"omol": scaling(page, omol, place)}
        fig = plt.figure(figsize=(W / 72, H / 72))
        for x, y, letter, title, subtitle in [
            (1, 9, "c", "Small-to-large transfer and scaling on SO3LR", None),
            (BENCHMARK_X, 9, "d", "Vibrational frequencies", "QVib · 1,366 conformers"),
            (
                BENCHMARK_X,
                148,
                "e",
                "Intermolecular energies",
                "QUID · 42 equilibrium dimers",
            ),
        ]:
            text(fig, x, y, letter, 8.5, weight="bold")
            text(fig, x + 13, y, title, 8.5, weight="bold")
            if subtitle:
                text(fig, x + 13, y + 14, subtitle, 7, color=MUTED)

        text(fig, SCALING_X + 93.5, 27, "H200 water box", 7, ha="center", color=MUTED)
        result["sizes"] = size_panel(fig, so3lr, data)
        ax = axes(fig, SCALING_X + 29, 42, 129, PLOT_BOTTOM - 42)
        rows = {r["model"]: r for r in records(so3lr / "crambin.csv")}
        result.update(crambin(ax, rows, evaluation, benchmarks))
        ax.set(
            xlim=(1.65, 21),
            ylim=(0.60, 1.45),
            xticks=[2, 3, 5, 10, 20],
            yticks=np.arange(0.7, 1.41, 0.1),
        )
        ax.set_ylabel(f"Crambin force RMSE ({FORCE_UNIT})", color="#70507E", labelpad=4)
        ax.yaxis.label.set_bbox(None)
        distribution(
            fig,
            series["QVib"],
            42,
            [1, 2, 5, 10, 20, 40, 80],
            r"Frequency MAE (cm$^{-1}$)",
            log=True,
        )
        distribution(fig, series["QUID"], 183, [0, 2, 4, 6, 8], f"Absolute error ({ENERGY_UNIT})")
        place(page, fig, 0, ROW_TOP)
        doc.save(output / "figure1.pdf", garbage=4, deflate=True)
        # Compaction renumbers PDF objects; render from the final file.
        with pymupdf.open(output / "figure1.pdf") as saved:
            saved[0].get_pixmap(dpi=180).save(output / "figure1.png")
    for label, values in series.items():
        result[label] = {k: float(np.mean(v)) for k, v in values.items()}
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
