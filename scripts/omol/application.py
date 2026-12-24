"""OMol-4M validation table and speed–accuracy figure."""

import json

import matplotlib
from ase.units import kcal, mol

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from scripts.common.drawing import (
    FIGURE_AXES_RC,
    PARAMETER_COLORS,
    PARAMETER_OPACITY,
    TAS_COLOR,
)
from scripts.figures.figure3 import INK, MUTED

LABELS = {
    "so3former_s": r"\soformer-S",
    "so3former_m": r"\soformer-M",
    "so3former": r"\soformer-XL",
    "esen_sm_d": r"\arch{eSEN}-sm-d",
    "esen_sm_cons": r"\arch{eSEN}-sm-cons",
    "esen_md_d": r"\arch{eSEN}-md-d",
    "mace": r"\arch{MACE-OMOL-0} XL",
}
DIRECT = ("esen_sm_d", "esen_md_d")
SUBSETS = ("biomolecules", "elytes", "metal_complexes", "neutral_organics", "total")
# Levine et al. (2025), Table 13: energy and component-force MAEs in kcal/mol
# and kcal/mol/Å, interleaved in SUBSETS order.
ESEN = {
    "esen_sm_d": (2.94, 0.19, 3.11, 0.29, 4.45, 0.93, 1.38, 0.47, 2.99, 0.30),
    "esen_sm_cons": (2.90, 0.14, 2.71, 0.26, 3.61, 0.82, 0.97, 0.39, 2.65, 0.26),
    "esen_md_d": (1.62, 0.08, 1.81, 0.15, 3.29, 0.63, 0.77, 0.21, 1.78, 0.16),
}


def read(root, name):
    return json.loads((root / name).read_text())


def plot(rows, out, counts):
    if (
        counts["tas"] + counts["rest"] != counts["total"]
        or counts["total"] != rows["so3former"]["benchmark"]["num_params"]
    ):
        raise ValueError("Parameter breakdown does not match SO3Former-XL")
    tas_fraction = counts["tas"] / counts["total"]

    with plt.rc_context(FIGURE_AXES_RC):
        plt.rcParams.update(
            {
                "font.size": 7.5,
                "axes.labelpad": 3,
                "xtick.labelsize": 6.8,
                "ytick.labelsize": 6.8,
                "pdf.fonttype": 42,
            }
        )
        blue = "#54739A"
        faint = "#899DB6"
        so3 = ("so3former_s", "so3former_m", "so3former")
        series = [
            ("SO3Former", so3, TAS_COLOR, "o"),
            ("MACE", ("mace",), "#BC8734", "^"),
            ("eSEN", ("esen_sm_cons",), blue, "D"),
            ("eSEN (direct)", DIRECT, faint, "D"),
        ]
        fig = plt.figure(figsize=(536 / 72, 196 / 72))
        colors = list(PARAMETER_COLORS.values())

        def panel(i, title, metric, ylabel, ylim, ticks):
            prefix = "" if i else "energy_"

            def point(k):
                return rows[k][prefix + "median_us_per_atom"], rows[k][metric]

            ax = fig.add_axes([(30 + 268 * i) / 536, 27 / 196, 230 / 536, 146 / 196])
            ax.set(
                xscale="log",
                yscale="log",
                xlim=(0.39, 230),
                ylim=ylim,
                xlabel="Inference time (µs/atom)",
                ylabel=ylabel,
            )
            fig.text((4 + 268 * i) / 536, 181 / 196, "ab"[i], weight="bold", fontsize=11, color=INK)
            ax.set_title(title, fontsize=9, weight="bold", color=INK, pad=9)
            xticks = [0.5, 1, 2, 5, 10, 20, 50, 100, 200]
            for axis, vals in [(ax.xaxis, xticks), (ax.yaxis, ticks)]:
                axis.set_major_locator(FixedLocator(vals))
                axis.set_minor_locator(NullLocator())
                axis.set_major_formatter(FormatStrFormatter("%g"))
            ax.tick_params(pad=2)
            ax.grid(axis="y", color="#E1E6E9", linewidth=0.48)
            ax.set_axisbelow(True)
            ax.plot(
                *zip(*(point(k) for k in ("so3former_s", "so3former_m", "so3former"))),
                color=TAS_COLOR,
                lw=1.05,
            )
            ax.plot(
                *zip(point("esen_sm_d"), point("esen_md_d")),
                color=faint,
                alpha=0.46,
                lw=0.85,
                zorder=1.8,
            )
            positions = {
                "SO3Former": ("so3former_m", 6, 6, "left"),
                "MACE": ("mace", 6 if i else 11, 1, "left"),
                "eSEN (direct)": ("esen_sm_d", 0, 10, "center"),
                "eSEN": ("esen_sm_cons", 0, 10, "center"),
            }
            for label, keys, color, marker in series:
                direct = keys == DIRECT
                for key in keys:
                    ax.errorbar(
                        *point(key),
                        xerr=rows[key][prefix + "std_us_per_atom"],
                        color=color,
                        marker=marker,
                        ms=5.8,
                        mfc="white" if direct else color,
                        mec=color if direct else "white",
                        mew=1 if direct else 0.45,
                        zorder=4,
                    )
                anchor, dx, dy, align = positions[label]
                ax.annotate(
                    label,
                    point(anchor),
                    (dx, dy),
                    textcoords="offset points",
                    ha=align,
                    va="center",
                    color=color,
                    weight="bold",
                    zorder=5,
                )
            x0, y0 = point("so3former_m")
            x1, y1 = point("so3former")

            if i:
                for key in so3[:2]:
                    parts = counts["allocation"][key]
                    x, y = ax.transAxes.inverted().transform(ax.transData.transform(point(key)))
                    ring = ax.inset_axes([x - 15 / 230, y - 20 / 146, 16 / 230, 16 / 146], zorder=6)
                    ring.pie(
                        [parts[k] for k in PARAMETER_COLORS],
                        colors=colors,
                        startangle=90,
                        radius=1.2,
                        wedgeprops={
                            "width": 1.2 * 0.30,
                            "edgecolor": "white",
                            "linewidth": 0.3,
                            "alpha": PARAMETER_OPACITY,
                        },
                    )
                    ring.add_patch(plt.Circle((0, 0), 1.2 * 0.705, color="white", lw=0))
            right, y = point("esen_sm_cons" if i else "esen_md_d")
            t = np.log(y / y0) / np.log(y1 / y0)
            if not 0 < t < 1:
                raise ValueError(f"{title}: matched MAE outside the M–XL range")
            left = x0 * (x1 / x0) ** t
            for color, lw, z in [("white", 2.8, 2.5), (MUTED, 0.85, 3)]:
                ax.annotate(
                    "",
                    (left, y),
                    (right, y),
                    zorder=z,
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": color,
                        "lw": lw,
                        "shrinkA": 4,
                        "shrinkB": 1,
                        "mutation_scale": 7,
                    },
                )
            ax.annotate(
                f"{right / left:.1f}× faster",
                (np.sqrt(left * right), y),
                (0, -11 if i else 5),
                textcoords="offset points",
                ha="center",
                color=INK,
                weight="bold",
                bbox={"fc": "white", "ec": "none", "pad": 1},
                zorder=5,
            )
            return ax, (x1, y1)

        panel(
            0,
            "Energy evaluation",
            "energy_mae_kcal_mol",
            "Energy MAE (kcal/mol)",
            (1.13, 11),
            [1.5, 2, 3, 4, 6, 8, 10],
        )
        ax, xl_point = panel(
            1,
            "Force evaluation",
            "force_mae_kcal_mol_angstrom",
            "Force MAE (kcal/mol/Å)",
            (0.115, 0.745),
            [0.15, 0.2, 0.3, 0.4, 0.5, 0.6],
        )
        share = tas_fraction
        allocation = counts["allocation"]["so3former"]

        inset = ax.inset_axes([0.057, 0.137, 0.21, 0.31])
        inset.pie(
            [allocation[k] for k in PARAMETER_COLORS],
            colors=colors,
            startangle=90,
            wedgeprops={
                "width": 0.21,
                "edgecolor": "white",
                "linewidth": 0.5,
                "alpha": PARAMETER_OPACITY,
            },
        )
        inset.add_patch(plt.Circle((0, 0), 0.795, color="white", lw=0))
        for text, y, color, size in [
            (f"{share:.0%}", 0.15, INK, 9),
            ("TAS", -0.29, INK, 6.3),
        ]:
            inset.text(
                0, y, text, color=color, fontsize=size, weight="bold", ha="center", va="center"
            )
        ax.text(
            0.162,
            0.441,
            "XL parameters",
            transform=ax.transAxes,
            ha="center",
            fontsize=7.1,
            color=INK,
        )
        ax.annotate(
            "",
            xl_point,
            xytext=(0.247, 0.233),
            textcoords="axes fraction",
            arrowprops={
                "arrowstyle": "-",
                "color": TAS_COLOR,
                "lw": 0.7,
                "shrinkB": 4,
                "connectionstyle": "arc3,rad=.18",
            },
        )
        for x, label in zip([0.03, 0.215, 0.39], PARAMETER_COLORS, strict=True):
            n = allocation[label]
            ax.plot(
                x,
                0.061,
                "o",
                color=PARAMETER_COLORS[label],
                alpha=PARAMETER_OPACITY,
                ms=4,
                transform=ax.transAxes,
            )
            ax.text(
                x + 0.016,
                0.061,
                f"{label} {n / counts['total']:.1%}",
                transform=ax.transAxes,
                va="center",
                fontsize=6.3,
                color=INK,
            )
        base = out / "omol_maes"
        fig.savefig(base.with_suffix(".png"), dpi=300)
        fig.savefig(base.with_suffix(".pdf"))
        plt.close(fig)


def metric_values(metrics):
    return tuple(metrics[k][m] / (kcal / mol) for k in SUBSETS for m in ("energy_mae", "force_mae"))


def table(rows, values, out):
    # Rank full-split results only. Equal values share a rank.
    ranks = []
    for i in range(2 * len(SUBSETS)):
        eligible = {k: v[i] for k, v in values.items() if k != "mace" or i in (6, 7)}
        marks = dict(zip(sorted(set(eligible.values())), (r"\textbf", r"\underline")))
        ranks.append({k: marks[v] for k, v in eligible.items() if v in marks})
    header = (
        r"\begin{tabular}{lc" + "cc" * 5 + "}",
        r"\toprule",
        "Model & Conservative "
        + " ".join(
            rf"& \multicolumn{{2}}{{c}}{{{label}}}"
            for label in (
                "Biomolecules",
                "Electrolytes",
                "Metal complexes",
                "Neutral organics",
                "Total",
            )
        )
        + r" \\",
        r"\cmidrule{3-12}",
        "& " + " ".join("& Energy & Forces" for _ in SUBSETS) + r" \\",
        r"\midrule",
    )
    lines = list(header)
    for key, errors in values.items():
        if not np.allclose(
            errors[-2:],
            [
                rows[key]["energy_mae_kcal_mol"],
                rows[key]["force_mae_kcal_mol_angstrom"],
            ],
        ):
            raise ValueError(f"Total MAEs do not match the figure for {key}")
        count = f"{rows[key]['checkpoint_parameters'] / 1e6:.2g}M"
        label = f"{LABELS[key]} ({count})"
        label += r"$^\dagger$" if key in ESEN else r"$^\ddagger$" if key == "mace" else ""
        if key.startswith("so3former"):
            lines.append(r"\rowcolor{gray!15}")
        errors = [
            rf"{ranks[i][key]}{{{v:.2f}}}" if key in ranks[i] else f"{v:.2f}"
            for i, v in enumerate(errors)
        ]
        lines.append(
            " & ".join((label, r"\xmark" if key in DIRECT else r"\cmark", *errors)) + r" \\"
        )
    (out / "omol4m.tex").write_text("\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""]))


def application(root, out, evaluation=None, benchmark_dir=None):
    out.mkdir(parents=True, exist_ok=True)
    timings = read(root, "timings.json")
    for key in LABELS:
        model = {"so3former_s": "small", "so3former_m": "medium", "so3former": "large"}.get(
            key, key
        )
        if benchmark_dir:
            direct = key in DIRECT
            folder = benchmark_dir / "checkpoint_neighbors" if direct else benchmark_dir
            energy_folder = benchmark_dir / "energy"
            if direct:
                energy_folder /= "checkpoint_neighbors"
            row, energy = [read(d, f"omol_{model}.json") for d in (folder, energy_folder)]
            if (
                row["forward_only"]
                or not energy["forward_only"]
                or any(row[k] != energy[k] for k in ("device", "parameters", "cutoff"))
            ):
                raise ValueError(f"Mismatched energy and force benchmarks for {key}")
            for run in (row, energy):
                if key in ESEN and (
                    run["direct_forces"] != direct
                    or run["max_neighbors"] != (30 if direct else None)
                    or run["neighbor_policy"]
                    != ("fairchem_2.2_non_strict" if direct else "full_cutoff")
                    or run["edges"]
                    != (36761 if direct else 104208) * (8 if run["forward_only"] else 6)
                ):
                    raise ValueError(f"Unexpected neighbor settings for {key}")
            timings[key] = {
                "energy_time_median": np.median(energy["samples_ms"]),
                "energy_num_atoms": energy["physical_atoms"],
                "energy_time_std": np.std(energy["samples_ms"], ddof=1),
                **(
                    {k: row[k] for k in ("neighbor_policy", "max_neighbors")} if key in ESEN else {}
                ),
                "time_median": np.median(row["samples_ms"]),
                "time_std": np.std(row["samples_ms"], ddof=1),
                "num_atoms": row["physical_atoms"],
                "num_params": row["parameters"],
                "gpu": row["device"],
            }
    counts = read(root, "parameters.json")
    if (
        counts["total"] != timings["so3former"]["num_params"]
        or sum(counts["tas_by_layer"].values()) != counts["tas"]
    ):
        raise ValueError("Inconsistent SO3Former-XL parameter counts")
    for key, parts in counts["allocation"].items():
        if sum(parts.values()) != timings[key]["num_params"]:
            raise ValueError(f"Parameter breakdown does not match {key}")
    if counts["allocation"]["so3former"]["Backbone"] != counts["rest"]:
        raise ValueError("Inconsistent XL backbone count")
    values = {
        name: ESEN[name]
        if name in ESEN
        else metric_values(read(evaluation or root, f"{name}.json"))
        for name in LABELS
    }
    rows = {}
    for model, errors in values.items():
        benchmark = timings[model]
        if (
            benchmark["num_atoms"] != 7110
            or benchmark["energy_num_atoms"] != 9480
            or benchmark["gpu"] != timings["so3former"]["gpu"]
        ):
            raise ValueError(f"Inconsistent benchmark: {model}")
        e, f = errors[-2:]
        rows[model] = {
            "checkpoint_parameters": (
                sum(counts["allocation"][model].values())
                if model in counts["allocation"]
                else counts["released_parameters"][model]
            ),
            "energy_mae_kcal_mol": e,
            "force_mae_kcal_mol_angstrom": f,
            "benchmark": benchmark,
            "energy_median_us_per_atom": 1000
            * benchmark["energy_time_median"]
            / benchmark["energy_num_atoms"],
            "energy_std_us_per_atom": 1000
            * benchmark["energy_time_std"]
            / benchmark["energy_num_atoms"],
            "median_us_per_atom": 1000 * benchmark["time_median"] / benchmark["num_atoms"],
            "std_us_per_atom": 1000 * benchmark["time_std"] / benchmark["num_atoms"],
        }
    plot(rows, out, counts)
    table(rows, values, out)
    (out / "omol_tradeoff_results.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
