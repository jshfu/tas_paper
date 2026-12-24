"""OMol-4M fixed-width TAS comparisons and supplementary tables."""

import csv

from scripts.common.messages import edge_message

families = {
    "esen32": "eSEN-32",
    "esen": "eSEN-64",
    "visnet": "ViSNet",
    "mace": "MACE",
    "so3former": "SO3Former",
}
sizes = {"tas_s": "S", "tas_m": "M", "tas_l": "L"}


EVALUATION_EPOCH = 10


def table(path, body, spec):
    path.write_text(
        "\n".join(
            [
                r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + spec + "@{}}",
                r"\toprule",
                *body,
                r"\bottomrule",
                r"\end{tabular*}",
                "",
            ]
        )
    )


def line(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def hyperparameters(folder, family, records):
    descriptions = {
        "esen": ("2", "2", "32 Gaussian", "Spectral atom-wise", "32, 64, 128"),
        "visnet": ("3", "2", "32 exponential-normal", "Vector gating", "64, 256"),
        "mace": ("2", "3", "8 Bessel", "Correlation-3 product", "32, 256"),
        "so3former": (
            "3",
            "3",
            r"32 \arch{PhysNet}",
            "Spectral atom-wise",
            "96/24/16/8, 512/512/512/512",
        ),
    }
    layers, degree, basis, native, widths = descriptions[family]
    headers = [
        ("Interaction layers", layers),
        (r"$\ell_{\max}$", degree),
        (r"Radial basis (5\,\AA{} cutoff)", basis),
        ("Native update", native),
        ("Native widths", widths),
    ]
    headers += {
        "esen": [(r"$m_{\max}$", "2"), ("Sphere, hidden and edge widths", "Equal")],
        "visnet": [("Attention heads", "8")],
        "mace": [("Residual skip", "Species-agnostic linear projection")],
        "so3former": [(r"Geometry shift widths ($\ell=1,2,3$)", "2/2/2")],
    }[family]
    if family == "so3former":
        models = [f"{f}_{v}" for f, v in records if f == family]
        headers.append(("Edge message", edge_message("omol", *models)))
    headers += [
        ("Training batch size", {"visnet": "128 (64 for wide)", "mace": "64"}.get(family, "128")),
        (
            "Evaluation epoch",
            records[family, "native"]["completed_epochs"],
        ),
    ]
    body = [line(k, r"\multicolumn{3}{r}{" + str(v) + "}") for k, v in headers]
    body += [r"\midrule", line("TAS configuration", "S", "M", "L"), r"\midrule"]
    so3 = family == "so3former"
    body += [
        line("GTC hidden width", *((24, 48, 96) if so3 else (16, 32, 64))),
        line("GSA conditioning width", 32, 128, 256),
        line("Scalar input rank", *((2, 4, 6) if so3 else (4, 8, 16))),
        line(
            "Angular ranks",
            *(
                ("2/2/2", "4/4/4", "12/8/4")
                if so3
                else ["/".join([str(rank)] * int(degree)) for rank in [4, 8, 16]]
            ),
        ),
    ]
    for f in ["esen32", "esen"] if family == "esen" else [family]:
        suffix = " (" + families[f] + ")" if family == "esen" else ""
        body.append(
            line(
                "Scalar block size" + suffix,
                *((2, 4, 16) if so3 else (4, 8, 8 if f in ("esen32", "mace") else 16)),
            )
        )
        body.append(
            line(
                "Parameters" + suffix,
                *[f"{records[f, v]['parameters']:,}".replace(",", r"\,") for v in sizes],
            )
        )
    table(folder / f"omol_scaling_{family}.tex", body, "lrrr")


def costs(folder, records):
    folder.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    import numpy as np

    from scripts.common.drawing import (
        FEATURE_COLOR,
        FIGURE_AXES_RC,
        TAS_COLOR,
    )

    plt.rcParams.update({**FIGURE_AXES_RC, "font.size": 7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.15))
    fig.subplots_adjust(left=0.077, right=0.985, bottom=0.16, top=0.75, wspace=0.23)
    colors = [FEATURE_COLOR, "#a9d6ce", "#54ab9e", TAS_COLOR]
    for j, (ax, metric, title) in enumerate(
        zip(axes, ["median_us_atom", "peak_gb"], ["Inference time", "Peak GPU memory"])
    ):
        ax.set_title(title, fontsize=8.5, weight="bold")
        ax.text(-0.12, 1.06, "ab"[j], transform=ax.transAxes, weight="bold", size=9)
        ax.axhline(1, color=".45", lw=0.65, ls=":", zorder=0)
        for i, (variant, label) in enumerate(
            zip(["wide", *sizes], ["Wide", "TAS-S", "TAS-M", "TAS-L"])
        ):
            ratios = []
            for f in families:
                target = ("esen", "native") if (f, variant) == ("esen32", "wide") else (f, variant)
                ratios.append(records[target][metric] / records[f, "native"][metric])
            ax.bar(
                np.arange(5) + 0.185 * (i - 1.5), ratios, width=0.17, color=colors[i], label=label
            )
        ax.set_xticks(range(5), families.values(), fontsize=6.1)
        ax.set_ylabel("Ratio to baseline")
        ax.set_ylim(0, 16 if j == 0 else 8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.savefig(folder / "tas_cost.pdf")
    plt.close(fig)
    body = [
        line("Backbone", "Update", "Parameters", "Force MAE", r"$\mu$s/atom", "Peak (GB)"),
        r"\midrule",
    ]
    for f, name in families.items():
        if f != "esen32":
            body.append(r"\addlinespace[3pt]")
        for v in ["native", *sizes, "wide"]:
            if (f, v) not in records:
                continue
            r = records[f, v]
            body.append(
                line(
                    name if v == "native" else "",
                    r["label"],
                    f"{r['parameters']:,}".replace(",", r"\,"),
                    f"{r['force_mae_mev_angstrom']:.2f}",
                    f"{r['median_us_atom']:.3f}",
                    f"{r['peak_gb']:.2f}",
                )
            )
    table(folder / "tas_cost.tex", body, "llrrrr")


def tas_comparison(root, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator, StrMethodFormatter

    from scripts.common.drawing import FIGURE_AXES_RC, TAS_COLOR
    from scripts.common.units import FORCE_UNIT

    data = measurements(root)
    series = {
        "mace": ("MACE", "#B85219"),
        "so3former": ("SO3Former", TAS_COLOR),
        "visnet": ("ViSNet", "#3865AD"),
        "esen32": ("eSEN-32", "#96634A"),
        "esen": ("eSEN-64", "#805197"),
    }
    sizes = {"S": 4.7, "M": 6.3, "L": 8.2}
    plt.rcParams.update({**FIGURE_AXES_RC, "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.2, 4))
    fig.subplots_adjust(left=0.115, right=0.97, bottom=0.157, top=0.87)
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(1.48, 41),
        ylim=(0.39, 1.48),
        xlabel="Energy and force inference time (µs/atom)",
        ylabel=f"Force MAE ({FORCE_UNIT})",
    )
    ax.set_xticks([1.5, 2, 3, 4, 6, 8, 10, 15, 20, 30, 40])
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 1, 1.2, 1.4])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=7.5, length=3)
    ax.grid(axis="y", color="#E5E9EC", lw=0.55)
    ax.set_axisbelow(True)
    fig.text(0.04, 0.932, "TAS scaling on OMol-4M", ha="left", va="center", size=11, weight="bold")
    baselines = [("native", "s", 1), ("wide", "D", 0.48)]
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ms=ms, lw=0, color="#515B68", label=s)
            for s, ms in sizes.items()
        ]
        + [
            Line2D(
                [],
                [],
                marker=marker,
                ms=5.8,
                lw=0,
                mfc="white",
                mew=1.3,
                color="#515B68",
                alpha=alpha,
                label=variant.capitalize(),
            )
            for variant, marker, alpha in baselines
        ],
        loc="center right",
        bbox_to_anchor=(0.98, 0.932),
        ncol=5,
        handlelength=1,
        columnspacing=1,
        handletextpad=0.45,
        frameon=False,
    )
    for key, (name, color) in series.items():
        group = {
            r["label"][-1]: r
            for (family, _), r in data.items()
            if family == key and r["label"].startswith("TAS-")
        }
        assert group.keys() == sizes.keys()
        x, y, err = [
            [float(group[s][field]) for s in sizes]
            for field in ("median_us_atom", "force_mae_kcal_mol_angstrom", "sd_us_atom")
        ]
        ax.plot(x, y, lw=1.35, color=color)
        for i, ms in enumerate(sizes.values()):
            ax.errorbar(
                x[i],
                y[i],
                xerr=err[i],
                fmt="o",
                color=color,
                ms=ms,
                mec="white",
                mew=0.65,
                elinewidth=0.7,
                zorder=4,
            )
        offset = {"mace": (7, 0), "so3former": (7, -1)}.get(key, (8, 0))
        ax.annotate(
            name,
            (x[0], y[0]),
            offset,
            textcoords="offset points",
            color=color,
            ha="left",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
            weight="semibold",
            fontsize=8.5,
        )
        for variant, marker, alpha in baselines:
            if (key, variant) not in data:
                continue
            row = data[key, variant]
            time, mae = row["median_us_atom"], row["force_mae_kcal_mol_angstrom"]
            if variant == "wide":
                base = data[key, "native"]
                ax.plot(
                    [base["median_us_atom"], time],
                    [base["force_mae_kcal_mol_angstrom"], mae],
                    ls="--",
                    color=color,
                    alpha=0.28,
                    lw=1,
                    zorder=1,
                )
            ax.errorbar(
                time,
                mae,
                xerr=row["sd_us_atom"],
                fmt=marker,
                ms=4.4 if variant == "native" else 5.8,
                mfc="white",
                color=color,
                mew=1.1,
                alpha=alpha,
                elinewidth=0.7,
                zorder=5,
            )
    for ext in ("png", "pdf"):
        fig.savefig(output / f"tas_only.{ext}", dpi=300)
    plt.close(fig)


def measurements(root):
    records = {}
    with (root / "scaling.csv").open() as stream:
        for row in csv.DictReader(stream):
            _, family, variant = row["model"].split("_", 2)
            if (family, variant) in records or int(row["completed_epochs"]) != EVALUATION_EPOCH:
                raise ValueError(f"Duplicate or mismatched epoch for {row['model']}")
            row["parameters"] = int(row["parameters"])
            for name in (
                "median_us_atom",
                "sd_us_atom",
                "peak_gb",
                "force_mae_mev_angstrom",
                "force_mae_kcal_mol_angstrom",
            ):
                row[name] = float(row[name])
            records[family, variant] = row
    expected = {(f, v) for f in families for v in ("native", "wide", *sizes)} - {("esen32", "wide")}
    if records.keys() != expected:
        raise ValueError(f"Unexpected scaling series: {records.keys() ^ expected}")
    return records
