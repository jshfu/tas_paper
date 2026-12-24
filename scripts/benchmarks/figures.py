"""SPICE throughput and peak memory as a function of system size."""

import json
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator, StrMethodFormatter
from matplotlib.transforms import Bbox

INK = "#192f3b"
TEAL = "#127D72"
GRAY = "#515B68"
RULE = "#cbd5da"
groups = [
    (
        "SO3Former and SO3krates",
        [
            ("so3former_s", "SO3Former S", "S", "#3089bc", "o"),
            ("so3former_m", "SO3Former M", "M", TEAL, "s"),
            ("so3former_l", "SO3Former L", "L", "#073e49", "^"),
            ("so3former_les", "SO3Former-LES*", "LES", "#cd6040", "D"),
            ("so3krates", "SO3krates", "SO3krates", "#ac466b", "v"),
        ],
    ),
    (
        "MACE-OFF23 and MACELES-OFF",
        [
            ("mace_off_s", "MACE-OFF23 S", "S", "#d69331", "o"),
            ("mace_off_m", "MACE-OFF23 M", "M", "#a24a19", "s"),
            ("mace_off_l", "MACE-OFF23 L", "L", "#513221", "^"),
            ("mace_les_off", "MACELES-OFF*", "LES", "#80549f", "D"),
        ],
    ),
    (
        "eSEN architecture proxies",
        [("esen_s", "eSEN S", "S", "#4070b3", "o"), ("esen_l", "eSEN L", "L", "#373867", "^")],
    ),
]


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=4, labelsize=7)
    ax.grid(axis="y", color=RULE, lw=0.5)
    ax.set_axisbelow(True)


@plt.rc_context(
    {
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "pdf.fonttype": 42,
    }
)
def render(path, output):
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    for r in json.loads(path.read_text()):
        if r["status"] == "ok":
            r["time"] = median(r["samples_us_atom"])
            r["gb"] = r["process_peak_bytes"] / 1e9
        records.setdefault(r["model"], {})[r["atoms"]] = r
    fig = plt.figure(figsize=(8.5, 11))
    rows = []
    for col, (title, models) in enumerate(groups):
        x0 = 0.13 + 0.276 * col
        top, bottom = [fig.add_axes([x0, y, 0.247, 0.125]) for y in (0.70, 0.535)]
        top.set_title(title, fontsize=8, weight="bold", pad=10)
        for j, ax in enumerate((top, bottom)):
            style(ax)
            ax.set_xscale("log", base=2)
            ax.set_xlim(970, 184000)
            ax.set_xticks([1185, 4740, 18960, 75840], ["1,185", "4,740", "18,960", "75,840"])
            ax.tick_params(labelbottom=bool(j), labelleft=not col)
            ax.axvline(9480, color="#72848b", ls=":", lw=1)
            ax.text(
                -0.19 if not col else -0.06,
                1.07,
                "abcdef"[col + 3 * j],
                transform=ax.transAxes,
                weight="bold",
                size=10,
            )
        top.set_ylim(25, 106)
        top.set_yticks([30, 50, 70, 90, 100])
        bottom.set_yscale("log")
        bottom.set_ylim(0.085, 180)
        bottom.set_yticks([0.1, 1, 10, 100])
        bottom.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        bottom.yaxis.set_minor_locator(NullLocator())
        if col == 0:
            top.set_ylabel("Relative throughput (%)")
            bottom.set_ylabel("Peak GPU memory (GB)")
        for k, name, short, color, marker in models:
            data = records[k]
            ok = [r for n, r in sorted(data.items()) if r["status"] == "ok"]
            n = [r["atoms"] for r in ok]
            t = np.array([r["time"] for r in ok])
            for ax, values in [(top, 100 * t.min() / t), (bottom, [r["gb"] for r in ok])]:
                ax.plot(
                    n,
                    values,
                    label=short,
                    color=color,
                    marker=marker,
                    ms=3.8,
                    lw=1.15,
                    mec="white",
                    mew=0.35,
                    ls="--" if short == "LES" else "-",
                )
            for size, r in data.items():
                if r["status"] == "oom":
                    bottom.plot(size, 147, marker="x", color=color, ms=6, mew=1.4)
            ref = data[9480]
            rows.append(
                [
                    name,
                    f"{ref['cutoff']:.1f}",
                    f"{ref['time']:.3f}",
                    f"{ref['gb']:.2f}",
                    f"{t.min():.3f}",
                    f"{n[t.argmin()]:,}",
                    f"{max(n):,}",
                ]
            )
        top.legend(
            loc="lower right",
            ncol=2,
            fontsize=6.6,
            columnspacing=0.7,
            borderpad=0.25,
            handlelength=1.3,
            handletextpad=0.35,
            framealpha=0.93,
            edgecolor="none",
        )
    fig.text(0.529, 0.498, "Physical atoms in the periodic water box", ha="center", size=8)
    body = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{9,480 atoms} & \multicolumn{3}{c}{Size sweep}\\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
        r"Model & Cutoff (\AA) & $\mu$s/atom & GB & Best $\mu$s/atom & $N_{\rm best}$ & $N_{\rm max}$\\",
        r"\midrule",
    ]
    for i, row in enumerate(rows):
        if i in (5, 9):
            body.append(r"\midrule")
        row[0] = (
            row[0]
            .rstrip("*")
            .replace("SO3Former ", r"\soformer-")
            .replace("SO3Former-LES", r"\soformer-LES")
            .replace("SO3krates", r"\sokrates")
        )
        body.append(" & ".join(row) + r" \\")

    box = Bbox.from_extents(*(np.array((0.055, 0.48, 0.98, 0.864)) * [8.5, 11, 8.5, 11]))
    fig.savefig(output / "spice_cost.pdf", bbox_inches=box)
    plt.close(fig)
    (output / "spice_cost.tex").write_text(
        "\n".join([*body, r"\bottomrule", r"\end{tabular*}", ""])
    )
