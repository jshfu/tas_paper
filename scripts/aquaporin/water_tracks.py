"""Plot water passages for both pressure directions and all four AQP1 pores."""

import numpy as np
from matplotlib import pyplot as plt

from scripts.figures.figure4 import PLOT_STYLE, tracks

ROWS = (
    ("charmm36m_up", r"CHARMM36m, upward drive ($+z$)", 1),
    ("so3former_small_up", r"SO3Former-S, upward drive ($+z$)", 1),
    ("charmm36m_down", r"CHARMM36m, downward drive ($-z$)", -1),
    ("so3former_small_down", r"SO3Former-S, downward drive ($-z$)", -1),
)


def render(analysis, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(PLOT_STYLE)
    fig, axes = plt.subplots(4, 4, figsize=(9.0, 10.2), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.07, top=0.93, wspace=0.13, hspace=0.52)
    for (key, title, direction), row in zip(ROWS, axes, strict=True):
        path = analysis / f"{key}.npz"
        with np.load(path) as arrays:
            data = dict(arrays)
        if data["time_ps"][0] > 1.0 or not np.isclose(data["time_ps"][-1], 5000.0):
            raise ValueError(f"{key}: expected one 5 ns production trajectory")
        if np.count_nonzero(data["events"][:, 3] == direction) == 0:
            raise ValueError(f"{key}: no crossings in the stated drive direction")
        for channel, ax in enumerate(row):
            tracks(ax, data, channel)
        low, high = data["box_z"] * np.array([0.375, 0.625])
        row[0].set_ylim(low - (12 if direction < 0 else 5), high + (9 if direction > 0 else 5))
        row[0].set_ylabel(r"Water O $z$ (Å)", fontsize=9.4)
        for ax in row:
            ax.set_xlim(0, 5)
            ax.set_xticks(range(6))
            ax.tick_params(labelsize=8.5, length=3)
        left, right = row[0].get_position(), row[-1].get_position()
        fig.text(
            (left.x0 + right.x1) / 2,
            left.y1 + 0.03,
            title,
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    fig.supxlabel("Time (ns)", x=0.535, y=0.014, fontsize=10)
    fig.savefig(out / "aqp_si_water_tracks.png", dpi=300)
    plt.close(fig)
