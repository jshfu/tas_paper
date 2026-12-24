"""AQP1 pore profiles, individual tracks, crossings and osmotic permeability."""

import json

import numpy as np
import pymupdf as pdf
from matplotlib import pyplot as plt

from scripts.common.drawing import FIGURE_AXES_RC

MODEL_COLORS = ("#5B7FA5", "#E07067")
BORDER = ("#2D3E50", "#C0392B")
ZHU_COLOR = "#478575"
TRACK_COLORS = ("#757575", "#bc2e2e")
PLOT_STYLE = {
    **FIGURE_AXES_RC,
    "font.size": 7,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "axes.labelpad": 2.5,
    "axes.axisbelow": True,
    "grid.color": ".92",
    "grid.linewidth": 0.45,
    "mathtext.fontset": "dejavusans",
}


def permeability(axis, paired):
    # Literature values and uncertainties in 10^-14 cm³/s.
    labels = [
        "Zhu\n2004",
        "CHARMM36m",
        "MLFF",
        "Walz\n1994",
        "Zeidel\n1992",
        "van Hoek &\nVerkman 1992",
        "Boytsov\n2020",
    ]
    x = [0, 1, 2, 3.4, 4.4, 5.4, 6.4]
    values = [7.10, 0, 0, 5.43, 11.70, 6.00, 24.00]
    label_heights = values.copy()
    for i, method in enumerate(("charmm36m", "so3former_small"), 1):
        row = paired[method]
        values[i] = row["paired"]["pf_cm3_s"] * 1e14
        for direction, offset in (("down", -0.12), ("up", 0.12)):
            value = row[direction]["pf_cm3_s"] * 1e14
            label_heights[i] = max(label_heights[i], value)
            axis.scatter(
                i + offset,
                value,
                s=12,
                color=BORDER[i - 1],
                edgecolor="white",
                linewidth=0.4,
                zorder=4,
            )
    bars = axis.bar(x, values, width=0.68, color=[ZHU_COLOR, *MODEL_COLORS, *(["#a4a4a4"] * 4)])
    for i, error in ((0, 0.9), (6, 1)):
        axis.errorbar(x[i], values[i], yerr=error, fmt="none", color="0.2", capsize=2, lw=0.8)
    for i, (bar, value, offset) in enumerate(
        zip(bars, values, [1.1, 0.7, 0.7, 0.2, 0.2, 0.2, 1.2])
    ):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            max(value, label_heights[i]) + offset,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
        )
    axis.set_xticks(x, labels, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
    axis.set_ylim(0, 32)
    axis.set_yticks([0, 10, 20, 30])
    axis.grid(axis="y")
    axis.set_ylabel(r"$p_f$ ($10^{-14}$ cm$^3$ s$^{-1}$)")
    axis.axvline(2.7, color=".75", ls=":", lw=0.7)
    for pos, group in ((1, "Simulation"), (4.9, "Experiment")):
        axis.text(pos, 29, group, ha="center", fontsize=7)


def profiles(axes, runs):
    for data, label, color in zip(runs, ("CHARMM36m", "MLFF"), MODEL_COLORS, strict=True):
        z = data["z_bin"]
        duration = np.ptp(data["time_ps"]) / 1000
        for axis, key in zip(axes, ("density", "cos_theta"), strict=True):
            y = data[key]
            mean, sd = np.nanmean(y, axis=0), np.nanstd(y, axis=0, ddof=1)
            axis.plot(z, mean, color=color, lw=1.4, label=f"{label} ({duration:.2f} ns)")
            axis.fill_between(z, mean - sd, mean + sd, color=color, alpha=0.25, lw=0)
    for axis in axes:
        for z, label in zip(runs[1]["marker_z"], ("NPA", None, "ar/R"), strict=True):
            arg = label == "ar/R"
            axis.axvline(
                z,
                color=".45" if arg else ".25",
                ls="-." if arg else ":",
                lw=1.1,
                label=label,
            )
        for z in runs[1]["leaflets"]:
            axis.axvline(z, color=".7", lw=0.8, ls="--")
        axis.grid(axis="y")
        axis.set_xlabel(r"$z$ (Å)")
    axes[0].set_ylabel(r"Density (Å$^{-1}$)")
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        fontsize=7,
        handlelength=1.5,
        columnspacing=0.7,
        frameon=False,
    )
    axes[1].axhline(0, color=".4", lw=0.8)
    axes[1].set(ylabel=r"$\langle\cos\theta\rangle$", ylim=(-1.05, 1.05))


def crossings(ax, paired_runs):
    """Sum complete passages over both drives at matched elapsed times."""
    for (down, up), label, color in zip(
        paired_runs, ("CHARMM36m", "MLFF"), MODEL_COLORS, strict=True
    ):
        if not np.array_equal(down["time_ps"], up["time_ps"]):
            raise ValueError("Both drives must cover the same time grid")
        times = np.sort(np.concatenate([down["events"][:, 0], up["events"][:, 0]])) / 1000
        end = down["time_ps"][-1] / 1000
        count = np.count_nonzero(times >= 1.5)
        rate, sd = count / (end - 1.5), np.sqrt(count) / (end - 1.5)
        t = np.linspace(1.5, end, 200)
        fit = len(times) - count + rate * (t - 1.5)
        err = sd * (t - 1.5)
        ax.fill_between(t, fit - err, fit + err, color=color, alpha=0.22, lw=0)
        ax.plot(t, fit, color=color, lw=1.15, alpha=0.9)
        ax.step(
            np.r_[0, times, end],
            np.r_[np.arange(len(times) + 1), len(times)],
            where="post",
            color=color,
            lw=1.5,
            zorder=3,
            label=rf"{label} ({rate:.1f} ± {sd:.1f} ns$^{{-1}}$)",
        )
    ax.set(xlim=(0, end), xlabel="Time per run (ns)", ylabel="Crossings (both drives)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y")
    ax.legend(loc="upper left", frameon=False, fontsize=6.8, handlelength=1.4)


def smooth(z):
    """31-frame centered mean within each uninterrupted visible segment."""
    valid = np.flatnonzero(np.isfinite(z))
    for run in np.split(valid, np.where(np.diff(valid) > 1)[0] + 1):
        if len(run) < 3:
            continue
        index = np.arange(len(run))
        lo, hi = np.maximum(0, index - 15), np.minimum(len(run), index + 16)
        sums = np.r_[0.0, np.cumsum(z[run])]
        z[run] = (sums[hi] - sums[lo]) / (hi - lo)
    return z


def ordered_tracks(data, keep, low, high):
    """Alternate at the pore center, independently of visits to either mouth."""
    center = (low + high) / 2
    central, peripheral = [], []
    for col in np.flatnonzero(keep.any(axis=0)):
        z = data["z"][:, col].astype(float)
        z[(z < low - 8) | (z > high + 8)] = np.nan
        smooth(z)
        inside = keep[:, col]
        # Use the first midplane intersection of the actual plotted line.
        delta = z - center
        hits = np.flatnonzero(inside[:-1] & inside[1:] & (delta[:-1] * delta[1:] <= 0))
        if hits.size:
            i = hits[0]
            fraction = delta[i] / (delta[i] - delta[i + 1]) if delta[i] else 0
            central.append((i + fraction, col, z))
        else:
            peripheral.append((np.argmax(inside), col, z))
    for group in (peripheral, central):
        for i, (_, col, z) in enumerate(sorted(group)):
            yield col, z, TRACK_COLORS[i % 2]


def passage(ax, data):
    """Illustrate one complete downward passage from the supplied trajectory."""
    t, z = data["time_ps"], data["z"].astype(float)
    events = data["events"]
    ((end, oxygen, channel, _),) = events[(events[:, 0] == 907) & (events[:, 3] == -1)]
    inside = data["channel"] == channel
    box_z = float(data["box_z"])
    low, high = box_z * np.array([0.375, 0.625])
    target = np.flatnonzero(data["oxygen_index"] == oxygen).item()
    start = np.flatnonzero((t < end) & (z[:, target] > high))[-1]
    if not (
        t[start] == 330
        and t[end] == end
        and inside[start + 1 : end, target].all()
        and z[end, target] < low
    ):
        raise ValueError("Expected the complete 330–907 ps passage in the supplied trajectory")

    window = (t >= 100) & (t <= 1100)
    for j in np.flatnonzero((inside & window[:, None]).any(axis=0)):
        if j == target:
            continue
        idx = np.flatnonzero(inside[:, j] & window)
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            # Omit short visits and those confined to the exit vestibule.
            if len(run) < 11 or z[run, j].max() < 0.46 * box_z:
                continue
            k = np.arange(len(run))
            a, b = np.maximum(0, k - 5), np.minimum(len(run), k + 6)
            total = np.r_[0.0, z[run, j].cumsum()]
            ax.plot(
                t[run] / 1000, (total[b] - total[a]) / (b - a), color="#96a3ac", lw=0.58, alpha=0.64
            )

    red = "#c0392b"
    for plane in (low, high):
        ax.axhline(plane, color=".48", ls="--", lw=0.65)
    times = t[start : end + 1] / 1000
    raw = z[start : end + 1, target]
    ax.plot(times, raw, color=red, lw=0.5, alpha=0.26)
    # Shorten the symmetric moving average to preserve the measured endpoints.
    k = np.arange(len(times))
    w = np.minimum(np.minimum(k, k[::-1]), 5)
    total = np.r_[0.0, raw.cumsum()]
    ax.plot(times, (total[k + w + 1] - total[k - w]) / (2 * w + 1), color=red, lw=1.5)
    ax.scatter(times[[0, -1]], raw[[0, -1]], s=18, color=red, edgecolor="white", lw=0.6, zorder=4)
    for x, y, label in [(times[0], high + 1.4, "Entry"), (times[-1], low - 3.1, "Exit")]:
        ax.text(x, y, label, ha="center", color=red, fontsize=7, fontweight="bold")
    ax.set(
        xlim=(0.1, 1.1),
        ylim=(31, 64),
        xticks=0.1 + np.arange(6) / 5,
        yticks=[35, 40, 45, 50, 55, 60],
        xlabel="Time (ns)",
        ylabel=r"Water O $z$ (Å)",
    )
    ax.set_title("Downward drive", fontsize=7, color="#54636d")


def tracks(ax, data, channel):
    low, high = data["box_z"] * np.array([0.375, 0.625])
    times = data["time_ps"] / 1000
    keep = data["channel"] == channel
    events = data["events"][data["events"][:, 2] == channel]
    colors = {}
    for col, z, color in ordered_tracks(data, keep, low, high):
        inside = keep[:, col]
        colors[data["oxygen_index"][col]] = color
        visible = np.where(inside, z, np.nan)
        central = np.any(np.abs(visible - (low + high) / 2) < 3)
        ax.plot(
            times, visible, color=color, lw=0.5 if central else 0.3, alpha=0.85 if central else 0.18
        )
    for z in (low, high):
        ax.axhline(z, ls="--", color=".2", lw=0.9, alpha=0.65)
    down = np.count_nonzero(events[:, 3] < 0)
    counts = rf"Channel {channel + 1}: {down}$\downarrow$ {len(events) - down}$\uparrow$"
    # Stack simultaneous exits vertically, never offsetting their times.
    width_pt = ax.get_position().width * ax.figure.get_figwidth() * 72
    gap_ps = 5000 * 4.6 / width_pt
    for sign, plane, marker in ((-1, low, "v"), (1, high, "^")):
        last = []
        for t, oxygen, _, _ in events[events[:, 3] == sign]:
            lane = next((i for i, prev in enumerate(last) if t - prev >= gap_ps), len(last))
            if lane == len(last):
                last.append(t)
            last[lane] = t
            ax.scatter(
                t / 1000,
                plane + sign * (1.7 + lane * 1.4),
                marker=marker,
                s=15,
                color=colors[oxygen],
                edgecolor="#222222",
                linewidth=0.35,
                clip_on=False,
                zorder=5,
            )
    ax.set_title(counts, fontsize=9)


def style_cutaway(page, scale):
    """Retypeset the illustration's four editable labels at final print size."""
    labels = page.get_text("dict", flags=0)["blocks"]
    for block in labels:
        page.add_redact_annot(block["bbox"], fill=False)
    page.apply_redactions(images=0, graphics=0)
    # Composite the two oversized images, masks and gradients once at their
    # printed size. Reinsert the four labels below as selectable text.
    image = page.get_pixmap(matrix=pdf.Matrix(scale * 450 / 72, scale * 450 / 72))
    for xref in page.get_contents():
        page.parent.update_stream(xref, b"")
    page.clean_contents()
    page.insert_image(page.rect, stream=image.tobytes("jpg", jpg_quality=96), keep_proportion=False)
    for block in labels:
        for line in block["lines"]:
            for span in line["spans"]:
                page.insert_text(
                    span["origin"],
                    span["text"],
                    fontname="helv",
                    fontsize=7.5 / scale,
                    color=pdf.sRGB_to_pdf(span["color"]),
                )


def assemble(out, cutaway):
    """Place vector panels by their lower-left corners in PDF points."""
    with pdf.open() as document:
        page = document.new_page(width=518.4, height=580)
        for name, x, bottom, scale in [
            (cutaway, 28.8, 239.764, 0.4096),
            (out / "profiles.pdf", 0, 403.927, 1.00005),
            (out / "tracks.pdf", 0, 580, 1),
            (out / "crossings.pdf", 175.68, 580, 1),
            (out / "permeability.pdf", 351.36, 580, 1),
        ]:
            with pdf.open(name) as panel:
                if name == cutaway:
                    style_cutaway(panel[0], scale)
                box = panel[0].rect
                area = pdf.Rect(x, bottom - box.height * scale, x + box.width * scale, bottom)
                page.show_pdf_page(area, panel, 0)
        for x, baseline, letter, title in [
            (0, 10, "a", "Aquaporin in the membrane"),
            (0, 249.615, "b", "Pore water density"),
            (263.52, 249.615, "c", "Water dipole orientation"),
            (0, 415.935, "d", "Water trajectories"),
            (175.68, 415.935, "e", "Cumulative crossings"),
            (351.36, 415.935, "f", "Single-channel permeability"),
        ]:
            for offset, text in ((0, letter), (13, title)):
                page.insert_text(
                    (x + offset, baseline),
                    text,
                    fontname="hebo",
                    fontsize=8.5,
                    color=pdf.sRGB_to_pdf(0x27323B),
                )
        document.save(out / "aquaporin3.pdf", deflate=True, garbage=4)
        page.get_pixmap(dpi=360).save(out / "aquaporin3.png")


def render(analysis, cutaway, out):
    out.mkdir(parents=True, exist_ok=True)
    methods = ("charmm36m", "so3former_small")
    scores = {m: json.loads((analysis / f"{m}.json").read_text()) for m in methods}
    runs = []
    paired_runs = []
    for method in methods:
        with np.load(analysis / f"{method}_down.npz") as data:
            runs.append(dict(data))
        with np.load(analysis / f"{method}_up.npz") as data:
            paired_runs.append((runs[-1], {key: data[key] for key in ("time_ps", "events")}))
    with plt.rc_context(PLOT_STYLE):
        for name in ("tracks", "profiles", "crossings", "permeability"):
            wide = name == "profiles"
            fig = plt.figure(figsize=(7.2, 2.08) if wide else (2.32, 2.2))
            fig.subplots_adjust(
                left=0.065 if wide else 0.18,
                right=0.99 if wide else 0.97,
                top=0.87 if wide else 0.90,
                bottom=0.21 if wide else 0.34,
                wspace=0.28,
            )
            if wide:
                profiles(fig.subplots(1, 2, sharex=True), runs)
            elif name == "tracks":
                passage(fig.subplots(), runs[1])
            elif name == "crossings":
                crossings(fig.subplots(), paired_runs)
            else:
                permeability(fig.subplots(), scores)
            fig.savefig(out / f"{name}.pdf")
            plt.close(fig)
    assemble(out, cutaway)
