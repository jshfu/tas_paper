"""Spatial comparison of AQP1 force-error estimates and SPICE group rarity."""

import json

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Affine2D
from scipy.ndimage import gaussian_filter

from scripts.aquaporin.ensemble import EV_TO_KCAL_MOL, membrane_predictions
from scripts.aquaporin.ensemble_plot import _group_scale
from scripts.aquaporin.transport import CENTERS
from scripts.common.units import FORCE_UNIT
from scripts.figures.figure4 import PLOT_STYLE

ANGLE = np.deg2rad(32)
GUIDE = "#71f1fa"
COLORS = {
    "All": "#17212b",
    "Protein": "#13816e",
    "Lipid": "#d35c37",
    "Water": "#2878c6",
}


def measurements(data, ensemble, frequency, *, trajectory=None):
    frames, numbers, sites, labels, spread = membrane_predictions(ensemble, data / "initial")
    heavy = np.flatnonzero(numbers != 1)
    calibration = json.loads((ensemble / "calibration.json").read_text())
    counts = json.loads(frequency.read_text())
    if counts["count"] != 951005:
        raise ValueError("Incomplete SPICE training frequencies")
    scales = {g: _group_scale(calibration, g)[0] for g in np.unique(labels)}
    error = spread * EV_TO_KCAL_MOL * [scales[g] for g in labels]
    # One training conformer is the lower bound for absent groups.
    rarity = -np.log10(
        np.array([max(1, counts["groups"].get(g, 0)) for g in labels]) / counts["count"]
    )
    with h5py.File(trajectory or data / "trajectories/so3former_small/down/nvt.h5") as h:
        tr = h["traj/frames"]
        np.testing.assert_array_equal(h["traj/static/atomic_numbers"][:], numbers)
        np.testing.assert_array_equal(tr["step"][frames], frames * 1000)
        box = np.diag(tr["cell"][0]).astype(float)
        if not np.allclose(tr["cell"][frames], np.diag(box)):
            raise ValueError("Expected a fixed orthorhombic cell")
        xyz = np.stack([tr["positions"][i][heavy] for i in frames]) % box
    water = labels == "water"
    lipid = sites.resnames[heavy] == "POPE"
    masks = {
        "All": np.ones(len(labels), bool),
        "Protein": ~(lipid | water),
        "Lipid": lipid,
        "Water": water,
    }
    p = xyz[:, lipid & (sites.names[heavy] == "P"), 2]
    leaf = [p[p < box[2] / 2].mean(), p[p > box[2] / 2].mean()]
    return xyz, box, leaf, masks, (error, np.broadcast_to(rarity, error.shape))


def spatial_means(xyz, box, masks, values):
    """Smooth sums and occupancies separately; profiles use unsmoothed slabs."""
    shape = np.rint(box / 1.5).astype(int)
    step = box / shape
    indices = np.floor(xyz / step).astype(int) % shape
    flat = np.ravel_multi_index(indices.reshape(-1, 3).T, shape)

    def smooth(weights=None):
        counts = np.bincount(flat, weights=weights, minlength=shape.prod())
        return gaussian_filter(counts.reshape(shape).astype(float), 1.6 / step, mode="wrap")

    occupancy = smooth()
    protein = smooth(np.broadcast_to(masks["Protein"], xyz.shape[:2]).ravel()) / occupancy
    fields = [smooth(v.ravel()) / occupancy for v in values]
    profiles = {}
    for label, mask in masks.items():
        bins = indices[:, mask, 2].ravel()
        n = np.bincount(bins, minlength=shape[2])
        profiles[label] = [
            np.bincount(bins, weights=v[:, mask].ravel(), minlength=len(n))
            / np.where(n >= 200, n, np.nan)
            for v in values
        ]
    return step, protein, fields, profiles


def molecular_view(ax, positions, values, norm):
    """Orthographically project shaded heavy-atom spheres with depth testing."""
    x, y, z = positions.T
    depth = x * np.sin(ANGLE) + y * np.cos(ANGLE)
    theta = np.deg2rad(18)
    u = x * np.cos(ANGLE) - y * np.sin(ANGLE)
    v = depth * np.sin(theta) + z * np.cos(theta)
    w = -depth * np.cos(theta) + z * np.sin(theta)
    scale = 12
    width, height = 134 * scale, 92 * scale
    image = np.ones((height, width, 3), dtype=np.float32)
    buffer = np.full((height, width), -np.inf)
    radius = 1.35 * scale
    r = int(np.ceil(radius))
    dy, dx = np.mgrid[-r : r + 1, -r : r + 1] / radius
    dz = np.sqrt(np.maximum(0, 1 - dx**2 - dy**2))
    light = np.maximum(0, -0.38 * dx + 0.48 * dy + 0.79 * dz)
    colors = plt.cm.inferno(norm(values))[:, :3]
    for i, j, d, rgb in zip(
        np.rint(u * scale + width / 2).astype(int),
        np.rint(v * scale + height / 2).astype(int),
        w * scale,
        colors,
    ):
        patch = np.s_[j - r : j + r + 1, i - r : i + r + 1]
        visible = (dz > 0) & (d + radius * dz > buffer[patch])
        buffer[patch][visible] = d + radius * dz[visible]
        l = light[visible, None]
        image[patch][visible] = np.minimum(1, rgb * (0.62 + 0.42 * l) + 0.16 * l**12)
    ax.imshow(image, origin="lower")
    ax.axis("off")


def draw_slice(ax, field, protein, norm, box, step, axis, position, transform):
    k = int(position / step[axis])
    extent = (0, box[0], 0, box[1]) if axis == 2 else (0, box[1], 0, box[2])
    ax.imshow(
        field.take(k, axis=axis).T,
        extent=extent,
        transform=transform,
        origin="lower",
        cmap="inferno",
        norm=norm,
        interpolation="bilinear",
    )
    ax.contour(
        protein.take(k, axis=axis).T,
        levels=[0.5],
        extent=extent,
        transform=transform,
        origin="lower",
        colors="white",
        linewidths=0.44,
        alpha=0.9,
    )


def collect(data, ensemble, frequency, output, *, trajectory=None):
    xyz, box, leaf, masks, values = measurements(data, ensemble, frequency, trajectory=trajectory)
    step, protein, fields, profiles = spatial_means(xyz, box, masks, values)
    solid = ~masks["Water"]
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output / "spatial_release.npz",
        box=box,
        leaf=leaf,
        step=step,
        protein=protein,
        fields=fields,
        positions=xyz[0, solid] - box / 2,
        means=[v.mean(0)[solid] for v in values],
        **profiles,
    )


def render(results, output):
    with np.load(results / "spatial_release.npz") as inputs:
        box, leaf, step, protein, fields, positions, means = (
            inputs[k] for k in ("box", "leaf", "step", "protein", "fields", "positions", "means")
        )
        profiles = {k: inputs[k] for k in COLORS}
    with np.load(results / "so3former_small_down.npz") as trajectory:
        markers = trajectory["marker_z"]
    output.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(PLOT_STYLE):
        elevation = np.deg2rad(24)
        plane_width = 2.90
        pitch = 132 * np.sin(elevation) + 4
        stack_height = 3 * pitch * plane_width / 132
        extra = stack_height - 2.26
        height = 7.7 + extra
        fig = plt.figure(figsize=(7.2, height))

        def panel(x, y, w, h):
            return fig.add_axes([x / 7.2, y / height, w / 7.2, h / height])

        def label(x, y, text, size=8, **kwargs):
            fig.text(x / 7.2, y / height, text, fontsize=size, va="center", **kwargs)

        for col, (title, unit, maximum) in enumerate(
            [
                ("Estimated force error", FORCE_UNIT, 5),
                ("SPICE underrepresentation", r"Rarity  $-\log_{10} f$", 4),
            ]
        ):
            x = 0.06 + col * 3.6
            norm = Normalize(0, maximum)
            label(x + 1.73, 7.52 + extra, title, 11, ha="center", weight="bold")
            bar = fig.colorbar(
                plt.cm.ScalarMappable(norm, "inferno"),
                cax=panel(x + 0.35, 7.26 + extra, 2.77, 0.085),
                orientation="horizontal",
                extend="max",
                ticks=np.arange(maximum + 1),
            )
            bar.outline.set_linewidth(0.35)
            bar.ax.tick_params(length=1.6, pad=1)
            label(x + 1.73, 6.99 + extra, unit, 7.5, ha="center")
            label(x, 6.86 + extra, "ab"[col], 11, weight="bold")

            molecular_view(
                panel(x + 0.14, 4.92 + extra, 3.18, 2),
                positions,
                means[col],
                norm,
            )

            label(x, 4.82 + extra, "cd"[col], 11, weight="bold")
            ax = panel(x + 1.73 - plane_width / 2, 2.63, plane_width, stack_height)
            ax.set(xlim=(-66, 66), ylim=(-1.5 * pitch, 1.5 * pitch))
            ax.axis("off")
            for offset, h in zip([-pitch, 0, pitch], [leaf[0], np.mean(leaf), leaf[1]]):
                tr = (
                    Affine2D()
                    .translate(*(-box[:2] / 2))
                    .rotate(ANGLE)
                    .scale(1, np.sin(elevation))
                    .translate(0, offset)
                    + ax.transData
                )
                draw_slice(ax, fields[col], protein, norm, box, step, 2, h, tr)
                ax.add_patch(
                    Rectangle((0, 0), *box[:2], transform=tr, fill=False, lw=0.4, ec=".25")
                )
                for center in CENTERS:
                    ax.add_patch(Circle(center, 4, transform=tr, fill=False, ec=GUIDE, lw=0.62))

            label(x, 2.48, "eg"[col], 11, weight="bold")
            label(x + 2.18, 2.48, "fh"[col], 11, weight="bold")
            ax = panel(x + 0.34, 0.63, 1.71, 1.71 * box[2] / box[1])
            draw_slice(
                ax,
                fields[col],
                protein,
                norm,
                box,
                step,
                0,
                CENTERS[0, 0],
                ax.transData,
            )
            for edge in (-4, 4):
                ax.plot([CENTERS[0, 1] + edge] * 2, leaf, ls="--", lw=0.65, color=GUIDE)
            ax.set(
                xlabel=r"$y$ (Å)",
                ylabel=r"$z$ (Å)",
                xticks=range(0, 91, 20),
                yticks=range(0, 91, 20),
            )
            profile = panel(x + 2.20, 0.63, 1.25, 1.71 * box[2] / box[1])
            z = (np.arange(fields[col].shape[2]) + 0.5) * step[2]
            for name, color in COLORS.items():
                all_atoms = name == "All"
                (line,) = profile.plot(
                    profiles[name][col],
                    z,
                    color=color,
                    label=name,
                    lw=1.8 if all_atoms else 1.05,
                    zorder=4 if all_atoms else 2,
                )
                if all_atoms:
                    line.set_path_effects(
                        [patheffects.withStroke(linewidth=2.8, foreground="white")]
                    )
            for h in leaf:
                profile.axhline(h, ls="--", lw=0.55, color=".6", zorder=0)
            for h, style in zip(markers, (":", ":", "-."), strict=True):
                profile.axhline(h, xmax=0.76, ls=style, lw=0.72, color=".32", zorder=1)
            for h, name in [(markers[:2].mean(), "NPA"), (markers[2], "ar/R")]:
                profile.text(
                    0.79,
                    h,
                    name,
                    transform=profile.get_yaxis_transform(),
                    va="center",
                    fontsize=6.6,
                    color="#37434f",
                )
            profile.set(
                ylim=(0, box[2]),
                xlim=(0, 5.5),
                xticks=range(6),
                yticks=range(0, 91, 20),
                xlabel=unit,
            )
            profile.tick_params(axis="y", labelleft=False)
            profile.grid(axis="y")
        fig.legend(
            *profile.get_legend_handles_labels(),
            loc="lower center",
            ncols=4,
            bbox_to_anchor=(0.5, 0.002),
            frameon=False,
            handlelength=2.2,
            fontsize=8,
        )
        for ext in ("pdf", "png"):
            fig.savefig(output / f"aqp_spatial.{ext}", dpi=450)
        plt.close(fig)
