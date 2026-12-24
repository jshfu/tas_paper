"""Publication typography and projected atom and bond geometry."""

import numpy as np
from ase.data import covalent_radii
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Polygon
from scipy.spatial import cKDTree

TAS_COLOR = "#127D72"
TAS_ARROW = {
    "arrowstyle": "-|>",
    "color": TAS_COLOR,
    "alpha": 0.34,
    "lw": 0.65,
    "mutation_scale": 5,
    "shrinkA": 1.8,
    "shrinkB": 1.8,
}
FEATURE_COLOR = "#515B68"
# GSA, GTC and the remaining message-passing backbone, in display order.
PARAMETER_COLORS = {"GSA": "#347BB6", "GTC": "#E4A044", "Backbone": "#748298"}
PARAMETER_OPACITY = 0.6
FIGURE_AXES_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "text.color": "#27323b",
    "axes.labelcolor": "#27323b",
    "axes.edgecolor": "#54636d",
    "xtick.color": "#37434f",
    "ytick.color": "#37434f",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.top": False,
    "ytick.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
}

ELEMENT_COLORS = {
    1: "#DCE5ED",
    6: "#54647A",
    7: "#3869C3",
    8: "#CE4E55",
    9: "#67AC71",
    15: "#DE8F44",
    16: "#DAAA3B",
    17: "#4A9B66",
}


def bonds(numbers, xyz):
    pairs = cKDTree(xyz).query_pairs(2.8, output_type="ndarray")
    i, j = pairs.T
    distance = np.linalg.norm(xyz[i] - xyz[j], axis=-1)
    allowed = 1.16 * (covalent_radii[numbers[i]] + covalent_radii[numbers[j]]) + 0.06
    valid = (distance > 0.45) & (distance < allowed)
    valid &= ~((numbers[i] == 1) & (numbers[j] == 1))
    return pairs[valid]


def draw_stick(ax, start, end, r_start, r_end, colors, radius, layer, opacity=1.0):
    """Project a shaded cylinder whose ends follow the atom silhouettes."""
    delta = end - start
    length = np.linalg.norm(delta)
    if length <= r_start + r_end:
        return  # Foreshortened sticks are hidden by overlapping atom silhouettes.
    tangent = delta / length
    normal = np.array([-tangent[1], tangent[0]])
    if normal[1] < 0:
        normal = -normal

    def strip(lo, hi, s_lo, s_hi, color, zorder):
        across = np.linspace(lo * radius, hi * radius, 7)
        # A tiny underlap prevents white hairlines at the sphere/rod boundary.
        start_rim = np.sqrt(r_start**2 - across**2) - 0.012
        end_rim = length - np.sqrt(r_end**2 - across**2) + 0.012
        left = start + s_lo(start_rim)[:, None] * tangent + across[:, None] * normal
        right = start + s_hi(end_rim)[:, None] * tangent + across[:, None] * normal
        ax.add_patch(
            Polygon(
                np.concatenate((left, right[::-1])),
                closed=True,
                facecolor=1 - opacity * (1 - color),
                edgecolor="none",
                zorder=zorder,
            )
        )

    def rim(v):
        return v

    def midpoint(v):
        return np.clip(np.full_like(v, length / 2), r_start, length - r_end)

    # Homonuclear bonds are one uninterrupted shape, not joined half-sticks.
    if len(colors) == 1:
        sections = [(rim, rim, colors[0])]
    else:
        sections = [(rim, midpoint, colors[0]), (midpoint, rim, colors[1])]
    for lo, hi, base in sections:
        strip(-1, 1, lo, hi, base * 0.68, layer)
        strip(-0.73, 0.82, lo, hi, 0.86 * base + 0.14, layer + 0.1)
        strip(0.11, 0.68, lo, hi, 0.66 * base + 0.34, layer + 0.2)


def draw_projected_molecule(ax, numbers, xyz, *, dense=False, opacity=None):
    """Draw the atoms and bonds in camera coordinates, ordered back to front."""
    elements = [np.asarray(to_rgb(ELEMENT_COLORS.get(n, "#8C72A1"))) for n in numbers]
    radii = np.where(numbers == 1, 0.20, 0.32) * (0.92 if dense else 1.0)
    order = [(p[2], 0, i, i) for i, p in enumerate(xyz)]
    for i, j in bonds(numbers, xyz):
        order.append(((xyz[i, 2] + xyz[j, 2]) * 0.5, 1, i, j))
    for layer, (_, bond, i, j) in enumerate(sorted(order), 2):
        px, py = xyz[i, :2]
        base = elements[i]
        strength = 1.0 if opacity is None else 0.5 * (opacity[i] + opacity[j])
        if bond:
            colors = (base,) if numbers[i] == numbers[j] else (base, elements[j])
            radius = (0.074 if dense else 0.090) * (0.85 if min(numbers[i], numbers[j]) == 1 else 1)
            draw_stick(
                ax, xyz[i, :2], xyz[j, :2], radii[i], radii[j], colors, radius, layer, strength
            )
        else:
            r = radii[i]
            ax.add_patch(
                Circle(
                    (px, py), r, color=1 - strength * (1 - base * 0.64), linewidth=0, zorder=layer
                )
            )
            for ring, frac in enumerate(np.linspace(0.91, 0.10, 11)):
                blend = (1 - frac) ** 0.70
                color = (base * (0.78 + 0.22 * blend)) * (1 - 0.76 * blend) + 0.76 * blend
                ax.add_patch(
                    Circle(
                        (px - 0.30 * r * (1 - frac), py + 0.34 * r * (1 - frac)),
                        r * frac,
                        color=1 - strength * (1 - color),
                        linewidth=0,
                        zorder=layer + (ring + 1) / 20,
                    )
                )
