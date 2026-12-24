"""Position and annotate the original Figure 1a vector artwork."""

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle

from scripts.common.drawing import TAS_COLOR

STACK_X, STACK_Y, SCALE = 161, 16.5, 0.525
NOTES = 176
BAR_WIDTH = 24
STAGES = ((37.5, 136, "GTC"), (136, 317.5, "GSA"), (317.5, 423, "GTC"))


def frame_stream():
    """Keep the wider frame fixed and inset the stage bar on the right."""
    # Work in the source form's top-down coordinates. Clip all fills to the
    # very same path used to stroke the border, including the lower-right arc.
    w = BAR_WIDTH
    frame = (
        f"{4.5 - w} 15.75 m {4.5 - w} 8.25 {8.25 - w} 4.5 {15.75 - w} 4.5 c "
        "227.25 4.5 l 234.75 4.5 238.5 8.25 238.5 15.75 c "
        "238.5 411.75 l 238.5 419.25 234.75 423 227.25 423 c "
        f"{15.75 - w} 423 l {8.25 - w} 423 {4.5 - w} 419.25 {4.5 - w} 411.75 c h"
    )
    commands = [
        "q 1 0 0 -1 0 427.5 cm",
        f"q {frame} W n",
        f".988235 .992157 .996078 rg {-w} 0 {243 + w} 427.5 re f",
        f".878431 .941176 .921569 rg {-w} 0 {243 + w} 37.5 re f",
    ]
    for top, bottom, name in STAGES:
        color = ".875 .933 .918" if name == "GTC" else ".929 .953 .949"
        commands.append(f"{color} rg {238.5 - w} {top} {w} {bottom - top} re f")
    commands.extend(
        [
            f"Q .662745 .784314 .74902 RG .8625 w {frame} S Q",
            # Center the original outlined title over the wider frame.
            f"q 1 0 0 1 {-w / 2} 0 cm 18 392 207 27 re W n /Im3 Do Q",
        ]
    )
    return " ".join(commands)


def stack_stream(height):
    """Reposition the original outlined captions without redrawing any paths."""
    # Im3 coordinates, measured from the top left: text bounds and row limits.
    rows = [
        (138.8, 205.7, 52, 68),  # Input channels
        (138.8, 193.5, 164, 178),  # Correlations
        (138.7, 197.3, 180, 195),
        (138.8, 207.8, 256, 271),  # Mixing weights
        (139.7, 158.8, 273, 288),
        (138.4, 187.1, 302, 317),
        (138.8, 215.3, 398, 414),  # Output channels
    ]
    bottom = height - STACK_Y - SCALE * 427.5
    # Clip out only the text rows, then replay each through its own translated
    # clip. All placements reference the same unmodified PDF form.
    commands = [
        f"q {SCALE} 0 0 {SCALE} {STACK_X} {bottom} cm",
        frame_stream(),
        f"1 0 0 1 {-BAR_WIDTH} 0 cm",
        "q 10 10 220 380 re",
    ]
    captions = []
    for left, right, top, base in rows:
        clip = f"{left - 2} {427.5 - base} {right - left + 4} {base - top} re"
        commands.append(clip)
        dx = NOTES - (left + right) / 2
        captions.append(f"q 1 0 0 1 {dx} 0 cm {clip} W n /Im3 Do Q")
    return " ".join([*commands, "W* n /Im3 Do Q", *captions, "Q"])


def architecture(page):
    doc = page.parent
    molecule = next(x for x, name, *_ in page.get_xobjects() if name == "Im1")
    # The last stroke in the illustration is the receiving-atom ring.
    art = doc.xref_stream(molecule)
    prefix, stroke, tail = art.rpartition(b".57254907 .33333335 .13333334 RG .8 w")
    if not stroke:
        raise ValueError("Missing receiving-atom ring in architecture artwork")
    green = " ".join(map(str, to_rgb(TAS_COLOR)))
    doc.update_stream(molecule, prefix + f"{green} RG 1.05 w".encode() + tail)
    scale, left, top = 0.90, 0.5, 16
    bottom = page.rect.height - top - scale * 224.38957
    scene = f"q {scale} 0 0 {scale} {left} {bottom} cm /Im1 Do Q "
    # Flatten the thousands of shaded atom paths only. Keep the stack and
    # all subsequently drawn connectors and labels as vector graphics.
    content = page.get_contents()[0]
    doc.update_stream(content, scene.encode())
    clip = pymupdf.Rect(0, top, 146, 218)
    molecule_image = page.get_pixmap(clip=clip, dpi=504)
    doc.update_stream(content, stack_stream(page.rect.height).encode())
    page.clean_contents()
    page.insert_image(clip, pixmap=molecule_image, overlay=False)
    cx = left + scale * 101.6064
    cy = page.rect.height - bottom - scale * 116.68257
    with plt.rc_context({"mathtext.fontset": "cm"}):
        fig = plt.figure(figsize=(518.4 / 72, 245 / 72))
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 518.4), ylim=(245, 0))
        ax.axis("off")
        for x, letter, title in (
            (1, "a", "From neighbor messages to atom-wise updates"),
            (291, "b", "Capacity scaling on OMol-4M"),
        ):
            for dx, value in ((0, letter), (12, title)):
                ax.text(x + dx, 8, value, va="center", weight="bold", fontsize=8.5)

        def point(x, y):
            return STACK_X + SCALE * (x - BAR_WIDTH), STACK_Y + SCALE * y

        end = np.array([point(4.5, 0)[0], 83])
        center = np.array([cx, cy])
        start = center + 4.7 * (end - center) / np.linalg.norm(end - center)
        for color, stroke_width in (("white", 1.9), (TAS_COLOR, 0.78)):
            ax.plot(
                *np.array([start, end]).T,
                color=color,
                lw=stroke_width,
                solid_capstyle="round",
            )
        ax.arrow(
            7,
            227,
            12,
            0,
            width=0.7,
            head_width=2.7,
            head_length=2.9,
            length_includes_head=True,
            color="#925522",
            lw=0,
        )
        ax.add_patch(Circle((88, 227), 2.5, ec=TAS_COLOR, fc="white", lw=0.9))
        for x, value in [(23, "Incoming message"), (94, "Receiving atom")]:
            ax.text(x, 227, value, va="center", fontsize=6.6)

        for top, bottom, name in STAGES:
            y = STACK_Y + SCALE * top
            height = SCALE * (bottom - top)
            ax.text(
                point(238.5 + BAR_WIDTH / 2, 0)[0],
                y + height / 2,
                name,
                rotation=90,
                ha="center",
                va="center",
                fontsize=6.1,
                color="#54756F",
            )
        for y in (101, 355):
            ax.text(
                *point(NOTES, y),
                r"$X + g\odot(X\otimes X)$",
                va="center",
                ha="center",
                fontsize=6.4,
                color="#37434F",
            )

        stream = BytesIO()
        fig.savefig(stream, format="pdf", transparent=True)
        plt.close(fig)
        with pymupdf.open(stream=stream.getvalue(), filetype="pdf") as layer:
            page.show_pdf_page(layer[0].rect, layer, 0)
