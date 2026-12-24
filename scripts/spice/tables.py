"""Supplementary SPICE tables and subset plots."""

import csv
import json
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ase.io import iread
from matplotlib.colors import to_hex, to_rgb

from scripts.common.training import load_recipe
from scripts.common.units import ENERGY_UNIT, FORCE_UNIT, MEV_TO_KCAL_MOL
from scripts.download import upstream
from scripts.spice.dataset import PUBCHEM_EXCLUDED, PUBCHEM_SHA256, sha256
from scripts.spice.literature import (
    ENERGY_MAE,
    ENERGY_RMSE,
    ESEN_SOURCE,
    FORCE_MAE,
    FORCE_RMSE,
    MACE_SOURCE,
    SUBSETS,
)
from scripts.spice.settings import SMALL_CAMPAIGNS, SMALL_CHECKPOINTS

ESEN_LABELS = {"esen_s": "eSEN-3.2M", "esen_l": "eSEN-6.5M"}
METRICS = (
    ("energy_mae_mev_per_atom", "Energy MAE per atom", ENERGY_UNIT),
    ("energy_rmse_mev_per_atom", "Energy RMSE per atom", ENERGY_UNIT),
    ("force_mae_mev_per_angstrom", "Force MAE", FORCE_UNIT),
    ("force_rmse_mev_per_angstrom", "Force RMSE", FORCE_UNIT),
)
NATIVE = {
    "so3krates": "so3krates",
    "so3former_s": "so3former_small",
    "so3former_m": "so3former_medium",
    "so3former_l": "so3former_large",
}
MODEL_LABELS = {
    "so3krates": "SO3krates",
    "so3former_s": "SO3Former S",
    "so3former_m": "SO3Former M",
    "so3former_l": "SO3Former L",
    "mace_off_s": "MACE-OFF23 S",
    "mace_off_m": "MACE-OFF23 M",
    "mace_off_l": "MACE-OFF23 L",
    **ESEN_LABELS,
}
FAMILY_COLORS = {
    "so3former": "#C94F47",
    "so3krates": "#238E7B",
    "mace": "#8053A4",
    "esen": "#3977AE",
}


def _model_color(name: str) -> str:
    family = name.split("_")[0]
    base = np.asarray(to_rgb(FAMILY_COLORS.get(family, "#657582")))
    suffix = name.lower()[len(family) :].replace("off", "").strip("_")
    if suffix.startswith("s"):
        base = 0.65 * base + 0.35
    elif suffix.startswith("l"):
        base = 0.75 * base
    return to_hex(base)


def tex_table(values, metric):
    def row(*cells):
        return " & ".join(cells) + r" \\"

    def heading(value):
        return r"\shortstack{" + value.replace("\n", r"\\") + "}" if "\n" in value else value

    values = np.concatenate((values, values.mean(axis=1, keepdims=True)), axis=1)
    # eSEN's PubChem exclusion is unknown, so do not award best-value
    # formatting to its PubChem MAEs or to averages that include them.
    ranked = values.copy()
    for i, key in enumerate(MODEL_LABELS):
        if key in ESEN_LABELS:
            ranked[i, (0, -1), :] = np.nan
    best = np.nanmin(ranked, axis=0)
    labels = [*SUBSETS.values(), "Average"]
    text = [
        r"\begin{tabular}{l" + "r" * len(labels) + "}",
        r"\toprule",
        row("Model", *(heading(label) for label in labels)),
    ]
    for start, title in (
        (0, r"Energy per atom ($\mathrm{kcal\,mol^{-1}}$)"),
        (2, r"Force ($\mathrm{kcal\,mol^{-1}}\,\text{\AA}^{-1}$)"),
    ):
        text.extend(
            [r"\midrule", rf"\multicolumn{{{len(labels) + 1}}}{{l}}{{\textbf{{{title}}}}} \\"]
        )
        for i, (key, name) in enumerate(MODEL_LABELS.items()):
            j = start + ("mae", "rmse").index(metric)
            if not np.isfinite(values[i, :, j]).any():
                continue
            cells = []
            for v, candidate, b in zip(values[i, :, j], ranked[i, :, j], best[:, j], strict=True):
                if not np.isfinite(v):
                    cells.append("--")
                elif np.isfinite(candidate) and f"{candidate:.3f}" == f"{b:.3f}":
                    cells.append(rf"\textbf{{{v:.3f}}}")
                else:
                    cells.append(f"{v:.3f}")
            if key in ESEN_LABELS:
                name += r"$^\dagger$"
            name = name.replace("SO3Former ", r"\soformer-").replace("SO3krates", r"\sokrates")
            name = name.replace("MACE-OFF23", r"\arch{MACE-OFF23}").replace("eSEN", r"\arch{eSEN}")
            text.append(row(name, *cells))
    return "\n".join([*text, r"\bottomrule", r"\end{tabular}", ""])


def water_tables(analysis, tables):
    """Report each Small trajectory and estimates with the uncertainties used in Fig. 3."""
    temperatures = (273.15, 277.15, 298.15, 313.15, 333.15)
    runs = {}
    for model in (*SMALL_CAMPAIGNS, "so3former_medium", "so3former_les"):
        runs[model] = []
        for t in temperatures:
            path = analysis / model / f"{t:.2f}K.json"
            stats = json.loads(path.read_text())
            if stats["model"] != model or stats["temperature_K"] != t:
                raise ValueError(f"Wrong model or temperature in {path}")
            runs[model].append(stats)

    def row(label, values):
        return " & ".join([label, *values]) + r" \\"

    for observable, fields in {
        "density": [("", "density_g_cm3", "block_sd")],
        "diffusion": [
            (
                "Periodic cell",
                "periodic_diffusion_1e9_m2_s",
                "periodic_diffusion_block_sd_1e9_m2_s",
            ),
            ("Yeh--Hummer corrected", "diffusion_1e9_m2_s", "diffusion_block_sd_1e9_m2_s"),
        ],
    }.items():
        lines = [
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            row("Model", [f"{t:.2f} K" for t in temperatures]),
        ]
        for title, field, sd_field in fields:
            lines.append(r"\midrule")
            if title:
                lines.append(rf"\multicolumn{{6}}{{l}}{{\textbf{{{title}}}}} \\")
            small = np.array([[s[field] for s in runs[m]] for m in SMALL_CAMPAIGNS])
            for i, series in enumerate(small, 1):
                lines.append(row(rf"\soformer-S ({i})", [f"{x:.3f}" for x in series]))
            lines.append(r"\addlinespace")
            estimates = [(r"\soformer-S", small.mean(axis=0), small.std(axis=0, ddof=1))]
            for suffix, model in [("M", "so3former_medium"), ("LES", "so3former_les")]:
                if suffix == "LES" and observable == "diffusion":
                    continue
                estimates.append(
                    (
                        rf"\soformer-{suffix}",
                        [s[field] for s in runs[model]],
                        [s[sd_field] for s in runs[model]],
                    )
                )
            for name, means, sds in estimates:
                lines.append(
                    row(name, [rf"${v:.3f}\pm{s:.3f}$" for v, s in zip(means, sds, strict=True)])
                )
        lines.extend([r"\bottomrule", r"\end{tabular}", ""])
        (tables / f"water_{observable}.tex").write_text("\n".join(lines))


@plt.rc_context(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)
def plot_bars(values, output, small_sd):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.7))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.11, top=0.87, wspace=0.23, hspace=0.45)
    x = np.arange(len(SUBSETS))
    for j, (ax, (_, title, unit)) in enumerate(zip(axes.flat, METRICS, strict=True)):
        present = [
            (key, label, values[i, :, j])
            for i, (key, label) in enumerate(MODEL_LABELS.items())
            if np.isfinite(values[i, :, j]).any()
        ]
        width = 0.86 / len(present)
        for i, (key, label, series) in enumerate(present):
            ax.bar(
                x + (i - (len(present) - 1) / 2) * width,
                series,
                width=width,
                label=label,
                color=_model_color(key),
                yerr=small_sd[:, j] if key == "so3former_s" else None,
                error_kw={"ecolor": "#263542", "elinewidth": 0.7, "capsize": 1.2, "capthick": 0.7},
            )
        ax.set(title=title, ylabel=unit, ylim=(0, None))
        ax.set_xticks(x, SUBSETS.values(), fontsize=8)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=3, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"spice_subset_errors.{ext}", dpi=300)
    plt.close(fig)


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def metrics(pairs):
    mean = sum(ref for ref, _ in pairs) / len(pairs)
    errors = [pred - ref for ref, pred in pairs]
    mse = sum(e**2 for e in errors) / len(errors)
    return (
        sum(map(abs, errors)) / len(errors),
        sqrt(mse),
        1 - len(errors) * mse / sum((ref - mean) ** 2 for ref, _ in pairs),
    )


def liquid_table(liquids, reference):
    results = read_rows(liquids)
    refs = {r["Compound Name"]: r for r in read_rows(reference)}
    if len(results) != 39 or {r["compound"] for r in results} != refs.keys():
        raise ValueError("Expected the same 39 compounds as the reference table")
    rows, data = [], []
    for r in sorted(results, key=lambda row: row["compound"].casefold()):
        name = r["compound"]
        ref = refs[name]
        rho = float(ref["Rho Exp (g/cm^3)"])
        h = float(ref["Heat of Vap EXP (kcal/mol)"])
        values = (
            rho,
            float(r["density_g_cm3"]),
            float(ref["Rho MACE-LES-OFF (g/cm^3)"]),
            h,
            float(r["heat_of_vaporization_kJ_mol"]) / 4.184,
            float(ref["Heat of Vap MACE-LES-OFF (kcal/mol)"]),
        )
        data.append(values)
        label = {
            "1-methylethylbenene": "Isopropylbenzene",
            "benzenthiol": "Benzenethiol",
            "dmso": "Dimethyl sulfoxide",
        }.get(name, name.replace("_", " "))
        rows.append(
            " & ".join(
                [label] + [f"{v:.4f}" for v in values[:3]] + [f"{v:.2f}" for v in values[3:]]
            )
        )
    scores = [metrics([(r[i], r[j]) for r in data]) for i, j in [(0, 1), (0, 2), (3, 4), (3, 5)]]
    rows.append(r"\midrule")
    for idx, label in enumerate(["MAE", "RMSE", "$R^2$"]):
        a, b, c, d = [s[idx] for s in scores]
        rows.append(f"{label} & -- & {a:.4f} & {b:.4f} & -- & {c:.3f} & {d:.3f}")
    return "\n".join(row if row.startswith("\\midrule") else row + r" \\" for row in rows) + "\n"


def count(n):
    return f"{n:,}".replace(",", r"\,")


def model_rows(args):
    scalar = args["num_features"]
    cc = args.get("degree_dimensions", [1] * len(args["degrees"]))
    channels = [scalar, *cc]

    def ranks(key):
        return "/".join(map(str, args[key])) if args.get(key) else "--"

    return {
        "Interaction layers": str(args["num_layers"]),
        r"$\ell_{\max}$": str(max(args["degrees"])),
        "Channels by degree": f"{scalar} each"
        if len(set(channels)) == 1
        else "/".join(map(str, channels)),
        r"Cutoff (\AA)": str(args["cutoff"]),
        "TAS tensor-product width": str(args.get("tp_hidden_channels") or "--"),
        "TAS conditioning width": str(args.get("interaction_dimension") or "--"),
        "TAS scalar input rank": str(args.get("iv_low_rank_dimension") or "--"),
        "TAS scalar blocks": str(args.get("iv_dynamic_block_count") or "--"),
        "Angular input ranks": ranks("eq_low_rank_dimensions"),
        "Angular output ranks": ranks("eq_low_rank_dimensions_out"),
    }


def table(headers, rows, shared):
    n = len(headers)
    lines = [
        r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}X" + "c" * n + "@{}}",
        r"\toprule",
        " & ".join(("Hyperparameter", *headers)) + r" \\",
        r"\midrule",
        *(" & ".join(row) + r" \\" for row in rows),
        r"\midrule",
        *(
            label + r" & \multicolumn{" + str(n) + "}{c}{" + value + r"} \\"
            for label, value in shared
        ),
        r"\bottomrule",
        r"\end{tabularx}",
    ]
    return "\n".join(lines) + "\n"


def hyperparameters(counts_by_model):
    from scripts.common.messages import edge_message

    native = []
    train = []
    keys = ("so3former_s", "so3former_m", "so3former_l", "so3former_les", "so3krates")
    names = {**NATIVE, "so3former_les": "so3former_les"}
    counts = []
    for key in keys:
        name = names[key]
        counts.append(counts_by_model[key])
        _, config, settings = load_recipe(
            Path(__file__).resolve().parents[2] / "scripts/spice/configs" / f"{name}.json",
            {},
        )
        train.append(settings)
        args = config["args"]
        row = model_rows(args)
        row["Edge message"] = edge_message("spice", name)
        shifts = args.get("geom_shift_dimensions_ev")
        row["Geometric shift widths"] = "/".join(map(str, shifts)) if shifts else "--"
        native.append(row)
    order = (
        "Interaction layers",
        r"$\ell_{\max}$",
        "Channels by degree",
        r"Cutoff (\AA)",
        "Geometric shift widths",
        "Edge message",
        "TAS tensor-product width",
        "TAS conditioning width",
        "TAS scalar input rank",
        "TAS scalar blocks",
        "Angular input ranks",
        "Angular output ranks",
    )

    def energy_weight(t):
        first = f"{t['energy_weight']:.2f}"
        stage = t["stage_two"]
        return first if not stage else rf"${first}\to{stage['energy_weight']:.2f}$"

    spice_rows = [
        *((key, *(row[key] for row in native)) for key in order),
        ("Trainable parameters", *map(count, counts)),
        ("Batch size", *(str(t["batch_size"]) for t in train)),
        (r"Energy weight $\lambda_E$", *map(energy_weight, train)),
        (r"Force weight $\lambda_F$", *(f"{t['force_weight']:.2f}" for t in train)),
        ("Epochs", *(str(t["epochs"]) for t in train)),
    ]
    return table(
        (r"\soformer-S", r"\soformer-M", r"\soformer-L", r"\soformer-LES", r"\sokrates"),
        spice_rows,
        [("Radial basis", r"32 \arch{PhysNet} functions"), ("Peak learning rate", r"$10^{-3}$")],
    )


def subset_errors(data, scores):
    """Reconstruct reference residuals in float64, preserving XYZ frame order."""
    small_sd = np.empty((len(SUBSETS), len(METRICS)))
    shifts = json.loads((data / "spice/energy_shifts.json").read_text())
    values = np.full((len(MODEL_LABELS), len(SUBSETS), 4), np.nan)
    for j, subset in enumerate(SUBSETS):
        source = data / "spice/test" / f"{subset}.xyz"
        excluded = set()
        if subset == "test_pubchem":
            if sha256(source) != PUBCHEM_SHA256:
                raise ValueError("PubChem frame mask requires the documented XYZ split")
            excluded = set(PUBCHEM_EXCLUDED)
        frames, sizes, energies, forces = [], [], [], []
        for i, atoms in enumerate(iread(source, index=":")):
            if i in excluded:
                continue
            z, n = np.unique(atoms.numbers, return_counts=True)
            reference = np.sum(n * np.array([shifts[str(k)] for k in z]))
            frames.append(i)
            sizes.append(len(atoms))
            energies.append(atoms.get_potential_energy() - reference)
            forces.append(atoms.get_forces())
        target = np.concatenate(forces)
        for i, (key, model) in enumerate(NATIVE.items()):
            results = []
            for name in SMALL_CHECKPOINTS if key == "so3former_s" else (model,):
                path = scores / name / f"{subset}.npz"
                with np.load(path) as pred:
                    if not np.array_equal(pred["frame"], frames) or not np.array_equal(
                        pred["size"], sizes
                    ):
                        raise ValueError(f"Incorrect frame order or sizes in {path}")
                    de = (pred["residual_energy_ev"].reshape(-1) - energies) / sizes
                    df = pred["forces_ev_per_angstrom"] - target
                    results.append(
                        [
                            v * 1000
                            for x in (de, df)
                            for v in (np.mean(abs(x)), np.sqrt(np.mean(x * x)))
                        ]
                    )
            values[i, j] = np.mean(results, axis=0)
            if key == "so3former_s":
                small_sd[j] = np.std(results, axis=0, ddof=1)
        print(subset, len(frames), flush=True)
    if not np.isfinite(values[: len(NATIVE)]).all():
        raise ValueError("Invalid prediction errors")
    for i, key in enumerate(MODEL_LABELS):
        if key in NATIVE:
            continue
        values[i, :, 0] = ENERGY_MAE[key]
        values[i, :, 2] = FORCE_MAE[key]
        if key not in ESEN_LABELS:
            values[i, :, 1] = ENERGY_RMSE[key]
            values[i, :, 3] = FORCE_RMSE[key]
    return values, small_sd


def collect(data, scores, tables):
    tables.mkdir(parents=True, exist_ok=True)
    values, small_sd = subset_errors(data, scores)
    with (tables / "spice_subset_errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "subset", "source", *(key for key, _, _ in METRICS)])
        for i, (key, label) in enumerate(MODEL_LABELS.items()):
            source = (
                ESEN_SOURCE
                if key in ESEN_LABELS
                else (MACE_SOURCE if key.startswith("mace_") else "saved predictions")
            )
            for j, subset in enumerate(SUBSETS):
                writer.writerow(
                    [label, subset, source, *(v if np.isfinite(v) else "" for v in values[i, j])]
                )
    with (tables / "spice_small_seed_sd.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subset", *(key for key, _, _ in METRICS)])
        for subset, row in zip(SUBSETS, small_sd, strict=True):
            writer.writerow([subset, *row])


def render(results, output):
    tables = output / "tables/spice"
    figures = output / "figures/si/spice"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    root = results / "spice"
    counts = json.loads((root / "parameter_counts.json").read_text())
    (tables / "spice_hyperparameters.tex").write_text(hyperparameters(counts))
    (tables / "spice_liquid_observables.tex").write_text(
        liquid_table(
            results / "liquids/so3former_les.csv", upstream("maceles_liquids")
        )
    )
    water_tables(results / "water", tables)

    def numbers(row):
        return [float(row[k]) if row[k] else np.nan for k, _, _ in METRICS]

    with (root / "spice_subset_errors.csv").open() as stream:
        rows = {(r["model"], r["subset"]): numbers(r) for r in csv.DictReader(stream)}
    with (root / "spice_small_seed_sd.csv").open() as stream:
        errors = {r["subset"]: numbers(r) for r in csv.DictReader(stream)}
    displayed = (
        np.array([[rows[name, s] for s in SUBSETS] for name in MODEL_LABELS.values()])
        * MEV_TO_KCAL_MOL
    )
    for metric in ("mae", "rmse"):
        (tables / f"spice_{metric}.tex").write_text(tex_table(displayed, metric))
    plot_bars(displayed, figures, np.array([errors[s] for s in SUBSETS]) * MEV_TO_KCAL_MOL)
