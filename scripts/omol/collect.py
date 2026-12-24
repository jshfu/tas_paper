"""Combine complete OMol validation and timing runs for Figure 1b or the SI."""

import argparse
import csv
import json
import shutil
from pathlib import Path

from scripts.common.units import MEV_TO_KCAL_MOL
from scripts.omol.scaling import measurements


def collect(series, root):
    source = Path("results/omol")
    out = root / "results/omol"
    out.mkdir(parents=True, exist_ok=True)
    devices = set()

    def read(name):
        score = json.loads((root / f"omol/evaluation/{name}.json").read_text())
        timing = json.loads(
            (root / f"benchmarks/transfer/omol_{name}.json").read_text()
        )
        devices.add(timing["device"])
        if (
            timing["model"] != f"omol_{name}"
            or timing["physical_atoms"] != 9480
            or timing["forward_only"]
            or len(devices) != 1
        ):
            raise ValueError(f"Inconsistent benchmark for {name}")
        return score, timing

    if series == "nodewise":
        node = json.loads((source / "nodewise.json").read_text())
        for name, row in node["models"].items():
            score, timing = read(name)
            for field in (
                "energy_mae_mev_per_atom",
                "energy_rmse_mev_per_atom",
                "force_mae_mev_per_angstrom",
                "force_rmse_mev_per_angstrom",
            ):
                row[field] = score[field]
            node["timings"]["models"][name] = {
                "mean_us_per_atom": timing["mean_us_per_atom"],
                "std_us_per_atom": timing["std_us_per_atom"],
                "num_params": timing["parameters"],
            }
        (out / "nodewise.json").write_text(
            json.dumps(node, indent=2, allow_nan=False) + "\n"
        )
        return

    rows = list(measurements(source).values())
    for row in rows:
        score, timing = read(row["model"].removeprefix("omol_"))
        if (
            timing["parameters"] != row["parameters"]
            or not timing["process_peak_bytes"]
        ):
            raise ValueError(f"Check parameter count and GPU memory for {row['model']}")
        force = score["force_mae_mev_per_angstrom"]
        row.update(
            force_mae_mev_angstrom=force,
            force_mae_kcal_mol_angstrom=force * MEV_TO_KCAL_MOL,
            energy_mae_mev_atom=score["energy_mae_mev_per_atom"],
            median_us_atom=timing["median_us_per_atom"],
            sd_us_atom=timing["std_us_per_atom"],
            peak_gb=timing["process_peak_bytes"] / 1e9,
        )
    shutil.copyfile(source / "parameter_groups.json", out / "parameter_groups.json")
    with (out / "scaling.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=("scaling", "nodewise"))
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    collect(args.series, args.root)
