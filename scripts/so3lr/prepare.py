"""Stream the published SO3LR training XYZ into a flat, random-access HDF5 file."""

import argparse
from itertools import islice
from pathlib import Path

import h5py
import numpy as np
from ase.data import atomic_numbers
from ase.io.extxyz import key_val_str_to_dict

STRUCTURES = 3_856_645
ATOMS = 80_227_586
PROPERTIES = "species:S:1:pos:R:3:forces:R:3"


def frames(stream):
    while line := stream.readline():
        if not line.strip():
            continue
        n = int(line)
        info = key_val_str_to_dict(stream.readline())
        fields = info["Properties"]
        if fields not in (PROPERTIES, PROPERTIES + ":hirsh_ratios:R:1") or np.any(info["pbc"]):
            raise ValueError(f"Unexpected XYZ header: {info}")
        rows = [stream.readline().split(maxsplit=1) for _ in range(n)]
        z = [atomic_numbers[row[0]] for row in rows]
        data = np.fromstring(" ".join(row[1] for row in rows), sep=" ").reshape(n, -1)
        if data.shape[1] != 6 + int(fields != PROPERTIES):
            raise ValueError("Unexpected number of atomic properties")
        yield {
            "energy": info["energy"],
            "charge": info.get("charge", np.nan),
            "dipole": info.get("dipole", np.full(3, np.nan)),
            "atomic_numbers": z,
            "positions": data[:, :3],
            "forces": data[:, 3:6],
            "hirshfeld_ratios": data[:, 6] if data.shape[1] == 7 else np.full(n, np.nan),
        }


def convert(source, output, structures=STRUCTURES, atoms=ATOMS):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".partial.h5")
    with source.open(encoding="ascii") as stream, h5py.File(tmp, "a") as f:
        identity = (source.stat().st_size, source.stat().st_mtime_ns)
        if "source" not in f.attrs:
            f.create_dataset("structure_ptr", (structures + 1,), "i8")
            f.create_dataset("multiplicity", (structures,), "i2", fillvalue=-1)
            f.create_dataset("pbc", (structures, 3), "?")
            for name in (
                "energy",
                "charge",
                "dipole",
                "atomic_numbers",
                "positions",
                "forces",
                "hirshfeld_ratios",
            ):
                size = structures if name in ("energy", "charge", "dipole") else atoms
                shape = (size, 3) if name in ("positions", "forces", "dipole") else (size,)
                f.create_dataset(name, shape, "i4" if name == "atomic_numbers" else "f4")
            f.attrs["progress"] = (0, 0, 0)
            f.attrs["source"] = identity
        if tuple(f.attrs["source"]) != identity:
            raise ValueError(f"Input changed; move aside {tmp} before restarting")
        i, j, offset = map(int, f.attrs["progress"])
        stream.seek(offset)
        records = frames(stream)
        while chunk := list(islice(records, 8192)):
            end = i + len(chunk)
            ptr = j + np.cumsum([len(x["positions"]) for x in chunk])
            f["structure_ptr"][i + 1 : end + 1] = ptr
            for key in chunk[0]:
                values = [x[key] for x in chunk]
                if key in ("energy", "charge", "dipole"):
                    f[key][i:end] = values
                else:
                    f[key][j : ptr[-1]] = np.concatenate(values)
            i, j = end, int(ptr[-1])
            f.flush()
            f.attrs.modify("progress", (i, j, stream.tell()))
            print(f"{i:,}/{structures:,}", flush=True)
        if (i, j) != (structures, atoms):
            raise ValueError(f"Unexpected counts: {i} structures, {j} atoms")
        del f.attrs["source"]
        del f.attrs["progress"]
    tmp.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/so3lr/so3lr_train_fixed.h5"))
    args = parser.parse_args()
    convert(args.source, args.output)
