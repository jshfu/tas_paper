"""Import the neutral SPICE XYZ into an ASE LMDB database in frame order."""

import argparse
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import ase.db
from ase.io import iread
from tqdm import tqdm

from scripts.spice.dataset import TRAIN_SHA256, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xyz", type=Path, required=True, help="Unpacked SPICE training XYZ")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Short smoke run in a separate directory")
    args = parser.parse_args()
    target = args.data / "SPICE.aselmdb"
    if target.exists():
        parser.error(f"{target} already exists; use it directly or choose a new directory")
    if args.limit is None and sha256(args.xyz) != TRAIN_SHA256:
        parser.error("Expected the pinned neutral SPICE training XYZ")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.data.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.data) as work:
        path = Path(work) / target.name
        frames = islice(iread(args.xyz, index=":", format="extxyz"), args.limit)
        with ase.db.connect(path, use_lock_file=False) as db:
            for index, mol in enumerate(tqdm(frames, total=args.limit or 951005)):
                if mol.pbc.any() or mol.info.get("total_charge", 0) != 0:
                    raise ValueError(f"Expected a neutral isolated structure at frame {index}")
                db.write(mol)
                # The append-only backend allocates IDs from LMDB's nextid.
                # Bound its linear duplicate-ID checks during this bulk import.
                if len(db.ids) >= 1024:
                    db.ids.clear()
        with ase.db.connect(path, readonly=True, use_lock_file=False) as db:
            if len(db) != (args.limit or 951005):
                raise ValueError(f"Unexpected number of training structures: {len(db)}")
        path.rename(target)


if __name__ == "__main__":
    main()
