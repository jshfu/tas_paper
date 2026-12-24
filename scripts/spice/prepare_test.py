"""Split the Cambridge MACE-OFF23 test archive by config_type in file order."""

import argparse
import hashlib
import tarfile
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from ase.io import iread, write

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--archive", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
with args.archive.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if digest != "0c09cc1d49720ac31c47aeeabaa6692af28607e18ddb85a9c57c729ca0b6e03f":
    parser.error("Expected test_large_neut_all.tar.gz from doi:10.17863/CAM.107498")

args.output.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(dir=args.output) as directory, ExitStack() as stack:
    folder = Path(directory)
    with tarfile.open(args.archive) as archive:
        archive.extract("test_large_neut_all.xyz", path=folder, filter="data")
    streams = {}
    for atoms in iread(folder / "test_large_neut_all.xyz", index=":"):
        key = atoms.info["config_type"].lower().replace(" ", "_")
        if key not in streams:
            streams[key] = stack.enter_context((folder / f"test_{key}.xyz").open("w"))
        write(streams[key], atoms, format="extxyz")
    stack.close()
    for key in sorted(streams):
        source = folder / f"test_{key}.xyz"
        source.replace(args.output / source.name)
        print(source.name)
