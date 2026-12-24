"""Install checkpoints, the AQP1 starting system and upstream references."""

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "jshfu/tas_paper"
TAG = "v0.1.0"
AQP1_DIR = "data/md/aquaporin/initial/"
AQP1_FILES = (AQP1_DIR + "atoms.npz", AQP1_DIR + "equilibrated_state.xml")
UPSTREAM = {
    "so3lr_release": (
        "data/checkpoints/so3lr_release/params.pkl",
        "https://raw.githubusercontent.com/general-molecular-simulations/so3lr/"
        "71f929f4a30926b8babc5458da1f980f86636470/so3lr/models/so3lr/params.pkl",
    ),
    "maceles_liquids": (
        "data/md/liquids/initial/organic_fluid_MACELES-OFF.csv",
        "https://raw.githubusercontent.com/ChengUCB/les_fit/"
        "a886785caa4182a0effb95d95f0e402881adfc4d/MD_Simulations/"
        "Organic_Fluids_Simulations/Results/organic_fluid_MACELES-OFF.csv",
    ),
}


def verify(root, files):
    for name, entry in files.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise ValueError(f"Missing file or incorrect size: {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Checksum mismatch: {path}")


def upstream(name):
    """Fetch a single upstream file, checking cached and new bytes before use."""
    relative, url = UPSTREAM[name]
    entry = json.loads((ROOT / "data/manifest.json").read_text())["files"][relative]
    target = ROOT / relative
    files = {target.name: entry}
    if target.exists():
        verify(target.parent, files)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name} from {url}", flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        with urllib.request.urlopen(url, timeout=60) as response:
            staged.write_bytes(response.read(entry["size"] + 1))
        verify(Path(tmp), files)
        staged.replace(target)
    return target


def fetch(archive):
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{archive.name}"
    try:
        with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise ValueError(f"Release asset not found: {url}") from error
        raise


def install(name, manifest):
    if name == "aqp1_initial":
        prefix = AQP1_DIR
        files = {k: manifest[k] for k in AQP1_FILES}
    else:
        prefix = f"data/checkpoints/{name}/"
        files = {k: v for k, v in manifest.items() if k.startswith(prefix)}
    if not files or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Unknown input: {name}")
    target = ROOT / prefix
    if target.exists() and (name != "aqp1_initial" or any((ROOT / k).exists() for k in files)):
        verify(ROOT, files)
        print(f"Already verified: {target}")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp)
        archive = staging / f"{name}.tar.gz"
        size = sum(entry["size"] for entry in files.values())
        print(f"Fetching {name} ({size / 1e6:.1f} MB unpacked)", flush=True)
        fetch(archive)
        remaining = set(files)
        with tarfile.open(archive, "r:gz") as bundle:
            for member in bundle:
                if member.name not in remaining or not member.isfile():
                    raise ValueError(f"Unexpected archive member: {member.name}")
                if member.size != files[member.name]["size"]:
                    raise ValueError(f"Incorrect size: {member.name}")
                remaining.remove(member.name)
                bundle.extract(member, staging, filter="data")
        verify(staging, files)
        if name == "aqp1_initial" and target.is_dir():
            # The directory may already contain a local PSF.
            for path in files:
                (staging / path).rename(ROOT / path)
        else:
            (staging / prefix).rename(target)
        print(f"Verified and installed {len(files)} files in {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="Checkpoint names, aqp1_initial or maceles_liquids")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/manifest.json").read_text())["files"]
    try:
        for name in args.inputs:
            if name in UPSTREAM:
                print(f"Verified: {upstream(name)}")
            else:
                install(name, manifest)
    except (OSError, ValueError, tarfile.TarError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
