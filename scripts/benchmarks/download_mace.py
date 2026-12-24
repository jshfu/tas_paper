"""Download the Figure 3 MACE checkpoints or the OMol-4M release from GitHub."""

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from scripts.benchmarks.inference import MACE

OFF = "https://raw.githubusercontent.com/ACEsuit/mace-off/91a78c5a9c300d1104700d9352c8bfe449227737/mace_off23"
LES = "https://raw.githubusercontent.com/ChengUCB/les_fit/a886785caa4182a0effb95d95f0e402881adfc4d/MACELES-OFF"
SHA256 = {
    "omol_mace": "1876b02448337595d9417f656f720e700140a1ac6d6d75308dab4aa85cf6d79a",
    "mace_off_s": "165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f",
    "mace_off_m": "4842c52ad210d6e1f84d6cf1ffa70fae25a7e0d755ed55cf223f43913f587db7",
    "mace_off_l": "a29e397dbf3e7a24ac50a9b0dfc919bd5a62efa346f5895a6237b0950c1d76f4",
    "mace_les_off": "343d24a5fa650ecb9cd325ba133c0f156ae877567c394927ac159e17c8176c0a",
}


def verify(path, key):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256[key]:
            raise ValueError(f"SHA-256 mismatch for {path}")


def download(root, key):
    path = root / key / ("mace-omol-0-extra-large-4M.model" if key == "omol_mace" else MACE[key])
    if path.exists():
        verify(path, key)
        print("Verified", path)
        return
    url = f"{LES if key == 'mace_les_off' else OFF}/{path.name}"
    if key == "omol_mace":
        url = (
            f"https://github.com/ACEsuit/mace-foundations/releases/download/mace_omol_0/{path.name}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        print("Downloading", url, flush=True)
        with urlopen(url, timeout=120) as source, staged.open("wb") as target:
            shutil.copyfileobj(source, target)
        verify(staged, key)
        staged.rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omol", action="store_true", help="Fetch only MACE-OMOL-0 XL")
    parser.add_argument("--checkpoints", type=Path, default=Path("data/checkpoints"))
    args = parser.parse_args()
    for key in ["omol_mace"] if args.omol else MACE:
        download(args.checkpoints, key)
