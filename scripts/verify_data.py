"""Check local inputs against the SHA-256 manifest without downloading files."""

import argparse
import json
from pathlib import Path

if __package__:
    from .download import verify
else:
    from download import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scope", choices=("bundled", "release", "upstream", "charmm"), default="bundled",
        help="Check files included in Git (default), GitHub Releases, upstream downloads or CHARMM inputs",
    )
    parser.add_argument("--list", action="store_true", help="List paths without reading files")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "data/manifest.json").read_text())
    files = {k: v for k, v in manifest["files"].items() if v["scope"] == args.scope}
    if args.list:
        print(*files, sep="\n")
        return
    try:
        verify(root, files)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(f"Verified {len(files)} files ({args.scope})")


if __name__ == "__main__":
    main()
