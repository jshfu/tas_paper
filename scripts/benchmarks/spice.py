"""Time the eleven Figure 3 models, each in a fresh process on one device."""

import argparse
import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.benchmarks.inference import ESEN, MACE, MODELS, NATIVE, benchmark, tiles


def run_one(key, args):
    import jax
    from ase.io import read

    jax.config.update("jax_default_matmul_precision", "highest")
    if len(jax.devices()) != 1:
        raise RuntimeError("Select one device with CUDA_VISIBLE_DEVICES")
    atoms = read(args.data / "md/water/initial_coordinates.xyz", index=0)
    atoms = atoms.repeat((args.tiles or tiles(key), 1, 1))
    root = args.checkpoints or args.data / "checkpoints"
    if key in MACE:
        checkpoint = root / key / MACE[key]
    elif key in ESEN:
        checkpoint = None
    else:
        checkpoint = root / NATIVE[key]
    row = benchmark(checkpoint, atoms, args.repeats, args.loops, key=key)
    print(key, row["device"], row["median_us_per_atom"], "µs/atom", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--tiles", type=int, help="Override the model-specific water replication")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--loops", type=int, default=5)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/spice/benchmarks/inference.json")
    )
    parser.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.repeats, args.loops, args.tiles if args.tiles is not None else 1) < 1:
        parser.error("Counts must be positive")
    if args.worker:
        args.output.write_text(json.dumps(run_one(args.worker, args), allow_nan=False))
        return
    root = args.checkpoints or args.data / "checkpoints"
    for key in args.models:
        if key in MACE and not (root / key / MACE[key]).is_file():
            parser.error(
                f'Missing {MACE[key]}. Run python -m scripts.benchmarks.download_mace --checkpoints "{root}"'
            )
    env = os.environ.copy()
    # cuEquivariance loads NVRTC by SONAME.
    lib = Path(sysconfig.get_paths()["purelib"]) / "nvidia/cu13/lib"
    if lib.is_dir():
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [str(lib), env.get("LD_LIBRARY_PATH")])
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    results = {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "row.json"
        for key in args.models:
            print("Benchmarking", key, flush=True)
            command = [
                sys.executable,
                "-m",
                "scripts.benchmarks.spice",
                *sys.argv[1:],
                "--worker",
                key,
                "--output",
                str(path),
            ]
            subprocess.run(command, env=env, check=True)
            results[key] = json.loads(path.read_text())
            args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
