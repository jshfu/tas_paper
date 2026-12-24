"""Evaluate the seven subsets or one specified XYZ file."""

import argparse
import json
from pathlib import Path

import jax

from scripts.models import load_model
from scripts.common.units import MEV_TO_KCAL_MOL
from scripts.spice.dataset import REFERENCES, TEST_SUBSETS
from scripts.spice.evaluation import evaluate
from scripts.spice.settings import CHECKPOINT

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
parser.add_argument("--test", type=Path, default=Path("data/spice/test"))
parser.add_argument("--references", type=Path, default=REFERENCES)
parser.add_argument("--output", type=Path, default=Path("outputs/spice/scores"))
parser.add_argument("--batch-size", type=int, default=64)
args = parser.parse_args()
sources = (
    [args.test]
    if args.test.is_file()
    else [args.test / f"test_{name}.xyz" for name in TEST_SUBSETS]
)
for path in sources:
    if not path.is_file():
        parser.error(f"Missing {path}. Run prepare_test.py first.")
jax.config.update("jax_default_matmul_precision", "highest")
model, params = load_model(args.checkpoint)
out = args.output / args.checkpoint.name
if args.test.is_file():
    out = out / args.test.stem
result = evaluate(model, params, sources, out, args.batch_size, args.references)
result["checkpoint"] = str(args.checkpoint)
(out / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
print("Subset mean:", result["macro_mae_mev_per_angstrom"] * MEV_TO_KCAL_MOL, "kcal/mol/Å")
