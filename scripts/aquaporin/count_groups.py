"""Count SPICE training conformers containing each heavy-atom group."""

import argparse
import json
from collections import Counter
from pathlib import Path

import ase.db

from scripts.aquaporin.chemical_groups import heavy_group_indices

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--database", type=Path, default=Path("data/spice/SPICE.aselmdb"))
parser.add_argument("--output", type=Path, default=Path("outputs/spice/analysis/groups.json"))
args = parser.parse_args()
db = ase.db.connect(args.database, readonly=True, use_lock_file=False)
total = len(db)
if total != 951005:
    raise ValueError(f"Expected 951005 SPICE training conformers, found {total}")
args.output.parent.mkdir(exist_ok=True, parents=True)
partial = args.output.with_suffix(".partial.json")
state = json.loads(partial.read_text()) if partial.exists() else {"count": 0, "groups": {}}
counts = Counter(state["groups"])
for row in db.select(offset=state["count"]):
    counts.update(heavy_group_indices(row.numbers, row.positions, presence_only=True))
    state["count"] += 1
    if state["count"] % 20000 == 0:
        print(state["count"], "/", total, flush=True)
        tmp = partial.with_suffix(".tmp")
        tmp.write_text(json.dumps({"count": state["count"], "groups": counts}))
        tmp.replace(partial)
if state["count"] != total:
    raise ValueError("Incomplete training split")
args.output.write_text(json.dumps({"count": total, "groups": counts}, indent=2) + "\n")
partial.unlink(missing_ok=True)
