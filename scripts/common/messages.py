"""Edge-message notation from Supplementary Section S2."""

import json
from pathlib import Path


def edge_message(task, *models):
    """Return one table entry, checking that grouped models share the same branches."""
    folder = Path(__file__).resolve().parents[1] / task / "configs"
    configs = [json.loads((folder / f"{m}.json").read_text())["model_config"] for m in models]
    branches = {cfg.get("eq_feature_message", False) for cfg in configs}
    if len(branches) != 1:
        raise ValueError(f"Expected a common edge message for {models}")
    return r"$Y_{ij}^{(\ell)},\,x_j$" if branches.pop() else r"$Y_{ij}^{(\ell)}$"
