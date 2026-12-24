"""SPICE test errors and reusable, frame-indexed predictions."""

import jax
import numpy as np

from so3_mlff.predict import energy_forces
from scripts.common.units import MEV_TO_KCAL_MOL
from scripts.spice.dataset import REFERENCES, test_loader


def evaluate(
    model, params, sources, output, batch_size, references=REFERENCES, *, exclude_pubchem=True
):
    inference = jax.jit(lambda batch: energy_forces(model, params, batch))
    scores = {}
    output.mkdir(exist_ok=True, parents=True)
    for source in sources:
        loader = test_loader(source, model, batch_size, references, exclude_pubchem=exclude_pubchem)
        energies, forces, sizes = [], [], []
        error = 0.0
        for batch in loader.start_epoch(None):
            e, f = jax.device_get(inference(batch))
            energies.append(e[batch["graph_mask"]])
            sizes.append(batch["num_nodes"][batch["graph_mask"]])
            mask = batch["node_mask"]
            forces.append(f[mask])
            error += np.abs(f[mask].astype(float) - batch["forces"][mask]).sum()
        predicted = np.concatenate(forces)
        sizes = np.concatenate(sizes)
        if len(sizes) != len(loader.idx) or sizes.sum() != len(predicted):
            raise ValueError(f"Incomplete predictions for {source}")
        if not np.all(np.isfinite(predicted)) or not np.isfinite(error):
            raise FloatingPointError(f"Nonfinite force or error on {source}")
        mae = error / predicted.size * 1000
        scores[source.stem] = float(mae)
        np.savez(
            output / f"{source.stem}.npz",
            frame=loader.idx,
            size=sizes,
            residual_energy_ev=np.concatenate(energies),
            forces_ev_per_angstrom=predicted,
        )
        print(source.stem, f"{mae * MEV_TO_KCAL_MOL:.6f} kcal/mol/Å", flush=True)
    return {
        "subset_mae_mev_per_angstrom": scores,
        "macro_mae_mev_per_angstrom": float(np.mean(list(scores.values()))),
    }
