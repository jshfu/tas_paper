"""Resolve the training recipes without reading any trained model."""

import json
from pathlib import Path

from scripts.models import get_init_function

DEFAULTS = {
    "seed": 0,
    "epochs": 300,
    "batch_size": 256,
    "learning_rate": 0.001,
    "min_lr_factor": 0.01,
    "weight_decay": 0.001,
    "clip_norm": 1.0,
    "ema_decay": 0.999,
    "energy_weight": 0.01,
    "force_weight": 0.99,
    "stage_two": None,
}


def load_recipe(path, overrides=None):
    spec = json.loads(Path(path).read_text())
    if set(spec) != {"model_config", "training_config"}:
        raise ValueError("Expected model_config and training_config")
    args = spec["model_config"]
    constructor = get_init_function(args.pop("init_function"))
    model, config = constructor(**args)
    training = DEFAULTS | spec["training_config"] | (overrides or {})
    if (
        unknown := training.keys()
        - DEFAULTS.keys()
        - {"warmup_epochs", "constant_rate", "dipole_weight", "hirshfeld_weight", "decay_rate"}
    ):
        raise ValueError(f"Unknown training options: {sorted(unknown)}")
    if training["epochs"] < 1 or training["batch_size"] < 2 or training["learning_rate"] <= 0:
        raise ValueError("Expected positive epochs and learning rate, and batch_size >= 2")
    if not 0 <= training["ema_decay"] < 1:
        raise ValueError("ema_decay must be in [0, 1)")
    stage = training["stage_two"]
    if stage is not None:
        if stage.keys() - {"start_epoch", "energy_weight", "constant_learning_rate"}:
            raise ValueError("Unknown stage_two setting")
        if (
            stage["start_epoch"] < 1
            or stage["energy_weight"] < 0
            or stage.get("constant_learning_rate", 1) <= 0
        ):
            raise ValueError("Invalid stage_two schedule")
    # Normalize tuple defaults to the JSON representation used for resume checks.
    return model, json.loads(json.dumps(config)), training
