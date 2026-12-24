"""Extend the SO3-MLFF model registry with the paper's optional backbones."""

import json
from pathlib import Path

from so3_mlff.inference.ase import MLFFCalculator as BaseCalculator
from so3_mlff.model import load_model as load_native
from so3_mlff.model.registry import get_init_function as get_native


def get_init_function(name):
    if name in ("init_mlip_scaling", "init_mace_scaling"):
        from . import scaling

        return getattr(scaling, name)
    return get_native(name)


def create_model_from_config(config):
    constructor = get_init_function(config["init_function"])
    model, _ = constructor(**config["args"])
    return model


def load_model(model_dir, *args, **kwargs):
    config = json.loads((Path(model_dir) / "hyperparameters.json").read_text())
    get_init_function(config["init_function"])
    return load_native(model_dir, *args, **kwargs)


class MLFFCalculator(BaseCalculator):
    """Load paper checkpoints, including the original SO3LR reference."""

    @classmethod
    def from_checkpoint(cls, directory, **kwargs):
        root = Path(directory)
        if (root / "params.pkl").is_file() and not (root / "hyperparameters.json").exists():
            from .so3lr_release import SO3LRRelease

            return cls(SO3LRRelease(root), None, **kwargs)
        return cls(*load_model(root), **kwargs)
