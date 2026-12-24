"""Paths and immutable settings shared by the SPICE stages."""

from pathlib import Path

CHECKPOINT = Path("data/checkpoints/so3former_small_seed3")
SMALL_CAMPAIGNS = tuple(f"so3former_small_seed{i}" for i in range(5))
SMALL_CHECKPOINTS = ("so3former_small", *SMALL_CAMPAIGNS[1:])
WATER = Path("data/md/water")
BOX = WATER / "initial_coordinates.xyz"
TRAJECTORY = WATER / "trajectories" / CHECKPOINT.name / "298.15K/npt.h5"
WATER_ANALYSIS = Path("outputs/md/water/example.json")
