"""Presentation units for the published energy and force errors."""

from ase import units

MEV_TO_KCAL_MOL = units.mol / (1000 * units.kcal)
ENERGY_UNIT = r"kcal mol$^{-1}$"
FORCE_UNIT = ENERGY_UNIT + r" Å$^{-1}$"
