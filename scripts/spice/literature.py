"""Published SPICE comparison data used by Figure 3 and the SI tables.

Water curves in data/figures/spice.json: MACE-OFF23 and experiment from
Kovács et al.; MACELES-OFF digitized from Kim et al., Fig. 7a,c.
Experimental diffusion: Reddy et al., https://doi.org/10.1063/1.4967719.
Water viscosities: NIST, in Pa s. Experimental and MACELES-OFF results for
the 39 liquids are in data/md/liquids/initial/organic_fluid_MACELES-OFF.csv
from Kim et al. (DOI below).
"""

SUBSETS = {
    "test_pubchem": "PubChem",
    "test_des370k_monomers": "DES370K\nmonomers",
    "test_des370k_dimers": "DES370K\ndimers",
    "test_dipeptides": "Dipeptides",
    "test_solvated_amino_acids": "Solvated\namino acids",
    "test_water": "Water",
    "test_qmugs": "QMugs",
}

# All rows follow SUBSETS. Energies in meV/atom, Cartesian forces in meV/Å.
# MACE-OFF23: Kovács et al., Table S1 (E and Ftotal), excluding tripeptides.
# MACELES-OFF: Kim et al., Table 3, LES force MAE row (arXiv:2507.14302v1).
# eSEN: Fu et al., Table 5. No RMSE or PubChem exclusion list reported.
MACE_SOURCE = "https://doi.org/10.1021/jacs.4c07099"
MACELES_SOURCE = "https://doi.org/10.1021/acs.jctc.5c01400"
ESEN_SOURCE = "https://arxiv.org/html/2502.12147v2#S6.T5"

FORCE_MAE = {
    "mace_off_s": [35.68, 17.63, 16.31, 25.07, 38.56, 28.53, 41.45],
    "mace_off_m": [20.57, 9.36, 9.02, 14.27, 23.26, 15.27, 23.58],
    "mace_off_l": [14.75, 6.58, 6.62, 10.19, 19.43, 13.57, 16.93],
    "mace_les_off": [17.24, 7.65, 7.48, 11.46, 18.37, 12.54, 20.11],
    "esen_s": [6.10, 1.85, 2.77, 3.04, 5.76, 3.88, 5.70],
    "esen_l": [4.21, 1.24, 2.12, 2.00, 3.68, 2.50, 3.78],
}
ENERGY_MAE = {
    "mace_off_s": [1.41, 1.04, 0.98, 0.84, 1.60, 1.67, 1.03],
    "mace_off_m": [0.91, 0.63, 0.58, 0.52, 1.21, 0.76, 0.69],
    "mace_off_l": [0.88, 0.59, 0.54, 0.42, 0.98, 0.83, 0.45],
    "esen_s": [0.22, 0.17, 0.20, 0.10, 0.30, 0.24, 0.16],
    "esen_l": [0.15, 0.13, 0.15, 0.07, 0.25, 0.15, 0.12],
}
ENERGY_RMSE = {
    "mace_off_s": [2.74, 1.47, 1.51, 1.26, 1.98, 2.07, 1.28],
    "mace_off_m": [2.02, 0.90, 0.91, 0.85, 1.55, 0.99, 0.89],
    "mace_off_l": [2.48, 0.84, 0.87, 0.70, 1.32, 0.99, 0.58],
}
FORCE_RMSE = {
    "mace_off_s": [61.83, 26.15, 28.48, 36.97, 53.55, 39.33, 62.46],
    "mace_off_m": [40.51, 14.31, 16.81, 22.25, 32.19, 21.40, 36.73],
    "mace_off_l": [33.34, 10.27, 12.81, 16.19, 26.91, 18.78, 27.17],
}
