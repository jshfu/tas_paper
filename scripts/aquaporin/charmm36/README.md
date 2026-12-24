# CHARMM36m parameters for AQP1

The five files below are unmodified members of `toppar/` in the
[MacKerell lab July 2024 archive](https://github.com/mackerell-lab/charmm36-force-field/blob/283160ad9682f23e92d442d35feba71b2e6baae1/toppar_c36_jul24.tgz)
([MIT license](LICENSE), copyright 2025 mackerell-lab).

- `top_all36_prot.rtf` and `par_all36m_prot.prm`
- `top_all36_lipid.rtf` and `par_all36_lipid.prm`
- `toppar_water_ions.str`

Archive SHA-256: `a9382b5739c00092d626a074ba75db849e900080092c8560d46a3cf3a1fc85fc`.

## POPE torsion

The original CHARMM-GUI setup read `toppar_all36_lipid_ether.str`. Its
`CTL2 CEL1 CEL1 HEL1` term takes precedence over the generic `X CEL1 CEL1 X`
terms for two torsions per POPE molecule (366 in this system).
The stream identifies the source as `CG321 CG2D1 CG2D2O HGA4` in
`toppar/par_all36_cgenff.prm` from the same July archive.
[aqp1_pope.prm](aqp1_pope.prm) applies that parameter (6 kcal/mol,
periodicity 2, phase 180°) to the lipid atom types for this simulation.
This is a reproduction of the paper's setup, not a general lipid update.
