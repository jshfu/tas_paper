"""Assign membrane groups by topology and SPICE groups by covalent connectivity."""

import numpy as np
from ase.data import covalent_radii

# Formal charge of the group in the CHARMM topology used for the error plot.
CHARGE = {
    "N-terminal NH3": "+",
    "ethanolamine NH3": "+",
    "phosphate": "−",
    "C-terminal COO": "−",
    "lysine NH3": "+",
    "carboxylate": "−",
    "guanidinium": "+",
}

BACKBONE = {"N", "HN", "CA", "HA", "HA1", "HA2", "C", "O"}
PHOSPHATE = {"P", "O11", "O12", "O13", "O14"}
ETHANOLAMINE_NH3 = {"N", "HN1", "HN2", "HN3"}
ETHANOLAMINE_CH2 = {"C11", "C12", "H11A", "H11B", "H12A", "H12B"}
GLYCEROL = {"C1", "C2", "C3", "HA", "HB", "HS", "HX", "HY"}
ESTER = {"C21", "O21", "O22", "C31", "O31", "O32"}
ALKENE = {"C39", "C310", "H91", "H101"}
CARBOXYLATE = {
    ("ASP", "CG"),
    ("ASP", "OD1"),
    ("ASP", "OD2"),
    ("GLU", "CD"),
    ("GLU", "OE1"),
    ("GLU", "OE2"),
}
GUANIDINIUM = {"CZ", "NE", "NH1", "NH2", "HE", "HH11", "HH12", "HH21", "HH22"}
AMIDE = {
    ("ASN", "CG"),
    ("ASN", "OD1"),
    ("ASN", "ND2"),
    ("ASN", "HD21"),
    ("ASN", "HD22"),
    ("GLN", "CD"),
    ("GLN", "OE1"),
    ("GLN", "NE2"),
    ("GLN", "HE21"),
    ("GLN", "HE22"),
}
IMIDAZOLE = {"CG", "ND1", "CD2", "CE1", "NE2", "HD1", "HD2", "HE1", "HE2"}
HYDROXYL = {("SER", "OG"), ("SER", "HG1"), ("THR", "OG1"), ("THR", "HG1")}
PHENOL_OH = {"OH", "HH"}
THIOL = {"SG", "HG1"}
INDOLE = {
    "CG",
    "CD1",
    "CD2",
    "NE1",
    "CE2",
    "CE3",
    "CZ2",
    "CZ3",
    "CH2",
    "HD1",
    "HE1",
    "HE3",
    "HZ2",
    "HZ3",
    "HH2",
}
PHENYL = {
    ("PHE", "CG"),
    ("PHE", "CD1"),
    ("PHE", "CD2"),
    ("PHE", "CE1"),
    ("PHE", "CE2"),
    ("PHE", "CZ"),
    ("PHE", "HD1"),
    ("PHE", "HD2"),
    ("PHE", "HE1"),
    ("PHE", "HE2"),
    ("PHE", "HZ"),
    ("TYR", "CG"),
    ("TYR", "CD1"),
    ("TYR", "CD2"),
    ("TYR", "CE1"),
    ("TYR", "CE2"),
    ("TYR", "CZ"),
    ("TYR", "HD1"),
    ("TYR", "HD2"),
    ("TYR", "HE1"),
    ("TYR", "HE2"),
}
PROLINE_RING = {"CB", "HB1", "HB2", "CG", "HG1", "HG2", "CD", "HD1", "HD2"}


def group_of(resname: str, name: str, n_terminal: bool, c_terminal: bool) -> str:
    if resname == "TIP3":
        return "water"
    if resname == "POPE":
        if name in PHOSPHATE:
            return "phosphate"
        if name in ETHANOLAMINE_NH3:
            return "ethanolamine NH3"
        if name in ETHANOLAMINE_CH2:
            return "ethanolamine CH2"
        if name in GLYCEROL:
            return "glycerol"
        if name in ESTER:
            return "ester"
        if name in ALKENE:
            return "alkene"
        return "lipid tail"
    if n_terminal and name in {"N", "HT1", "HT2", "HT3"}:
        return "N-terminal NH3"
    if c_terminal and name in {"C", "OT1", "OT2"}:
        return "C-terminal COO"
    if name in BACKBONE:
        return "peptide backbone"
    if resname == "PRO" and name in PROLINE_RING:
        return "proline ring"
    key = (resname, name)
    if key in CARBOXYLATE:
        return "carboxylate"
    if resname == "ARG" and name in GUANIDINIUM:
        return "guanidinium"
    if resname == "LYS" and name in {"NZ", "HZ1", "HZ2", "HZ3"}:
        return "lysine NH3"
    if key in AMIDE:
        return "amide"
    if resname in {"HSD", "HSE"} and name in IMIDAZOLE:
        return "imidazole"
    if key in HYDROXYL:
        return "hydroxyl"
    if resname == "TYR" and name in PHENOL_OH:
        return "phenol OH"
    if resname == "CYS" and name in THIOL:
        return "thiol"
    if resname == "MET" and name == "SD":
        return "thioether"
    if resname == "TRP" and name in INDOLE:
        return "indole"
    if key in PHENYL:
        return "phenyl"
    return "aliphatic side chain"


def _valence(index: int, adjacency, hcount) -> int:
    return hcount[index] + len(adjacency[index])


def _carbonyl_oxygen(index: int, adjacency, atomic_numbers, hcount) -> bool:
    return atomic_numbers[index] == 8 and hcount[index] == 0 and len(adjacency[index]) == 1


def _carbonyl_carbon(index: int, adjacency, atomic_numbers, hcount) -> bool:
    if atomic_numbers[index] != 6:
        return False
    return any(
        _carbonyl_oxygen(neighbor, adjacency, atomic_numbers, hcount)
        for neighbor in adjacency[index]
    )


def _carboxylate_carbon(index: int, adjacency, atomic_numbers, hcount) -> bool:
    if not _carbonyl_carbon(index, adjacency, atomic_numbers, hcount):
        return False
    oxygens = [neighbor for neighbor in adjacency[index] if atomic_numbers[neighbor] == 8]
    return (
        len(oxygens) >= 2
        and all(hcount[oxygen] == 0 and len(adjacency[oxygen]) == 1 for oxygen in oxygens[:2])
        and sum(hcount[oxygen] == 0 and len(adjacency[oxygen]) == 1 for oxygen in oxygens) >= 2
    )


def _cycles(adjacency, size: int) -> list[frozenset[int]]:
    found: set[frozenset[int]] = set()
    for start in range(len(adjacency)):
        path = [start]
        seen = {start}

        def walk(previous: int, node: int, start=start, path=path, seen=seen) -> None:
            if len(path) == size:
                if start in adjacency[node] and start != previous:
                    found.add(frozenset(path))
                return
            for neighbor in adjacency[node]:
                if neighbor <= start or neighbor in seen:
                    continue
                path.append(neighbor)
                seen.add(neighbor)
                walk(node, neighbor)
                path.pop()
                seen.remove(neighbor)

        walk(-1, start)
    return list(found)


def groups_from_graph(atomic_numbers, adjacency, hcount, atoms_out: dict | None = None) -> set[str]:
    """Functional groups present in one molecule.

    Hydrogens are not nodes. ``hcount`` is the number of hydrogen neighbors.
    When ``atoms_out`` is given, it receives the heavy-atom indices of each group.
    """
    atomic_numbers = [int(number) for number in atomic_numbers]
    groups: set[str] = set()
    n_atoms = len(atomic_numbers)

    def add(name: str, *indices: int) -> None:
        groups.add(name)
        if atoms_out is None:
            return
        bucket = atoms_out.setdefault(name, set())
        bucket.update(int(index) for index in indices)

    def valence(index: int) -> int:
        return _valence(index, adjacency, hcount)

    for index in range(n_atoms):
        if atomic_numbers[index] == 8 and hcount[index] == 2 and not adjacency[index]:
            add("water", index)
        if atomic_numbers[index] == 15:
            oxygen_neighbors = [
                neighbor for neighbor in adjacency[index] if atomic_numbers[neighbor] == 8
            ]
            if len(oxygen_neighbors) >= 4:
                add("phosphate", index, *oxygen_neighbors)

    carboxylates = [
        index
        for index in range(n_atoms)
        if _carboxylate_carbon(index, adjacency, atomic_numbers, hcount)
    ]
    for carbon in carboxylates:
        anchors = [neighbor for neighbor in adjacency[carbon] if atomic_numbers[neighbor] == 6]
        oxygens = [neighbor for neighbor in adjacency[carbon] if atomic_numbers[neighbor] == 8]
        if not anchors:
            add("carboxylate", carbon, *oxygens)
            continue
        has_nitrogen = any(atomic_numbers[neighbor] == 7 for neighbor in adjacency[anchors[0]])
        add("C-terminal COO" if has_nitrogen else "carboxylate", carbon, *oxygens)

    for index in range(n_atoms):
        if atomic_numbers[index] != 7 or hcount[index] != 3 or len(adjacency[index]) != 1:
            continue
        anchor = adjacency[index][0]
        if atomic_numbers[anchor] != 6:
            continue
        if any(
            _carboxylate_carbon(neighbor, adjacency, atomic_numbers, hcount)
            for neighbor in adjacency[anchor]
        ):
            add("N-terminal NH3", index)
        if hcount[anchor] < 2:
            continue
        seen = {index, anchor}
        queue = [(anchor, 0)]
        while queue:
            node, depth = queue.pop(0)
            for neighbor in adjacency[node]:
                if neighbor in seen or atomic_numbers[neighbor] != 6:
                    continue
                seen.add(neighbor)
                if (
                    any(
                        _carboxylate_carbon(other, adjacency, atomic_numbers, hcount)
                        for other in adjacency[neighbor]
                    )
                    and depth + 1 >= 4
                ):
                    add("lysine NH3", index)
                if hcount[neighbor] >= 2:
                    queue.append((neighbor, depth + 1))
        if len(adjacency[anchor]) >= 1:
            for carbon in adjacency[anchor]:
                if atomic_numbers[carbon] != 6 or hcount[carbon] < 2 or carbon == index:
                    continue
                for oxygen in adjacency[carbon]:
                    if atomic_numbers[oxygen] != 8 or _carbonyl_oxygen(
                        oxygen, adjacency, atomic_numbers, hcount
                    ):
                        continue
                    if hcount[oxygen] == 1 or any(
                        atomic_numbers[other] == 15 for other in adjacency[oxygen]
                    ):
                        add("ethanolamine NH3", index)
                        add("ethanolamine CH2", anchor, carbon)

    for index in range(n_atoms):
        if atomic_numbers[index] != 6 or len(adjacency[index]) != 3:
            continue
        nitrogens = [neighbor for neighbor in adjacency[index] if atomic_numbers[neighbor] == 7]
        if len(nitrogens) == 3 and sum(hcount[nitrogen] for nitrogen in nitrogens) >= 5:
            add("guanidinium", index, *nitrogens)

    for index in range(n_atoms):
        if not _carbonyl_carbon(index, adjacency, atomic_numbers, hcount):
            continue
        oxygens = [neighbor for neighbor in adjacency[index] if atomic_numbers[neighbor] == 8]
        carbons = [neighbor for neighbor in adjacency[index] if atomic_numbers[neighbor] == 6]
        nitrogens = [neighbor for neighbor in adjacency[index] if atomic_numbers[neighbor] == 7]
        if any(hcount[nitrogen] == 2 and len(adjacency[nitrogen]) == 1 for nitrogen in nitrogens):
            add("amide", index, *oxygens, *nitrogens)
        if any(hcount[nitrogen] == 1 for nitrogen in nitrogens) and any(
            any(atomic_numbers[other] == 7 for other in adjacency[carbon]) for carbon in carbons
        ):
            add("peptide backbone", index, *oxygens, *nitrogens)
        if any(
            _carbonyl_oxygen(oxygen, adjacency, atomic_numbers, hcount) for oxygen in oxygens
        ) and any(hcount[oxygen] == 0 and len(adjacency[oxygen]) == 2 for oxygen in oxygens):
            add("ester", index, *oxygens)

    fives = _cycles(adjacency, 5)
    sixes = _cycles(adjacency, 6)
    aromatic: set[int] = set()
    phenyl_rings = []
    for cycle in sixes:
        if all(atomic_numbers[atom] == 6 and valence(atom) == 3 for atom in cycle):
            phenyl_rings.append(cycle)
            aromatic.update(cycle)
    imidazole_atoms: set[int] = set()
    for cycle in fives:
        labels = [atomic_numbers[atom] for atom in cycle]
        if (
            labels.count(7) == 2
            and labels.count(6) == 3
            and all(valence(atom) == 3 for atom in cycle)
        ):
            add("imidazole", *cycle)
            imidazole_atoms.update(cycle)
            aromatic.update(cycle)
    indole_rings: set[frozenset[int]] = set()
    for six in phenyl_rings:
        for five in fives:
            if len(six & five) != 2:
                continue
            labels = [atomic_numbers[atom] for atom in five]
            if (
                labels.count(7) == 1
                and labels.count(6) == 4
                and all(valence(atom) == 3 for atom in five)
            ):
                add("indole", *six, *five)
                indole_rings.add(six)
                aromatic.update(six)
                aromatic.update(five)
    if any(ring not in indole_rings for ring in phenyl_rings):
        add("phenyl", *(atom for ring in phenyl_rings if ring not in indole_rings for atom in ring))
    for cycle in fives:
        nitrogens = [atom for atom in cycle if atomic_numbers[atom] == 7]
        carbons = [atom for atom in cycle if atomic_numbers[atom] == 6]
        if len(nitrogens) != 1 or len(carbons) != 4:
            continue
        nitrogen = nitrogens[0]
        if hcount[nitrogen] != 0 or len(adjacency[nitrogen]) != 3:
            continue
        if sum(hcount[carbon] >= 2 for carbon in carbons) < 2:
            continue
        ring = set(cycle)
        if any(
            neighbor not in ring and _carbonyl_carbon(neighbor, adjacency, atomic_numbers, hcount)
            for neighbor in adjacency[nitrogen]
        ):
            add("proline ring", *cycle)

    alkene_atoms: set[int] = set()
    for index in range(n_atoms):
        if atomic_numbers[index] != 6 or index in aromatic or valence(index) != 3:
            continue
        for neighbor in adjacency[index]:
            if neighbor <= index or atomic_numbers[neighbor] != 6 or neighbor in aromatic:
                continue
            if valence(neighbor) == 3:
                add("alkene", index, neighbor)
                alkene_atoms.add(index)
                alkene_atoms.add(neighbor)

    for index in range(n_atoms):
        if atomic_numbers[index] != 8 or hcount[index] != 1 or len(adjacency[index]) != 1:
            continue
        anchor = adjacency[index][0]
        if atomic_numbers[anchor] != 6:
            continue
        if anchor in aromatic:
            add("phenol OH", index)
        elif not _carbonyl_carbon(anchor, adjacency, atomic_numbers, hcount):
            add("hydroxyl", index)
    for index in range(n_atoms):
        if atomic_numbers[index] != 16:
            continue
        carbons = [neighbor for neighbor in adjacency[index] if atomic_numbers[neighbor] == 6]
        if hcount[index] == 1 and len(carbons) == 1 and len(adjacency[index]) == 1:
            add("thiol", index)
        if hcount[index] == 0 and len(adjacency[index]) == 2 and len(carbons) == 2:
            add("thioether", index)

    for index in range(n_atoms):
        if atomic_numbers[index] != 6 or hcount[index] != 1:
            continue
        carbon_neighbors = [
            neighbor for neighbor in adjacency[index] if atomic_numbers[neighbor] == 6
        ]
        if len(carbon_neighbors) != 2:
            continue
        if not any(
            atomic_numbers[neighbor] == 8
            and not _carbonyl_oxygen(neighbor, adjacency, atomic_numbers, hcount)
            for neighbor in adjacency[index]
        ):
            continue
        if all(
            hcount[neighbor] >= 2
            and any(
                atomic_numbers[other] == 8
                and not _carbonyl_oxygen(other, adjacency, atomic_numbers, hcount)
                for other in adjacency[neighbor]
            )
            for neighbor in carbon_neighbors
        ):
            add("glycerol", index, *carbon_neighbors)

    alkyl = [
        index
        for index in range(n_atoms)
        if atomic_numbers[index] == 6
        and index not in aromatic
        and index not in alkene_atoms
        and valence(index) >= 4
        and all(atomic_numbers[neighbor] == 6 for neighbor in adjacency[index])
    ]
    alkyl_set = set(alkyl)
    seen: set[int] = set()
    for start in alkyl:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in adjacency[node]:
                if neighbor in alkyl_set and neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        if len(component) >= 8:
            add("lipid tail", *component)
        elif len(component) >= 1:
            add("aliphatic side chain", *component)
    return groups


def heavy_group_indices(numbers: np.ndarray, positions: np.ndarray, *, presence_only=False):
    """Original-atom indices of the heavy atoms in each functional group."""
    n_atoms = int(numbers.shape[0])
    if n_atoms == 0:
        return {}
    radii = covalent_radii[numbers]
    delta = positions[:, None, :] - positions[None, :, :]
    distance_squared = np.einsum("ijk,ijk->ij", delta, delta)
    cutoff = 1.2 * (radii[:, None] + radii[None, :])
    bonded = (distance_squared < cutoff * cutoff) & (distance_squared > 0.16)
    np.fill_diagonal(bonded, False)
    heavy = np.flatnonzero(numbers != 1)
    if heavy.size == 0:
        return {}
    heavy_list = heavy.tolist()
    remap = {int(old): new for new, old in enumerate(heavy_list)}
    adjacency = [[] for _ in heavy_list]
    hcount = [0] * len(heavy_list)
    left, right = np.nonzero(np.triu(bonded))
    for first, second in zip(left.tolist(), right.tolist()):
        first_heavy = int(numbers[first]) != 1
        second_heavy = int(numbers[second]) != 1
        if first_heavy and second_heavy:
            a = remap[first]
            b = remap[second]
            adjacency[a].append(b)
            adjacency[b].append(a)
        elif first_heavy and not second_heavy:
            hcount[remap[first]] += 1
        elif second_heavy and not first_heavy:
            hcount[remap[second]] += 1
    if presence_only:
        return groups_from_graph(numbers[heavy].tolist(), adjacency, hcount)
    found: dict[str, set[int]] = {}
    groups_from_graph(numbers[heavy].tolist(), adjacency, hcount, atoms_out=found)
    original = heavy
    return {
        name: original[np.asarray(list(indices), dtype=np.int64)]
        for name, indices in found.items()
        if indices
    }
