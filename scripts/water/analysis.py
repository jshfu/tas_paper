"""Water production statistics, using the same frame windows as the SPICE panels."""

import h5py
import numpy as np
from ase import units
from ase.data import atomic_masses
from scipy.spatial import cKDTree


def water_properties(path, model, temperature, viscosity):
    """Density, room-temperature RDF and short-range diffusion for Figure 3."""
    from scripts.water.diffusion import diffusion

    # Small uses CODATA 2018 masses and integrated shells. Medium and LES
    # use ASE's default mass conversion and midpoint shells.
    small = model.startswith("so3former_small")
    stats = summarize(
        path,
        rdf=temperature == 298.15 and model != "so3former_les",
        midpoint=not small,
        amu_per_angstrom3_to_g_cm3=1.66053906660 if small else units._amu * 1e27,
    )
    stats.update(model=model, temperature_K=temperature)
    if small or model == "so3former_medium":
        stats.update(diffusion(path, temperature, viscosity))
    return stats


def oxygen_rdf(positions, cells, edges, midpoint=False):
    """Normalize distinct minimum-image pairs separately at each NPT volume."""
    shells = 4 * np.pi / 3 * np.diff(edges**3)
    if midpoint:
        shells = 4 * np.pi * ((edges[:-1] + edges[1:]) / 2) ** 2 * np.diff(edges)
    n = positions.shape[1]
    histogram = np.zeros_like(shells)
    for xyz, cell in zip(positions, cells, strict=True):
        axes = np.diag(cell)
        if not np.allclose(cell, np.diag(axes)) or axes.min() < 2 * edges[-1]:
            raise ValueError("RDF requires an orthorhombic cell at least twice the RDF radius")
        xyz = np.minimum(xyz % axes, np.nextafter(axes, 0))
        pairs = cKDTree(xyz, boxsize=axes).query_pairs(edges[-1], output_type="ndarray")
        delta = xyz[pairs[:, 0]] - xyz[pairs[:, 1]]
        delta -= axes * np.rint(delta / axes)
        counts = np.histogram(np.linalg.norm(delta, axis=1), edges)[0]
        histogram += counts * np.prod(axes) / (n * (n - 1) / 2 * shells)
    return histogram / len(positions)


def summarize(
    path,
    first=2000,
    block_size=5000,
    blocks=4,
    stride=20,
    *,
    rdf=True,
    midpoint=False,
    amu_per_angstrom3_to_g_cm3=units._amu * 1e27,
):
    stop = first + blocks * block_size
    edges = np.linspace(0, 8, 251)
    rdfs = []
    with h5py.File(path) as source:
        frames = source["traj/frames"]
        numbers = source["traj/static/atomic_numbers"][:]
        if not np.array_equal(frames["step"][:stop], np.arange(stop) * 100):
            raise ValueError("Missing or irregular trajectory frames in the analysis window")
        cells = frames["cell"][first:stop].astype(float)
        density = atomic_masses[numbers].sum() * amu_per_angstrom3_to_g_cm3 / np.linalg.det(cells)
        for start in range(0, len(cells) if rdf else 0, block_size):
            xyz = frames["positions"][first + start : first + start + block_size : stride]
            rdfs.append(
                oxygen_rdf(
                    xyz[:, numbers == 8].astype(float),
                    cells[start : start + block_size : stride],
                    edges,
                    midpoint,
                )
            )
    means = density.reshape(blocks, block_size).mean(axis=1)
    result = {
        "trajectory": str(path),
        "first_frame": first,
        "stop_frame_exclusive": stop,
        "rdf_stride": stride,
        "density_g_cm3": means.mean(),
        "block_means": means.tolist(),
        "block_sd": means.std(ddof=1),
        "standard_error": means.std(ddof=1) / np.sqrt(blocks),
    }
    if rdf:
        result.update(
            r_oo=((edges[:-1] + edges[1:]) / 2).tolist(),
            g_oo=np.mean(rdfs, axis=0).tolist(),
            g_oo_sd=np.std(rdfs, axis=0, ddof=1).tolist(),
        )
    return result
