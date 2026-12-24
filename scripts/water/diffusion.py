"""Toroidal water center-of-mass diffusion and hydrodynamic size correction."""

import h5py
import numpy as np
from ase.data import atomic_masses
from scipy.spatial import cKDTree
from scipy.special import erfc


def minimum_image(delta, lengths):
    return delta - lengths * np.floor(delta / lengths + 0.5)


def water_membership(numbers, xyz, lengths):
    """Assign fixed molecular topology from the first frame under PBC."""
    oxygens = np.flatnonzero(numbers == 8)
    hydrogens = np.flatnonzero(numbers == 1)
    if not len(oxygens) or len(numbers) != 3 * len(oxygens) or len(hydrogens) != 2 * len(oxygens):
        raise ValueError("Expected a water-only trajectory")
    wrapped = np.minimum(xyz.astype(float) % lengths, np.nextafter(lengths, 0))
    distances, nearest = cKDTree(wrapped[oxygens], boxsize=lengths).query(wrapped[hydrogens])
    if distances.max() > 1.3 or not np.all(np.bincount(nearest, minlength=len(oxygens)) == 2):
        raise ValueError("Cannot establish water bonding from first-frame O–H distances")
    return np.column_stack((oxygens, hydrogens[np.argsort(nearest, kind="stable")].reshape(-1, 2)))


def reconstruct_chunk(raw, lengths):
    """Make each O-H-H molecule whole, then wrap its COM into [0,L)."""
    lengths = lengths[:, None, :]
    oxygen = raw[:, :, 0]
    hydrogens = minimum_image(raw[:, :, 1:] - oxygen[:, :, None], lengths[:, :, None])
    max_bond = np.linalg.norm(hydrogens, axis=-1).max()
    if max_bond > 2.0:
        raise ValueError(f"O-H-H indexing or minimum image failed: max O-H = {max_bond:.3f} Å")
    hydrogen_fraction = atomic_masses[1] / (atomic_masses[8] + 2 * atomic_masses[1])
    com = oxygen + hydrogen_fraction * hydrogens.sum(axis=2)
    return np.remainder(com, lengths)


def hydrodynamic_shape_factors(lengths, alpha=2.0, shell=12):
    """Return zeta_ii/L_i for an orthorhombic box via converged Ewald sums.

    Eq. (4) of https://arxiv.org/html/2307.01591 (Kikugawa generalization).
    Lengths can be in arbitrary units, with alpha in inverse length units.
    """
    lengths = np.asarray(lengths, dtype=float)
    grid = np.arange(-shell, shell + 1)
    indices = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)
    indices = indices[np.any(indices != 0, axis=1)]
    real = indices * lengths
    r2 = np.sum(real**2, axis=1)
    r = np.sqrt(r2)
    screened = erfc(alpha * r) / r
    real_sum = 0.5 * np.sum(
        screened[:, None]
        + real**2
        / r2[:, None]
        * (screened + 2 * alpha / np.sqrt(np.pi) * np.exp(-(alpha**2) * r2))[:, None],
        axis=0,
    )
    reciprocal = 2 * np.pi * indices / lengths
    k2 = np.sum(reciprocal**2, axis=1)
    weight = np.exp(-k2 / (4 * alpha**2))
    volume = np.prod(lengths)
    reciprocal_sum = (
        np.pi
        / volume
        * np.sum(
            (4 * weight / k2)[:, None]
            - reciprocal**2
            / (alpha**2 * k2[:, None])
            * (weight * (1 + 4 * alpha**2 / k2))[:, None],
            axis=0,
        )
    )
    return -1.5 * (real_sum + reciprocal_sum - np.pi / (alpha**2 * volume) - alpha / np.sqrt(np.pi))


def finite_size_correction(cells, temperature_K, viscosity_Pa_s):
    """Mean directional Yeh--Hummer correction, per frame, in A^2/ps.

    Use the orthorhombic generalization for noncubic boxes.
    Viscosity is supplied explicitly; experimental water is an approximation
    when a model-specific viscosity has not been measured.
    """
    lengths = np.diagonal(cells, axis1=1, axis2=2)
    diagonal = np.zeros_like(cells)
    diagonal[:, np.arange(3), np.arange(3)] = lengths
    if not np.allclose(cells, diagonal, atol=1e-6, rtol=0) or np.any(lengths <= 0):
        raise ValueError("The finite-size correction requires orthorhombic cells")
    if temperature_K <= 0 or viscosity_Pa_s <= 0:
        raise ValueError("Temperature and viscosity must be positive")
    effective_length_A = np.cbrt(np.prod(lengths, axis=1))
    shapes = lengths / effective_length_A[:, None]
    shape = shapes.mean(axis=0)
    if not np.allclose(shapes, shape, rtol=1e-5, atol=1e-7):
        raise ValueError("Box aspect ratio varies; frame-dependent Ewald sums are needed")
    shape_factor = hydrodynamic_shape_factors(shape).mean()
    correction_m2_s = (
        shape_factor
        * 1.380649e-23
        * temperature_K
        / (6 * np.pi * viscosity_Pa_s * effective_length_A * 1e-10)
    )
    return correction_m2_s * 1e8


def fit_diffusion(positions):
    """Einstein slope over lags 20–100 ps, averaging over all time origins."""
    n, molecules, _ = positions.shape
    lag = np.arange(400, 2001)
    # Sum correlations in frequency space, batching molecules to bound memory.
    power = np.zeros(n + 1)
    for start in range(0, molecules, 64):
        x = positions[:, start : start + 64]
        power += (abs(np.fft.rfft(x, n=2 * n, axis=0)) ** 2).sum(axis=(1, 2))
    corr = np.fft.irfft(power, n=2 * n)[lag]
    squares = np.r_[0.0, np.cumsum(np.einsum("ijk,ijk->i", positions, positions))]
    msd = (squares[n - lag] + squares[n] - squares[lag] - 2 * corr) / ((n - lag) * molecules)
    return np.polyfit(lag * 0.05, msd, 1)[0] / 6


def diffusion(path, temperature, viscosity):
    """Periodic and corrected D, each with a four-block SD, in 10⁻⁹ m²/s."""
    with h5py.File(path) as source:
        frames = source["traj/frames"]
        if not np.array_equal(frames["step"][2000:22000], np.arange(2000, 22000) * 100):
            raise ValueError(f"Expected a 1 ns window sampled every 50 fs: {path}")
        cells = frames["cell"][2000:22000].astype(float)
        lengths = np.diagonal(cells, axis1=1, axis2=2)
        numbers = source["traj/static/atomic_numbers"][:]
        index = water_membership(numbers, frames["positions"][2000], lengths[0])
        positions = np.empty((len(cells), len(index), 3))
        for start in range(0, len(cells), 128):
            stop = min(start + 128, len(cells))
            raw = frames["positions"][2000 + start : 2000 + stop]
            positions[start:stop] = reconstruct_chunk(
                raw[:, index].astype(float), lengths[start:stop]
            )
    # Unwrap with the destination cell, then remove collective translation.
    for start in range(len(cells) - 1, 0, -128):
        first = max(1, start - 127)
        positions[first : start + 1] = minimum_image(
            np.diff(positions[first - 1 : start + 1], axis=0), lengths[first : start + 1, None]
        )
    np.cumsum(positions, axis=0, out=positions)
    positions -= positions.mean(axis=1, keepdims=True)
    correction = finite_size_correction(cells, temperature, viscosity)
    periodic = fit_diffusion(positions)
    blocks = np.array([fit_diffusion(x) for x in np.split(positions, 4)])
    corrected_blocks = blocks + correction.reshape(4, -1).mean(axis=1)
    return {
        "periodic_diffusion_1e9_m2_s": 10 * periodic,
        "periodic_diffusion_block_sd_1e9_m2_s": 10 * blocks.std(ddof=1),
        "diffusion_1e9_m2_s": 10 * (periodic + correction.mean()),
        "diffusion_block_sd_1e9_m2_s": 10 * corrected_blocks.std(ddof=1),
    }
