"""Water transport through four AQP1 pores in the fixed membrane cell."""

import h5py
import numpy as np

from scripts.aquaporin.protocol import DRIVE_PN, HALF_WIDTH, TEMPERATURE

# Pore centers in Å from the water occupancy peaks of the downward CHARMM run.
CENTERS = np.array(
    [
        [54.18844509, 32.36759472],
        [30.91287136, 41.09593487],
        [62.91678524, 55.64316845],
        [39.64121151, 64.37150860],
    ]
)
# Convert waters/ns and MPa to cm³/s via RT/N_A.
CONVERSION = 1e9 * 8.314462618 * TEMPERATURE / 6.02214076e23


def frames(directory, method):
    """Yield time in ps, cell lengths and Cartesian coordinates in Å."""
    if method == "charmm36m":
        from MDAnalysis.coordinates.DCD import DCDReader

        for segment in range(50):
            with DCDReader(str(directory / f"nvt_bias_z_{segment + 1}.dcd")) as reader:
                if len(reader) != 100:
                    raise ValueError(f"Incomplete DCD segment {segment + 1}")
                for ts in reader:
                    yield (
                        100 * segment + ts.frame + 1,
                        ts.dimensions[:3].astype(float),
                        ts.positions,
                    )
    else:
        with h5py.File(directory / "nvt.h5") as h5:
            data = h5["traj/frames"]
            if not np.array_equal(data["step"][:], 1000 * np.arange(5001)):
                raise ValueError("Expected 0–5 ns with a 1 ps stride")
            for t, cell in enumerate(data["cell"][:]):
                yield t, np.diag(cell).astype(float), data["positions"][t]


def minimum_image(delta, box):
    return delta - box * np.round(delta / box)


def nearest(xy, box, centers=CENTERS):
    delta = minimum_image(xy[:, None, :] - centers, box[:2])
    d2 = np.sum(delta**2, axis=2)
    labels = d2.argmin(axis=1)
    return labels, d2[np.arange(len(labels)), labels]


class Passages:
    """Track entry side and pore until each oxygen exits the central slab."""

    def __init__(self, n):
        self.last = np.zeros(n, dtype=int)
        self.entry = self.last.copy()
        self.channel = np.full(n, -1)
        self.inside = np.zeros(n, dtype=bool)
        self.events = []

    def update(self, t, side, valid, channel):
        inside = valid & (channel >= 0)
        outside = valid & (side != 0)
        new = inside & (self.channel < 0)
        self.channel[new] = channel[new]
        self.entry[new] = self.last[new]
        exit_mask = outside & self.inside
        for i in np.flatnonzero(exit_mask & (side == -self.entry)):
            self.events.append((t, i, self.channel[i], side[i]))
        self.channel[exit_mask] = -1
        self.last[outside] = side[outside]
        self.inside = inside


class Bilayer:
    """Track non-pore excursions from a leaflet to the bilayer midplane."""

    def __init__(self, n):
        self.entry = np.zeros(n, int)
        self.pore = np.zeros(n, bool)
        self.deep = np.zeros(n, bool)
        self.reached = set()
        self.crossed = set()

    def update(self, pos, box, lo, hi):
        z = pos[:, 2]
        side = np.where(z < lo, -1, np.where(z > hi, 1, 0))
        inside = np.flatnonzero(side == 0)
        self.pore[inside] |= nearest(pos[inside, :2], box)[1] <= 64
        self.deep[inside] |= (z[inside] - (lo + hi) / 2) * self.entry[inside] <= 0
        outside = side != 0
        done = outside & self.deep & ~self.pore & (self.entry != 0)
        self.reached.update(np.flatnonzero(done))
        self.crossed.update(np.flatnonzero(done & (side == -self.entry)))
        self.entry[outside] = side[outside]
        self.deep[outside] = self.pore[outside] = False

    def summary(self, oxygen):
        reached = self.reached.union(np.flatnonzero(self.deep & ~self.pore & (self.entry != 0)))
        return {
            "midplane_oxygen_indices": oxygen[sorted(reached)].tolist(),
            "crossing_oxygen_indices": oxygen[sorted(self.crossed)].tolist(),
        }


def analyze(directory, method, sign, phosphorus, oxygen, markers, destination):
    n = len(oxygen)
    passages = Passages(n)
    bilayer = Bilayer(n)
    planes = np.zeros((2, 4), int)
    pressure = []
    previous = None
    previous_xy = None
    times = []
    landmark_sum = np.zeros(6)
    z_all = np.empty((5001, n), np.float32)
    channels = np.full(z_all.shape, -1, np.int8)
    for frame, (t, box, xyz) in enumerate(frames(directory, method)):
        if xyz.shape != (84552, 3) or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid frame at {t} ps")
        times.append(t)
        raw = xyz[oxygen].astype(float)
        pos = raw % box
        z = pos[:, 2]
        z_all[frame] = z
        low, high = box[2] * np.array([0.375, 0.625])
        side = np.where(z < low, -1, np.where(z > high, 1, 0))
        slab = np.flatnonzero(side == 0)
        labels, d2 = nearest(pos[slab, :2], box)
        channels[frame, slab] = np.where(d2 <= 64, labels, -1)
        valid = np.ones(n, bool) if previous is None else abs(z - previous) <= box[2] / 2
        passages.update(t, side, valid, channels[frame])
        # Match the final 4,000 intervals despite the extra t=0 HDF5 frame.
        if 1000 < t <= 5000:
            layer = (z < HALF_WIDTH) | (z >= box[2] - HALF_WIDTH)
            pressure.append(100 * sign * DRIVE_PN * layer.sum() / (box[0] * box[1]))
            # Measure flux inside the pore, separately from complete passages.
            for i, plane in enumerate((0.46 * box[2], 0.54 * box[2])):
                up = (previous < plane) & (z >= plane)
                down = (previous >= plane) & (z < plane)
                take = valid & (up | down)
                fraction = (plane - previous[take]) / (z[take] - previous[take])
                start_xy = previous_xy[take]
                shift = minimum_image(pos[take, :2] - start_xy, box[:2])
                pore, r2 = nearest(start_xy + fraction[:, None] * shift, box)
                np.add.at(planes[i], pore, np.where(up[take], 1, -1) * (r2 <= 16))
        previous, previous_xy = z, pos[:, :2]

        # Average dipoles within each occupied bin before averaging over time.
        p = xyz[phosphorus, 2].astype(float) % box[2]
        lower = p < np.median(p)
        lo, hi = p[lower].mean(), p[~lower].mean()
        bilayer.update(pos, box, lo, hi)
        marker_z = (xyz[markers, 2].astype(float) % box[2]).mean(axis=1)
        landmark_sum += [box[2], lo, hi, *marker_z]
        if frame == 0:
            start = lo - 4
            bins = round((hi + 4 - start) / 0.5)
            counts, projection, occupied = np.zeros((3, 4, bins))
        window = (z >= start) & (z < start + 0.5 * bins)
        subset = np.flatnonzero(window)
        # Profile axes use the coordinates recorded in the float32 water tracks.
        pore, r2 = nearest(pos[subset, :2], box, CENTERS.astype(np.float32))
        idx = subset[r2 <= 16]
        dipole = sum(minimum_image(xyz[oxygen[idx] + offset] - raw[idx], box) for offset in (1, 2))
        cosine = dipole[:, 2] / np.linalg.norm(dipole, axis=1)
        flat = pore[r2 <= 16] * bins + np.floor((z[idx] - start) / 0.5).astype(int)
        count = np.bincount(flat, minlength=4 * bins).reshape(4, bins)
        total = np.bincount(flat, weights=cosine, minlength=4 * bins).reshape(4, bins)
        counts += count
        projection += total / np.maximum(count, 1)
        occupied += count > 0

    events = np.array(passages.events, dtype=int).reshape(-1, 4)
    events[:, 1] = oxygen[events[:, 1]]
    used = np.any(channels >= 0, axis=0)
    np.savez_compressed(
        destination,
        time_ps=times,
        oxygen_index=oxygen[used],
        z=z_all[: len(times), used],
        channel=channels[: len(times), used],
        events=events,
        centers=CENTERS,
        box_z=landmark_sum[0] / len(times),
        leaflets=landmark_sum[1:3] / len(times),
        marker_z=landmark_sum[3:] / len(times),
        z_bin=start + 0.5 * (np.arange(bins) + 0.5),
        density=counts / (0.5 * len(times)),
        cos_theta=np.divide(
            projection,
            occupied,
            out=np.full_like(projection, np.nan),
            where=occupied > 0,
        ),
    )
    flux = planes.mean(axis=0) / 4
    dp = float(np.mean(pressure))
    count = int((events[:, 0] >= 1500).sum())
    return {
        "pressure_MPa": dp,
        "non_pore": bilayer.summary(oxygen),
        "signed_plane_counts": planes.tolist(),
        "flux_per_ns": flux.tolist(),
        "pf_cm3_s": CONVERSION * float(flux.mean()) / dp,
        "passages": len(events),
        "rate_per_ns": count / 3.5,
        "rate_se_per_ns": np.sqrt(count) / 3.5,
    }


def passage_estimate(directory, method, results):
    """Repeat the two-drive estimate with signed complete passages in the final 4 ns."""
    drives = []
    for direction in ("up", "down"):
        with np.load(directory / f"{method}_{direction}.npz") as data:
            events = data["events"]
        events = events[events[:, 0] > 1000]
        net = np.bincount(events[:, 2], weights=events[:, 3], minlength=4)
        drives.append({"pressure_MPa": results[direction]["pressure_MPa"], "flux_per_ns": net / 4})
    return paired(*drives)


def paired(up, down):
    flux = np.subtract(up["flux_per_ns"], down["flux_per_ns"])
    pf = CONVERSION * flux / (up["pressure_MPa"] - down["pressure_MPa"])
    return {
        "pf_cm3_s": pf.mean(),
        "pore_sd_cm3_s": pf.std(ddof=1),
        "by_pore_cm3_s": pf.tolist(),
    }
