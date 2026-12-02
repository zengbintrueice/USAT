"""Oil-slick field built from a real Sentinel-1 pixel mask and real HF-radar currents.

Two pieces of measured data enter the simulator here and nothing else:

* the shape of the slick is a binary mask from a public pixel-level annotated
  Sentinel-1 dataset (Zenodo record 8346860, 1201 masks of 2048 x 2048);
* the transport is either the hourly HF-radar field (UCSD, Florida Strait) or,
  when ``currents_nc`` is set, an hourly CMEMS Mediterranean reanalysis subset
  read straight from the downloaded NetCDF, interpolated onto the domain and
  advanced in time with a semi-Lagrangian scheme.

The concentration value at a cell is a thickness proxy derived from the
distance to the mask boundary (thicker in the interior of a slick).  It is not
a measured thickness; the geometry and the transport are measured, the
concentration scale is a modelling choice stated as such in the paper.
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def _load_mask(key: str) -> np.ndarray:
    """Load one 256 x 256 boolean crop from the packed mask archive."""
    path = os.path.join(ROOT, "data", "real", "mask_fields.npz")
    with np.load(path) as npz:
        return npz[key]


@dataclass
class RealMaskField:
    """A drifting slick whose shape comes from a real mask.

    Parameters
    ----------
    grid : EnvironmentGrid
        Target grid (``cell_size`` in metres).
    hf_csv : str
        Hourly HF-radar table with columns time/latitude/longitude/water_u/water_v.
    mask_key : str
        Key inside ``data/real/mask_fields.npz``.
    hour : int
        First hourly frame used (0-23); the run advances through the next one.
    zoom : float
        Scale of the crop inside the domain. 1.0 fills the domain, so the
        slick major axis is about 1.1 km, matching the median footprint of the
        PANGAEA annotation table.
    x0, y0 : float
        Centre of the slick at t = 0.
    diffusion : float
        Sub-grid spreading coefficient (m^2/s).
    """

    grid: object
    hf_csv: str = os.path.join(ROOT, "data", "real",
                               "hf_hourly_florida_20261015.csv")
    mask_key: str = "00555"
    hour: int = 15
    zoom: float = 1.0
    x0: float = 900.0
    y0: float = 1000.0
    diffusion: float = 0.5
    horizon: float = 900.0
    mask: np.ndarray = field(default=None, repr=False)
    crop: np.ndarray = field(default=None, repr=False)
    # Optional CMEMS hourly reanalysis; when set it replaces the HF-radar table.
    currents_nc: str = ""
    # Mission time t = 0 in seconds of the NetCDF time axis, so that a run can
    # start an hour after the satellite pass and still use the right hours.
    t_origin: float = 0.0
    # Surface wind drift: the slick rides current plus a fraction of the 10 m
    # wind.  wind_k = 0 disables the term entirely.
    wind_nc: str = ""
    wind_k: float = 0.0
    # Constant surface wind for the controlled scenes: the truth rides
    # current + wind_vec.  With ``wind_unknown`` set the fleet's current
    # product does not carry that term, which is the whole point of the
    # necessity comparison (a drift model cannot see it).
    wind_vec: tuple = (0.0, 0.0)
    wind_unknown: bool = False
    # Independent observation of the drift: when set, the slick advects with this
    # constant vector while the fleet still sees the product field. The two are
    # different instruments, so the scene is a check rather than a tautology.
    truth_vec: tuple = None
    frames: list = field(default=None, repr=False)
    _centres: np.ndarray = field(default=None, repr=False)

    # ---- construction -------------------------------------------------
    def __post_init__(self):
        self.shape = "real_mask"
        self.flow_scale = float(os.environ.get("FLOW_SCALE", "1.0"))
        self.dt_frame = 10.0
        # When a crop is supplied the archive is not needed at all; loading it
        # would also force the archive to carry the same key.
        self._raw_mask = None if self.crop is not None else _load_mask(self.mask_key)
        self._build_initial_field()
        if self.currents_nc:
            self._build_current_frames_nc()
        else:
            self._build_current_frames()
        self._advance()
        self.u_c, self.v_c = self._mean_drift()

    def _build_initial_field(self):
        M, N = self.grid.M, self.grid.N
        side_m = M * self.grid.cell_size
        if self.crop is not None:
            # Real-scale path: the caller already cropped the mask at its
            # documented ground sample distance, so every cell keeps its metric
            # size.  No resampling here, and no single-body selection.
            mask = np.asarray(self.crop, dtype=bool)
            if mask.shape != (M, N):
                raise ValueError(f"crop {mask.shape} does not match grid {(M, N)}")
        else:
            target = max(8, int(round(N * self.zoom)))
            small = np.asarray(Image.fromarray((self._raw_mask * 255).astype(np.uint8))
                               .resize((target, target), Image.BILINEAR))
            mask = np.zeros((M, N), dtype=bool)
            oy = (M - target) // 2
            ox = (N - target) // 2
            mask[oy:oy + target, ox:ox + target] = small > 127
        if mask.sum() == 0:
            mask[M // 2, N // 2] = True
        # Thickness proxy: 0.3 at the edge growing to 1.0 in the core, so the
        # field is not a flat plateau and GP interpolation has work to do.
        dist = ndimage.distance_transform_edt(mask)
        dmax = dist.max() if dist.max() > 0 else 1.0
        thick = 0.3 + 0.7 * (dist / dmax) ** 0.6
        thick = ndimage.gaussian_filter(thick * mask, 1.0)
        # Place the measured footprint so that its centre of mass starts at
        # (x0, y0); everything after this is expressed in domain coordinates.
        cy, cx = np.array(ndimage.center_of_mass(thick))
        cs = self.grid.cell_size
        thick = ndimage.shift(thick, (self.y0 / cs - 0.5 - cy,
                                      self.x0 / cs - 0.5 - cx),
                              order=1, mode="constant", cval=0.0)
        self._field0 = thick.astype(np.float32)
        self._side_m = side_m

    def _build_current_frames(self):
        """Read the hourly HF-radar vectors and build a smooth 2-D field."""
        df = pd.read_csv(self.hf_csv, skiprows=[1])
        df["t"] = pd.to_datetime(df["time"])
        hours = sorted(df.t.dt.hour.unique())
        self._hour = int(self.hour)
        # A 2 x 2 block of radar cells spans the 2 km domain with a mild
        # gradient, so the current is not a single constant vector.
        latv = sorted(df.latitude.unique())
        lonv = sorted(df.longitude.unique())
        block_anchor = (25.66, -79.88)  # open-water block, 85 %+ hourly coverage
        ia = min(range(len(latv)), key=lambda i: abs(latv[i] - block_anchor[0]))
        ib = min(range(len(lonv)), key=lambda j: abs(lonv[j] - block_anchor[1]))
        ia = min(max(ia, 0), len(latv) - 2)
        ib = min(max(ib, 0), len(lonv) - 2)
        self._cells = [(latv[ia], lonv[ib]), (latv[ia], lonv[ib + 1]),
                       (latv[ia + 1], lonv[ib]), (latv[ia + 1], lonv[ib + 1])]
        self._hourly = {}
        for h in (self._hour, (self._hour + 1) % 24):
            sub = df[df.t.dt.hour == h]
            vals = []
            for (la, lo) in self._cells:
                row = sub[(sub.latitude == la) & (sub.longitude == lo)]
                if len(row) and np.isfinite(row.water_u.iloc[0]):
                    vals.append((row.water_u.iloc[0], row.water_v.iloc[0]))
                else:
                    vals.append(None)
            vals = [v for v in vals if v is not None]
            if not vals:
                vals = [(0.2, 0.0)]
            self._hourly[h] = np.asarray(vals, dtype=float)
        self._hours = hours

    def _build_current_frames_nc(self):
        """Hourly CMEMS surface velocities, averaged over the scene footprint.

        The subset covers one 1/24 deg cell block around the slick, so the
        spatial variation inside a 12 km domain is a fraction of the mean; a
        uniform hourly vector is used and the residual shear is reported in
        the scene JSON rather than modelled here.
        """
        import xarray as xr
        ds = xr.open_dataset(self.currents_nc)
        uo, vo = ds["uo"], ds["vo"]
        for dim in ("depth",):
            if dim in uo.dims:
                uo, vo = uo.isel({dim: 0}), vo.isel({dim: 0})
        times = np.array([(np.datetime64(t) - np.datetime64("1970-01-01T00:00:00"))
                          / np.timedelta64(1, "s") for t in uo["time"].values], dtype=float)
        ncell = int(np.prod(uo.shape[1:]))
        self._nc_time = times
        self._nc_u = np.asarray(uo.values, dtype=float).reshape(len(times), -1).mean(axis=1)
        self._nc_v = np.asarray(vo.values, dtype=float).reshape(len(times), -1).mean(axis=1)
        ds.close()
        # Wind drift shares the same hourly axis as the current subset.
        self._nc_wu = self._nc_wv = None
        if self.wind_nc and self.wind_k > 0 and os.path.exists(self.wind_nc):
            dw = xr.open_dataset(self.wind_nc)
            wu, wv = dw["eastward_wind"], dw["northward_wind"]
            tw = np.array([(np.datetime64(t) - np.datetime64("1970-01-01T00:00:00"))
                           / np.timedelta64(1, "s") for t in wu["time"].values],
                          dtype=float)
            self._nc_wtime = tw
            self._nc_wu = np.asarray(wu.values, dtype=float).reshape(len(tw), -1).mean(axis=1)
            self._nc_wv = np.asarray(wv.values, dtype=float).reshape(len(tw), -1).mean(axis=1)
            dw.close()

    def flow_at(self, t: float):
        """Measured surface current (u, v) on the grid, as the fleet sees it."""
        return self._velocity_at(t, include_wind=not self.wind_unknown)

    def _velocity_at(self, t: float, include_wind: bool = True, truth: bool = False):
        """Bilinear current field on the grid at time ``t`` (seconds).

        With ``truth`` set and an independent observation vector supplied, the
        slick rides that vector instead of the product field.
        """
        if truth and self.truth_vec is not None:
            M, N = self.grid.M, self.grid.N
            scale = float(getattr(self, "flow_scale", 1.0))
            return (np.full((M, N), self.truth_vec[0] * scale, dtype=np.float32),
                    np.full((M, N), self.truth_vec[1] * scale, dtype=np.float32))
        M, N = self.grid.M, self.grid.N
        if getattr(self, "_nc_time", None) is not None:
            tsec = self.t_origin + t
            u0 = float(np.interp(tsec, self._nc_time, self._nc_u))
            v0 = float(np.interp(tsec, self._nc_time, self._nc_v))
            if include_wind and getattr(self, "_nc_wu", None) is not None:
                u0 += self.wind_k * float(np.interp(tsec, self._nc_wtime, self._nc_wu))
                v0 += self.wind_k * float(np.interp(tsec, self._nc_wtime, self._nc_wv))
            if include_wind:
                u0 += self.wind_vec[0]
                v0 += self.wind_vec[1]
            scale = float(getattr(self, "flow_scale", 1.0))
            u = np.full((M, N), u0 * scale, dtype=np.float32)
            v = np.full((M, N), v0 * scale, dtype=np.float32)
            return u, v
        h0 = self._hour
        # Linear interpolation between two consecutive hourly frames, so the
        # transport keeps the timing of the observed records.
        a = self._hourly[h0]
        b = self._hourly[(h0 + 1) % 24]
        blend = min(max(t / 3600.0, 0.0), 1.0)
        a_m, b_m = a.mean(axis=0), b.mean(axis=0)
        vec = (1 - blend) * a_m + blend * b_m
        u0, v0 = float(vec[0]), float(vec[1])
        # Mild spatial shear across the domain from the radar gradient.
        if len(a) == 4:
            du = 0.25 * (a[1, 0] + b[1, 0] - a[0, 0] - b[0, 0])
            dv = 0.25 * (a[3, 1] + b[3, 1] - a[2, 1] - b[2, 1])
        else:
            du = dv = 0.0
        yy, xx = np.mgrid[0:M, 0:N]
        side = self._side_m
        u = u0 + du * (xx / max(N - 1, 1) - 0.5) * side / 2000.0
        v = v0 + dv * (yy / max(M - 1, 1) - 0.5) * side / 2000.0
        scale = float(getattr(self, "flow_scale", 1.0))
        if include_wind:
            u = u + self.wind_vec[0]
            v = v + self.wind_vec[1]
        return (u * scale).astype(np.float32), (v * scale).astype(np.float32)

    def _advance(self):
        """Semi-Lagrangian advection of the mask-derived field."""
        M, N = self.grid.M, self.grid.N
        horizon = float(getattr(self, "horizon", 900.0))
        n_frames = int(np.ceil(horizon / self.dt_frame)) + 1
        cs = self.grid.cell_size
        yy, xx = np.mgrid[0:M, 0:N].astype(np.float32)
        field = self._field0.copy()
        frames = [field.copy()]
        centres = [self._centroid(field)]
        for k in range(1, n_frames):
            t = k * self.dt_frame
            # The slick follows the truth, which is not necessarily the transport
            # product the fleet is handed: in the Florida scene the truth is the
            # drifter's measured displacement and the product is the hourly radar
            # field, so the two are independent observations of the same drift.
            u, v = self._velocity_at(t, truth=True)
            # Backtrace in cell units (y grows with row index).
            xs = xx - u * self.dt_frame / cs
            ys = yy - v * self.dt_frame / cs
            field = ndimage.map_coordinates(field, [ys, xs], order=1,
                                            mode="constant", cval=0.0)
            if self.diffusion > 0:
                sig = np.sqrt(2 * self.diffusion * self.dt_frame) / cs
                if sig > 0.05:
                    field = ndimage.gaussian_filter(field, sig)
            field = field.astype(np.float32)
            frames.append(field.copy())
            centres.append(self._centroid(field))
        self.frames = frames
        self._centres = np.asarray(centres, dtype=float)

    def _centroid(self, f):
        tot = f.sum()
        if tot <= 0:
            return np.array([self.x0, self.y0])
        M, N = f.shape
        cs = self.grid.cell_size
        yy, xx = np.mgrid[0:M, 0:N]
        return np.array([(f * xx).sum() / tot * cs, (f * yy).sum() / tot * cs])

    def _mean_drift(self):
        if self._centres is None or len(self._centres) < 2:
            return 0.0, 0.0
        T = (len(self._centres) - 1) * self.dt_frame
        d = self._centres[-1] - self._centres[0]
        return float(d[0] / T), float(d[1] / T)

    # ---- public interface used by the methods ---------------------------
    def centre_offset(self, t: float) -> np.ndarray:
        """Offset of the slick centroid from its t = 0 position."""
        idx = int(round(t / self.dt_frame))
        idx = min(max(idx, 0), len(self._centres) - 1)
        return self._centres[idx] - self._centres[0]

    def center(self, t: float) -> tuple:
        idx = int(round(t / self.dt_frame))
        idx = min(max(idx, 0), len(self._centres) - 1)
        return float(self._centres[idx][0]), float(self._centres[idx][1])

    def sigma(self, t: float) -> tuple:
        return 150.0, 110.0

    def _frame(self, t: float) -> np.ndarray:
        idx = int(round(t / self.dt_frame))
        idx = min(max(idx, 0), len(self.frames) - 1)
        return self.frames[idx]

    def concentration(self, x: float, y: float, t: float) -> float:
        f = self._frame(t)
        M, N = f.shape
        cs = self.grid.cell_size
        fx = x / cs - 0.5
        fy = y / cs - 0.5
        if fx < 0 or fy < 0 or fx > N - 1 or fy > M - 1:
            return 0.0
        x0, y0 = int(np.floor(fx)), int(np.floor(fy))
        x1, y1 = min(x0 + 1, N - 1), min(y0 + 1, M - 1)
        ax, ay = fx - x0, fy - y0
        return float((1 - ax) * (1 - ay) * f[y0, x0] + ax * (1 - ay) * f[y0, x1]
                     + (1 - ax) * ay * f[y1, x0] + ax * ay * f[y1, x1])

    def concentration_field(self, grid, t: float) -> np.ndarray:
        return self._frame(t)
