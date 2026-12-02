"""Where in this box does the 2019 radar field actually resolve?

Aggregates the hourly 2 km grids to find the cells that are valid most of the
time, and compares the drifter track against that coverage so the scene box can
be chosen from evidence instead of guesswork.
"""
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HFR = os.path.join(ROOT, 'data', 'real', 'florida_2019', 'hfr')
BOX = dict(lat=(25.0, 26.6), lon=(-80.4, -79.4))


def main():
    files = sorted(glob.glob(os.path.join(HFR, '*_2km_rtv_uwls_SIO.nc')))
    acc, lat, lon, times = None, None, None, []
    for path in files:
        ds = xr.open_dataset(path)
        s = ds.sel(lat=slice(*BOX['lat']), lon=slice(*BOX['lon']))
        ok = (np.isfinite(s.u.isel(time=0).values) & np.isfinite(s.v.isel(time=0).values))
        acc = ok.astype(np.int32) if acc is None else acc + ok
        lat, lon = s.lat.values, s.lon.values
        times.append(pd.to_datetime(ds.time.values[0]))
        ds.close()
    frac = acc / len(files)

    print(f'hours {len(files)}, grid {acc.shape}')
    for lo, hi in [(0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)]:
        n = int(((frac >= lo) & (frac < hi)).sum())
        print(f'cells valid in {lo:.0%}-{hi:.0%} of hours: {n} of {frac.size}')

    good = frac >= 0.8
    if good.any():
        la, lo = np.meshgrid(lat, lon, indexing='ij')
        print(f'persistent coverage: lat {la[good].min():.2f}-{la[good].max():.2f} '
              f'lon {lo[good].min():.2f}-{lo[good].max():.2f}')
        # Largest coherent block, by latitude bands 0.1 deg wide.
        band = pd.Series(good.sum(1), index=np.round(lat, 2))
        print('rows with >=50% cells valid:',
              ', '.join(f'{k}' for k, v in band.items() if v >= 0.5 * good.shape[1]) or 'none')

    dr = pd.read_csv(os.path.join(ROOT, 'results/real_field/florida_2019/drifter_vs_hfr_hourly.csv'))
    dr['t'] = pd.to_datetime(dr.t)
    print('\ndrifter fixes in box:', len(dr))
    print('nearest radar cell, km: p10/p50/p90 = '
          f'{dr.dist_km.quantile(.1):.1f}/{dr.dist_km.median():.1f}/{dr.dist_km.quantile(.9):.1f}')
    print('hours with a cell within 3 km:', int((dr.dist_km <= 3).sum()))
    print('hours with a cell within 5 km:', int((dr.dist_km <= 5).sum()))
    sub = dr[dr.dist_km <= 5]
    if len(sub):
        err = np.hypot(sub.dx_drift - sub.u_hfr * 3600, sub.dy_drift - sub.v_hfr * 3600)
        print(f'within 5 km: n={len(sub)}, hourly error p50 {err.median():.0f} m, '
              f'drifter speed p50 {np.median(np.hypot(sub.dx_drift, sub.dy_drift)) / 3600:.2f} m/s, '
              f'radar {np.median(np.hypot(sub.u_hfr, sub.v_hfr)):.2f} m/s')


if __name__ == '__main__':
    main()
