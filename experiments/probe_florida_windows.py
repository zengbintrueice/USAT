"""Pick a window for the Florida scene from the overlap of drifter and radar.

For every hour of the drifter track the nearest valid 6 km RTV cell is known
(drifter_vs_hfr_hourly.csv is the 2 km version; this recomputes against 6 km because
that grid is filled across most of the offshore patch). A window qualifies when
every hour of it has a radar cell within --radius km, so the whole mission horizon
sits inside measured water.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HFR = os.path.join(ROOT, 'data', 'real', 'florida_2019', 'hfr')
DRIFT = os.path.join(ROOT, 'data', 'real', 'florida_2019', 'drifter_hourly_20190201_08.csv')
OUT = os.path.join(ROOT, 'results', 'real_field', 'florida_2019')
BOX = dict(lat=(25.0, 26.6), lon=(-80.4, -79.4))


def km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def hourly(res='6km'):
    dr = pd.read_csv(DRIFT, skiprows=[1])
    dr['t'] = pd.to_datetime(dr.time)
    rows = []
    for i in range(len(dr) - 1):
        a, b = dr.iloc[i], dr.iloc[i + 1]
        if (b.t - a.t).total_seconds() != 3600:
            continue
        p = os.path.join(HFR, f'{a.t:%Y%m%d%H%M}_hfr_usegc_{res}_rtv_uwls_SIO.nc')
        rec = dict(t=a.t, lat=a.latitude, lon=a.longitude,
                   dx=km(a.latitude, a.longitude, a.latitude, b.longitude) * 1000
                   * np.sign(b.longitude - a.longitude),
                   dy=km(a.latitude, a.longitude, b.latitude, a.longitude) * 1000
                   * np.sign(b.latitude - a.latitude),
                   dist=np.nan)
        if os.path.exists(p):
            ds = xr.open_dataset(p).sel(lat=slice(*BOX['lat']), lon=slice(*BOX['lon']))
            u = ds.u.isel(time=0).values
            v = ds.v.isel(time=0).values
            ok = np.isfinite(u) & np.isfinite(v)
            if ok.any():
                lo, la = np.meshgrid(ds.lon.values, ds.lat.values)
                d = km(a.latitude, a.longitude, la[ok], lo[ok])
                k = int(np.argmin(d))
                rec.update(dist=float(d[k]), uh=float(u[ok][k]), vh=float(v[ok][k]))
            ds.close()
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--radius', type=float, default=3.0)
    ap.add_argument('--res', default='6km')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    h = hourly(a.res)
    h.to_csv(os.path.join(OUT, f'hourly_truth_{a.res}.csv'), index=False)
    h['err'] = np.hypot(h.dx - h.uh * 3600, h.dy - h.vh * 3600)

    inside = h.dist <= a.radius
    runs, start = [], None
    for i, ok in enumerate(inside):
        if ok and start is None:
            start = i
        if (not ok or i == len(inside) - 1) and start is not None:
            end = i if not ok else i + 1
            runs.append((start, end))
            start = None

    blocks = []
    for s, e in runs:
        n = e - s
        for length in (24, 12, 6, 3):
            if n >= length:
                for k in range(s, e - length + 1):
                    w = h.iloc[k:k + length]
                    blocks.append(dict(
                        start=str(w.t.iloc[0]), hours=length,
                        lat=float(w.lat.mean()), lon=float(w.lon.mean()),
                        dist_max=float(w.dist.max()),
                        truth_speed_p50=float(np.median(np.hypot(w.dx, w.dy)) / 3600),
                        radar_speed_p50=float(np.median(np.hypot(w.uh, w.vh))),
                        err_p50=float(w.err.median()), err_p90=float(w.err.quantile(.9)),
                        net_displacement_m=float(np.hypot(w.dx.sum(), w.dy.sum()))))
                break
    blocks.sort(key=lambda b: (-b['hours'], b['err_p50']))
    js = dict(res=a.res, radius_km=a.radius,
              hours_total=int(len(h)), hours_with_cell=int(h.dist.notna().sum()),
              hours_inside_radius=int(inside.sum()),
              dist_p50=float(h.dist.median()),
              err_p50_all=float(h.err.median()), blocks=blocks[:12])
    with open(os.path.join(OUT, 'windows.json'), 'w', encoding='utf-8') as f:
        json.dump(js, f, indent=2)
    print(f'hours {len(h)}, with a cell {h.dist.notna().sum()}, within {a.radius} km {inside.sum()}')
    print(f'nearest cell p50 {h.dist.median():.1f} km; hourly error p50 {h.err.median():.0f} m '
          f'(over all hours with a cell {h.err[h.dist.notna()].median():.0f} m)')
    for b in blocks[:6]:
        print(f'{b["hours"]:>2} h from {b["start"]}: dist max {b["dist_max"]:.1f} km, '
              f'truth {b["truth_speed_p50"]:.2f} m/s, radar {b["radar_speed_p50"]:.2f} m/s, '
              f'err p50 {b["err_p50"]:.0f} m, net {b["net_displacement_m"]:.0f} m')


if __name__ == '__main__':
    main()
