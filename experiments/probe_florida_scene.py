"""Screen the Florida scene: can the 2019 HF-radar field and the drifter track
support an independent-transport case?

Reads the hourly 2 km RTV files downloaded by fetch_hfr_usegc.py and the hourly
GDP positions, then walks the drifter track hour by hour and asks, at each hour,
how close the nearest valid radar cell is and what the radar says the water is
doing there. The displacement the drifter actually made over that hour is the
truth this scene would carry; the radar value is what the fleet would be handed.
"""
import glob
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
EARTH = 6371.0  # km


def km(lat1, lon1, lat2, lon2):
    """Great-circle distance for the small separations here."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH * np.arcsin(np.sqrt(a))


def load_drifter():
    d = pd.read_csv(DRIFT, skiprows=[1])
    d['t'] = pd.to_datetime(d.time)
    d = d.sort_values('t').reset_index(drop=True)
    # One-hour displacement in metres, from the consecutive fixes.
    lat1 = d.latitude.values[:-1]
    lat2 = d.latitude.values[1:]
    lon1 = d.longitude.values[:-1]
    lon2 = d.longitude.values[1:]
    d['dt_min'] = d.t.diff().dt.total_seconds().values / 60.0
    d['dx_m'] = np.nan
    d['dy_m'] = np.nan
    d.loc[d.index[1:], 'dx_m'] = km(lat1, lon1, lat1, lon2) * 1000 * np.sign(lon2 - lon1)
    d.loc[d.index[1:], 'dy_m'] = km(lat1, lon1, lat2, lon1) * 1000 * np.sign(lat2 - lat1)
    return d


def hfr_hour(path):
    ds = xr.open_dataset(path)
    t = pd.to_datetime(ds.time.values[0])
    return t, ds


def main():
    os.makedirs(OUT, exist_ok=True)
    dr = load_drifter()
    files = sorted(glob.glob(os.path.join(HFR, '*_2km_rtv_uwls_SIO.nc')))
    if not files:
        raise SystemExit('no HFR files; run fetch_hfr_usegc.py first')
    print(f'{len(files)} HFR hours, {len(dr)} drifter fixes')

    rows = []
    for path in files:
        t, ds = hfr_hour(path)
        s = ds.sel(lat=slice(*BOX['lat']), lon=slice(*BOX['lon']))
        u = s.u.isel(time=0).values
        v = s.v.isel(time=0).values
        ok = np.isfinite(u) & np.isfinite(v)
        lat = s.lat.values
        lon = s.lon.values
        rows.append(dict(time=t, valid=int(ok.sum()), frac=float(ok.mean()),
                         speed_p50=float(np.median(np.hypot(u[ok], v[ok]))) if ok.any() else np.nan))
        ds.close()
    cov = pd.DataFrame(rows)
    cov.to_csv(os.path.join(OUT, 'hfr_coverage_hourly.csv'), index=False)
    print('box valid fraction: p5/p50/p95 = '
          f'{cov.frac.quantile(0.05):.2f}/{cov.frac.median():.2f}/{cov.frac.quantile(0.95):.2f}')

    # Walk the drifter and sample the radar at each fix.
    near = []
    for i in range(len(dr) - 1):
        a, b = dr.iloc[i], dr.iloc[i + 1]
        if not (BOX['lat'][0] <= a.latitude <= BOX['lat'][1]
                and BOX['lon'][0] <= a.longitude <= BOX['lon'][1]):
            continue
        path = os.path.join(HFR, f'{a.t:%Y%m%d%H%M}_hfr_usegc_2km_rtv_uwls_SIO.nc')
        rec = dict(t=a.t, lat=a.latitude, lon=a.longitude,
                   dx_drift=a.dx_m, dy_drift=a.dy_m, dt_min=a.dt_min)
        if os.path.exists(path):
            ds = xr.open_dataset(path)
            s = ds.sel(lat=slice(*BOX['lat']), lon=slice(*BOX['lon']))
            u = s.u.isel(time=0).values
            v = s.v.isel(time=0).values
            ok = np.isfinite(u) & np.isfinite(v)
            if ok.any():
                lo, la = np.meshgrid(s.lon.values, s.lat.values)
                dist = km(a.latitude, a.longitude, la[ok], lo[ok])
                k = int(np.argmin(dist))
                rec['dist_km'] = float(dist[k])
                rec['u_hfr'] = float(u[ok][k])
                rec['v_hfr'] = float(v[ok][k])
                rec['radials'] = float(s.number_of_radials.isel(time=0).values[ok][k])
            ds.close()
        near.append(rec)
    nn = pd.DataFrame(near)
    nn.to_csv(os.path.join(OUT, 'drifter_vs_hfr_hourly.csv'), index=False)

    have = nn.dropna(subset=['u_hfr'])
    have = have[have.dt_min == 60]
    dx_h = have.u_hfr * 3600.0
    dy_h = have.v_hfr * 3600.0
    err = np.hypot(have.dx_drift - dx_h, have.dy_drift - dy_h)
    spd_drift = np.hypot(have.dx_drift, have.dy_drift) / 3600.0
    spd_hfr = np.hypot(dx_h, dy_h) / 3600.0
    summary = dict(
        hours_in_box=len(nn), hours_with_radar=int(len(have)),
        nearest_cell_km_p50=float(have.dist_km.median()),
        nearest_cell_km_max=float(have.dist_km.max()),
        drifter_speed_p50=float(np.median(spd_drift)),
        hfr_speed_p50=float(np.median(spd_hfr)),
        hourly_error_m_p50=float(np.median(err)),
        hourly_error_m_p90=float(np.percentile(err, 90)),
        hourly_error_m_max=float(err.max()),
        mean_error_m=float(err.mean()),
        vector_bias_m_per_h=[float((have.dx_drift - dx_h).mean()),
                             float((have.dy_drift - dy_h).mean())],
        radials_p50=float(have.radials.median()))
    with open(os.path.join(OUT, 'probe_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    for k, v in summary.items():
        print(f'{k}: {v}')


if __name__ == '__main__':
    main()
