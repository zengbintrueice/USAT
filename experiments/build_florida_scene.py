"""Turn the hourly HF-radar netCDF files into the small transport table the
simulator reads, and record what the drifter says the water actually did.

The simulator takes one uniform hourly vector per scene (the same treatment the
Mediterranean scene gives its CMEMS subset), so this averages the 3 x 3 radar cells
around the scene centre and writes a compact netCDF with uo/vo on that block. The
drifter's own one-hour displacement over the mission age is written beside it as
the truth the fleet has to recover.
"""
import glob
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, 'data', 'real', 'florida_2019')
HFR = os.path.join(BASE, 'hfr')
OUT = os.path.join(ROOT, 'results', 'real_field', 'florida_2019')

# Scene anchor: the drifter fix at the Sentinel-1 acquisition hour.
SCENE = dict(tag='s1_20190206',
             product='S1A_IW_GRDH_1SDV_20190206T110948_20190206T111017_025808_02DED8_2C35',
             acquisition_utc='2019-02-06T11:09:48',
             mission_start_utc='2019-02-06T12:00:00',  # 51 min after the pass
             centre=(26.447, -79.981),
             age_min=51.0,
             res='6km')


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(HFR, f'*_{SCENE["res"]}_rtv_uwls_SIO.nc')))
    if not files:
        raise SystemExit('no HFR files for the chosen resolution')

    lat0, lon0 = SCENE['centre']
    times, frames = [], []
    for path in files:
        ds = xr.open_dataset(path)
        s = ds.sel(lat=slice(lat0 - 0.06, lat0 + 0.06), lon=slice(lon0 - 0.06, lon0 + 0.06))
        u = s.u.isel(time=0).values
        v = s.v.isel(time=0).values
        ok = np.isfinite(u) & np.isfinite(v)
        if ok.sum() >= 1:
            frames.append((u[ok].mean(), v[ok].mean(), int(ok.sum())))
            times.append(pd.Timestamp(ds.time.values[0]))
        ds.close()
    times = np.array([pd.Timestamp(t).tz_localize('UTC').timestamp()
                      if pd.Timestamp(t).tz is None else pd.Timestamp(t).timestamp()
                      for t in times], dtype=float)

    lat = np.array([lat0])
    lon = np.array([lon0])
    uo = np.array([f[0] for f in frames], dtype=float)[:, None, None]
    vo = np.array([f[1] for f in frames], dtype=float)[:, None, None]
    ds_out = xr.Dataset({'uo': (('time', 'lat', 'lon'), uo),
                         'vo': (('time', 'lat', 'lon'), vo)},
                        coords={'time': ('time', times), 'lat': lat, 'lon': lon})
    ds_out['uo'].attrs.update(units='m s-1', long_name='surface eastward sea water velocity')
    ds_out['vo'].attrs.update(units='m s-1', long_name='surface northward sea water velocity')
    ds_out['time'].attrs.update(units='seconds since 1970-01-01T00:00:00Z')
    ds_out.attrs.update(source='NCEI USEGC 2/6 km RTV UWLS (' + SCENE['res'] + ', SIO)',
                        block='mean of valid cells within 0.06 deg of the scene centre',
                        scene=SCENE['tag'])
    nc = os.path.join(BASE, f'hf_scene_{SCENE["res"]}.nc')
    ds_out.to_netcdf(nc)

    # The drift the fleet must recover, from the drifter's own positions.
    dr = pd.read_csv(os.path.join(BASE, 'drifter_hourly_20190201_08.csv'), skiprows=[1])
    dr['t'] = pd.to_datetime(dr['time'])
    t0 = pd.Timestamp(SCENE['mission_start_utc'], tz='UTC')
    a = dr[dr.t == t0]
    b = dr[dr.t == t0 + pd.Timedelta(hours=1)]
    if len(a) and len(b):
        a0 = a.iloc[0]
        b0 = b.iloc[0]
        ma = np.cos(np.radians(a0.latitude))
        dx = 111320.0 * ma * (b0.longitude - a0.longitude)
        dy = 111320.0 * (b0.latitude - a0.latitude)
        truth = dict(u=float(dx / 3600), v=float(dy / 3600), displacement_m=float(np.hypot(dx, dy)),
                     heading_deg=float(np.degrees(np.atan2(dx, dy)) % 360))
    else:
        truth = None

    idx = int(np.argmin(np.abs(times - t0.timestamp())))
    radar = dict(u=float(uo[idx, 0, 0]), v=float(vo[idx, 0, 0]))

    # Drift over the image age, from the drifter: this is the displacement the
    # fleet has to recover, and its negative is where the reported footprint
    # sits relative to the truth at mission start.
    t_acq = pd.Timestamp(SCENE['acquisition_utc'], tz='UTC')
    age_drift = (0.0, 0.0)
    if truth is not None:
        h0 = dr[dr.t == t_acq.floor('h')].iloc[0]
        h1 = dr[dr.t == t_acq.floor('h') + pd.Timedelta(hours=1)].iloc[0]
        frac = (t_acq - t_acq.floor('h')).total_seconds() / 3600.0
        lat_acq = h0.latitude + (h1.latitude - h0.latitude) * frac
        lon_acq = h0.longitude + (h1.longitude - h0.longitude) * frac
        ma = np.cos(np.radians(lat_acq))
        age_s = (t0 - t_acq).total_seconds()
        # Linear along the drifter's own track between the acquisition minute and
        # mission start.
        vx = 111320.0 * ma * (a0.longitude - lon_acq) / age_s
        vy = 111320.0 * (a0.latitude - lat_acq) / age_s
        age_drift = (vx * age_s, vy * age_s)
    offset = (-age_drift[0], -age_drift[1])

    summ = dict(scene=SCENE, hours_in_table=len(times),
                hours_with_a_block=int(len(times)),
                cells_per_hour_median=float(np.median([f_[2] for f_ in frames])),
                radar_at_mission_start=radar, drifter_truth_hour=truth,
                drift_over_age_m=[float(age_drift[0]), float(age_drift[1])],
                prior_offset_m=[float(offset[0]), float(offset[1])],
                diff_m_per_h=None if truth is None else
                float(np.hypot((truth['u'] - radar['u']) * 3600, (truth['v'] - radar['v']) * 3600)))
    with open(os.path.join(OUT, 'scene_spec.json'), 'w', encoding='utf-8') as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2))
    print('wrote', nc)


if __name__ == '__main__':
    main()
