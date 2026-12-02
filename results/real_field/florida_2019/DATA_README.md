# Florida Straits scene, February 2019

Purpose: a second field scene where the transport is observed twice, by two
instruments that share no processing chain — a Lagrangian drifter (truth) and the
Eulerian HF-radar grid (the product the fleet is handed).

## Availability, checked 2026-11-25

The CoastWatch ERDDAP dataset `ucsdHfrE2` that `data/real/README.md` cites is not
reachable from either machine used here: `coastwatch.pfeg.noaa.gov` no longer
accepts connections, and the cloud proxy address is on that ERDDAP's request
blacklist. The same product is, however, archived at NCEI:

    https://www.ncei.noaa.gov/data/oceans/ioos/hfradar/rtv/2019/YYYYMM/USEGC/

with 24 hourly files per day for the whole of 2019, at 1 km, 2 km and 6 km, from
two providers (`NDBC`, `SIO`). The `SIO` files carry `naming_authority
edu.ucsd.cordc` and combine radials with unweighted least squares, i.e. they are
the `ucsdHfrE2` product under its archival name. **2019 hourly coverage is
complete.** The two providers agree to within 3 cells over the box examined here,
so the scene uses `SIO` throughout.

Drifter positions: `https://osmc.noaa.gov/erddap/tabledap/drifter_hourly_qc`
(hourly) and `drifter_6hour_qc` (6-hourly), both from the Global Drifter Program.

## What is here

| file | what |
|---|---|
| `drifter_hourly_20190201_08.csv` | the one track inside the box on 1-8 Feb, 169 hourly fixes, drogue lost 2019-02-08 |
| `hfr/*_hfr_usegc_{2,6}km_rtv_uwls_SIO.nc` | 192 hours × 2 grids, 2019-02-01T00 to 2019-02-08T23 |
| `manifest.json` | per-file sha256, resolution and provider, plus the source URLs |

Box queried for the drifter census: 25.0-26.6 N, 80.4-79.4 W, calendar 2019.

Filtered download and the coverage screen:

    python experiments/fetch_hfr_usegc.py 2019-02-01T00:00 2019-02-08T23:00 SIO 2km
    python experiments/fetch_hfr_usegc.py 2019-02-01T00:00 2019-02-08T23:00 SIO 6km
    python experiments/probe_florida_windows.py --res 6km --radius 3

## Census of drifter traffic in the box for 2019

14 tracks, 77 six-hour fixes, spread over nine clusters (2-8 Feb, 18-19 Jan, 5-6
Apr, 16-17 Apr, 30 Apr, 25-27 May, 1 Jun, 24-25 Aug). No single week holds
more than one track, so the scene is built on the longest one:
`300234065949910`, 2-8 Feb, mean position 25.92 N 80.04 W.

## Radar coverage and what the two instruments say to each other

Fraction of box cells with a valid vector in at least 80% of the hours: 12% at
2 km, 35% at 6 km. The persistent patch is offshore, 25.78-26.34 N, 80.09-79.65 W.
The 6 km grid fills the whole track, so every drifter hour has a cell within reach
(nearest-cell median 4.9 km, 61 hours inside 3 km).

Vector difference between the drifter's one-hour displacement and the radar
velocity at its nearest cell, over the best windows:

| grid | window | nearest cell | drifter speed | radar speed | hourly difference p50 | net drift |
|---|---|---|---|---|---|---|
| 2 km | 24 h from 05 Feb 03:00 | max 1.1 km | 0.29 m/s | 0.36 m/s | 1.04 km | 27.2 km |
| 6 km | 12 h from 05 Feb 04:00 | max 2.9 km | 0.27 m/s | 0.33 m/s | 0.52 km | 11.4 km |

Read this as the scene's honest error budget: the radar product and the drifter
truth differ by about 0.3 m/s in the mean flow here — the drifter is drogued to
about 15 m, the radar measures the top half metre, and the Florida Current edge
shears between them. That difference is the point of the scene: it is a
measurement of product skill against an independent instrument, not a
self-consistent pair like the Mediterranean case.

## Sentinel-1 passes over the same box

| product | acquisition (UTC) |
|---|---|
| `S1A_IW_GRDH_1SDV_20190203T231932_...` | 2019-02-03T23:19 |
| `S1A_IW_GRDH_1SDV_20190206T110948_...` | 2019-02-06T11:09 |

Both are in the AWS open mirror (`sentinel-s1-l1c.s3.amazonaws.com`), annotation
fetch confirmed (HTTP 200). Product discovery was done through the Copernicus
Data Space OData catalogue; nothing here needed an account.

## Still open

- Choose the pass, cut the 6-8 km window and run the detection
  (`prepare_mask_s1.py`) to get the footprint the fleet searches for.
- Wire the scene into `run_real_field.py` as a fifth scenario, with the drifter
  displacement as the truth and the hourly radar field as the product.
