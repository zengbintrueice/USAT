# Florida Straits scene (F5) — contents, provenance, results

Purpose: make the transport in a real field scene **observed twice by independent
instruments**. The fleet is handed the hourly HF-radar surface current as its
*product*; the slick itself is advected by the *drifter's* own measured
displacement as the *truth*. Radar (Eulerian) and drifter (Lagrangian) are
separate systems, so agreement is a check, not a tautology.

## Scene constants (see `scene_spec.json`)

| quantity | value |
|---|---|
| centre | 26.447 N, -79.981 E |
| Sentinel-1 pass | `S1A_IW_GRDH_1SDV_20190206T110948_..._2C35`, 2019-02-06T11:09:48Z |
| mission start | 2019-02-06T12:00:00Z (age 51 min) |
| drifter id | `300234065949910` (mid-Feb, drogue lost 2019-02-08) |
| product velocity (6 km radar at the site) | u = +0.085, v = +0.545 m/s; 0.552 m/s on 8.9 deg |
| truth velocity (drifter, 12:00-13:00Z) | u = -0.045, v = +0.352 m/s; 0.354 m/s on 352.7 deg, 1275.8 m/h |
| product-truth disagreement | 0.233 m/s = 838 m/h, 16.1 deg in direction |
| drift over the 51 min age (truth) | (-168.4, +1180.1) m |
| prior offset (reported minus truth) | (+168.4, -1180.1) m, 1192 m |
| domain | 150 x 150 cells at 20 m = 3 km (the age offset does not fit 2 km) |
| lattice | 125 m out to +-1250 m, 441 nodes (pinned in the scene config) |
| horizon | 1800 s, 5 boats at 1.5 m/s, five seeds |

## Where the data came from

* Radar: NCEI mirror of the UCSD/USEGC RTV UWLS product, 1 km/2 km/6 km, SIO provider,
  `https://www.ncei.noaa.gov/data/oceans/ioos/hfradar/rtv/2019/201902/USEGC/`.
  192 six-km files for 2019-02-01T00 .. 02-08T23, fetched by `experiments/fetch_hfr_usegc.py`,
  sha256 in `manifest.json` (384 files total with the 2 km set). The original
  `coastwatch.pfeg.noaa.gov` ERDDAP host is unreachable and blacklists this egress IP.
* Drifter: NOAA `drifter_hourly_qc`, hourly positions 2019-02-01 .. 02-08 in the box
  (25.0-26.6 N, -80.4..-79.4 E); 14 IDs / 77 six-hour records exist for all of 2019.
* Mask: the `00555` footprint from `data/real/mask_fields.npz` at zoom 1.0. No Feb-2019
  Sentinel-1 swath in the box overlaps the drifter track at the acquisition minute
  (`annotation/*.xml` bboxes: 25.31-27.48/-79.63..-76.78 and 23.80-25.73/-79.92..-77.15
  for the 06 Feb passes), so a fresh dark-patch cut is not available for this site;
  the *new* ingredient of this scene is the doubly observed transport, not the mask.

## Files

* `hf_scene_6km.nc` — hourly uniform uo/vo at the site (191 valid hours), built by
  `experiments/build_florida_scene.py` (mean of valid cells within 0.06 deg).
* `scene_spec.json` — all constants above, machine readable.
* `fl_add_5seeds.csv` — canonical run: 7 methods x 5 seeds, lattice 125 m to +-1250 m.
* `archive/fl_add_5seeds_lattice500.csv` — same code with the controlled-scene lattice
  (+-500 m), where the 1192 m offset is outside the hypothesis set: ADD 460.4 +- 207.8.
* `archive/fl_lattice1250_5seeds_envrun.csv` — the first wide-lattice run (env override);
  reproduced bit-for-bit by the canonical run.
* `archive/fl_add_5seeds_with_ours.csv` — the run before `Ours_Online` was retired.
* `smoke_1seed.csv` — the single-seed smoke run (predates the retirement).
* `windows.json`, `hourly_truth_6km.csv`, `drifter_vs_hfr_hourly.csv`,
  `hfr_coverage_hourly.csv`, `probe_summary.json`, `DATA_README.md` — coverage and
  window screening behind the choice of this hour.
* `code_snapshot_florida_2019.zip`, `manifest_florida_2019.json` — code and file hashes.

## Results (5 seeds, median / mean +- sd, metres unless noted)

| method | median | mean | worst | t90 med (s) | distance med (m) | rounds med |
|---|---|---|---|---|---|---|
| ADD | 204.4 | 241.0 +- 79.9 | 370.8 | 1320 | 9409.5 | 8 |
| B5p_ADD_Oracle | 431.5 | 432.4 +- 14.6 | 447.6 | 1560 | 10575.0 | 0 |
| B5_Oracle | 475.0 | 469.8 +- 17.8 | 492.1 | 942 | 5742.0 | 4 |
| B1_Greedy | 1432.7 | 1414.5 +- 28.2 | 1438.2 | 269 | 1282.5 | 0 |
| B2_Converge | 1414.6 | 1403.0 +- 28.7 | 1432.1 | 278 | 1263.0 | 1 |
| B3_APF | 1704.2 | 1659.5 +- 187.1 | 1888.1 | 1800 | 13500.0 | 0 |
| B4_StaticK | 1433.7 | 1415.1 +- 28.9 | 1438.3 | 278 | 1279.5 | 6 |

Reading: with the offset inside the lattice ADD removes 80 % of the 1192 m age
offset (median 204 m, 5 of 5 seeds inside 371 m); the baselines sit at the offset
itself (1403-1433 m); the two oracles hold one displacement estimate and sail a
straight line, so each pays the ~419 m the product is wrong by over the window and
lands at 432-475 m. That the oracles sit above ADD is the expected consequence of
their stopping early, not a claim about upper bounds.

`Ours_Online` was dropped from this scene and from all runners: it never appeared
in the paper, and on the field scenes it never converges. The earlier run that still
contains it is kept for the record in `archive/fl_add_5seeds_with_ours.csv`.

Reproduce: `SCALE_RUN=1 FL_SCENE=1 SCEN=FL ADD=1 OUT_CSV=... python experiments/run_real_field.py 5`
(the lattice and the 3 km domain are pinned in the `FL` scene config, so no
environment override is needed).
