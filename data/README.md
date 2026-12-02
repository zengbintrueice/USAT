# Data

Everything the two regimes need. Nothing else is read at run time.

## Synthetic regime: four measured footprints

The mission scenes are four annotations from
`real/mask_fields.npz` (the 10 m archive of 57 annotated slicks), scaled into a
2 km, 100 x 100 domain of 20 m cells. `run_real_field.py` names them in its
`SCENARIOS` table:

| Scene | Mask key | Radar hour | Zoom | Footprint diameter |
|---|---|---|---|---|
| M1 | `00555` | 22 | 0.55 | 620 m |
| M2 | `00423` | 20 | 0.55 | 560 m |
| M3 | `00554` | 15 | 0.55 | 480 m |
| M4 | `01224` | 16 | 0.50 | 410 m |

Advection over the mission is taken from the measured surface current, not from
a synthetic field: `real/hf_hourly_florida_20261015.csv` is the hourly HF-radar
product for the Florida Strait block, and each scene uses the radar hour above.

`real/mask_fields_scale.npz` is a different artifact: four 400 x 400 crops at
20 m (an 8 km window, decimated by two from the 10 m source, keys `00011`,
`00493`, `00260`, `00630`). It is read only by
`experiments/theory_error_budget.py`, i.e. by Table 8, and by the domain-size
check that the paper does not report. Note that Table 2 and Table 8 enumerate
different footprints under the same labels M1--M4; the scene keys in the table
above are the ones the mission results come from.

## Field regime: one measured slick under a measured current

`real/s1_real/ow-0447-01-001152_mask400.npy` is a 300 x 300 crop at 20 m,
1 098 oil cells, 0.44 km^2, 2.2 x 1.7 km extent, cut at 20 m from the GRD
product `S1B_IW_GRDH_1SDV_20190623T035134_...`, acquisition 2019-06-23
03:50 UTC, eastern Mediterranean. `_scene.json` carries the product id, the
geolocation centre (31.7936 N, 32.7569 E), the detector threshold
(2 dB below the local median) and the annotation file name.

Transport is the CMEMS Mediterranean hourly current over the acquisition day
(`currents/cmems_mod_med_phy-cur_my_4.2km_*.nc`); the mission starts 60 min
after the pass, so the displacement to be recovered is the integral of the
measured current over that age. The wind files in `wind/` are only opened when
`S1_WIND=1`; the shipped experiments leave them off.

`ow-0775-01-001824_mask400.npy` (600 x 600) is not a mission scene. It is
loaded only by `experiments/theory_error_budget.py`, which reports the
Cramer-Rao bound for a second, larger slick next to the first in Table 8.

## Provenance

- Sentinel-1 GRD masks: Zenodo archive of annotated oil spills (record
  8346860), products distributed through the AWS open Sentinel-1 mirror.
- Florida Strait currents: HF-radar hourly surface currents, one CSV of
  eastward/northward components on a regular grid.
- Mediterranean currents and wind: Copernicus Marine Service (CMEMS)
  `med_phy-cur` reanalysis and the global wind L4 product.

Values are as shipped; the crops are fixed artifacts, so a rerun reproduces
the paper's scenes exactly rather than approximately.
