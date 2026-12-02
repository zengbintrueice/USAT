# Alternatives matrix (Table 6 of the manuscript)

Regenerated on 2026-11-24 because the numbers previously printed in Table 6
could not be traced to any archived run and could not be reproduced from the
shipped build.

## Recipe (as run)

| Setting | Value |
|---|---|
| Entry point | `experiments/run_real_field.py` |
| Env | `MATRIX=1 SWEEP=1` |
| Methods | `T1_DriftTransit` (open loop), `T4_Sweep`, `T2_ADD1D`, `T3_ADD2D` |
| Masks | `SCEN=M1..M4` (`SCENARIOS` in `run_real_field.py`) |
| Prior | `PRIOR_REGIME=fresh`, fixed offsets 0/150/200/150 m |
| Offset placement | `OFFSET_ALONG_CURRENT=0` (report sits upstream by the injected offset) |
| Lattice | default build: 125 m step, half-extent 500 m, 81 nodes |
| Horizon | 900 s |
| Seeds | `SEED0=0`, 3 seeds per cell |
| Wind rows | `WIND_MAG=8`, `WIND_ANGLE_DEG=50`, coefficient `U[0.02, 0.04]` per seed |
| Wind visibility | `wind_unknown=True` (truth advected with current+wind, fleet product current only) |

## Files

- `alt_<mask>_<calm|wind>.csv` - one row per (method, seed); columns as written by
  `run_real_field.py` (`deployment_error`, `n_samples`, `t90`, `e_delta`, ...).
- `alt_summary.csv` - per (scene, wind, method) medians used in the table.
- `log_<mask>_<calm|wind>.txt` - stdout of each run.
- `rejected_along_current/` - the discarded variant (see below), kept for audit.

## The discarded variant

An earlier variant was also run with offsets injected along the total transport
over a 30 min image age (`OFFSET_ALONG_CURRENT=1 DRIFT_AGE_MIN=30`). That produces
displacements of 344-1567 m, outside the 500 m half-extent of the 81-node lattice,
so the 2-D lattice cannot represent the truth and the comparison is not
like-for-like with the main study. Its raw CSVs, summary and logs are in
`rejected_along_current/`; the printed table uses the fixed-offset recipe above,
which keeps every truth inside the hypothesis set.
