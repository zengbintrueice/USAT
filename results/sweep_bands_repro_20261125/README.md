# Fig. 2(d) banded sweeps — reproduction of the archived table (2026-11-25)

Rebuild of `results/sweep_all.csv` (the file behind panel (d) of
`fig_p1_landscape.pdf`) with the current tree, in its own directory. Nothing
else was overwritten.

## How it was produced

```
SWEEP_REGIME=stale
TMP_SWEEP=results/sweep_bands_repro_20261125/cells
OUT_SWEEP=results/sweep_bands_repro_20261125/sweep_all.csv
python experiments/run_sweep_bands.py all
```

Started detached with `run_sweep_bands_detached.ps1` (a sweep attached to a tool
session gets killed halfway). Total wall clock 7 min 33 s, exit 0, 780 rows.

Structure (this is what the archived file actually contains):

| panel | axis | masks | seeds | methods | rows |
|---|---|---|---|---|---|
| flow | current scale 0.50–2.00 (6) | M1–M4 | 0–4 | ADD, B1_Greedy, B3_APF | 360 |
| offset | prior offset 0–450 m, 75 m steps (7) | M1–M4 | 0–4 | ADD, B1_Greedy, B5_Oracle | 420 |

In the flow panel the prior offset is **not** a free axis: it comes from the
mask (M1, M2 → 400 m; M3, M4 → 500 m), exactly as the archived file has it.

Two settings decide whether any of this reproduces:

- `PRIOR_REGIME=stale` (prior sigma 0.90). The archived table was built with it.
  With `fresh` (0.10) the satellite footprint is entered as a near-exact virtual
  observation, the GP posterior collapses onto it, and every method that steers
  on the posterior (B3 above all, ADD at the stop boundary) moves.
- `VMAX=2`.

## Comparison with `results/sweep_all.csv`

Rows are matched on (panel, method, scenario, seed, prior_offset_x, flow_scale);
780/780 matched. "Fully identical" means all eight numeric columns agree to 1e-6.

| panel | method | rows | fully identical |
|---|---|---|---|
| flow | B1_Greedy | 120 | 120 |
| flow | B3_APF | 120 | 120 |
| offset | B1_Greedy | 140 | 140 |
| offset | B5_Oracle | 140 | 140 |
| flow | ADD | 120 | 103 |
| offset | ADD | 140 | 106 |

Every baseline reproduces bit for bit. The 51 residual ADD rows are stopping
decisions taken at different nodes (39 of them change `t90`, mean 40 s, max 188 s;
mean absolute `deployment_error` difference on those rows 23.5 m). This is the
same class of residual as `results/redo8` and `results/real_field/probe_1124`:
the ADD code path changed after 2026-11-13 and the old build is not recoverable.

What matters for the figure is the plotted quantity, the group mean of
`deployment_error`, which is what `plot_panels.py` draws:

| panel | x | ADD archive → repro | B1 | B3 / B5 |
|---|---|---|---|---|
| flow | 0.50 | 55.8 → 56.4 | 486.9 (same) | 441.1 (same) |
| flow | 0.75 | 68.8 → 69.0 | 500.0 (same) | 530.1 (same) |
| flow | 1.00 | 70.1 → 69.5 | 513.0 (same) | 656.6 (same) |
| flow | 1.25 | 74.9 → 74.5 | 531.3 (same) | 732.1 (same) |
| flow | 1.50 | 99.6 → 106.9 | 544.1 (same) | 788.4 (same) |
| flow | 2.00 | 134.8 → 134.0 | 581.4 (same) | 1001.3 (same) |
| offset | 0 | 46.9 → 46.8 | 229.8 (same) | 140.1 (same) |
| offset | 75 | 69.0 → 58.1 | 244.2 (same) | 146.2 (same) |
| offset | 150 | 55.9 → 55.3 | 279.7 (same) | 156.5 (same) |
| offset | 225 | 77.3 → 79.0 | 329.8 (same) | 168.5 (same) |
| offset | 300 | 96.9 → 94.2 | 384.8 (same) | 184.6 (same) |
| offset | 375 | 54.2 → 54.2 | 450.5 (same) | 197.8 (same) |
| offset | 450 | 109.4 → 104.9 | 519.3 (same) | 213.3 (same) |

So the panel is reproducible as a picture: three of four series are identical
point by point, and the ADD series moves by at most 10.9 m (offset 75 m) without
changing shape. Every value quoted in the text (offset 0, 300, 375, 450; flow
0.5, 1.5, 2.0) stays within 7.7 m, and the flow curve still rises gently to 1.5
and steeply at 2.0.

## Provenance

- `cells/` — one CSV per driver call (19 files), plus `manifest_cells.json`
  (code hash, config, data hashes) and `code_snapshot_cells.zip`.
- `run.log` — driver exit status.
- `probe/` — the single-cell tests that identified
  `PRIOR_REGIME` as the cause (archive row reproduced to the last digit with
  `stale`: 540.382291 m vs 459.029 m with `fresh`).

## Superseded

An earlier 2026-11-24 re-run used `PRIOR_REGIME=fresh` and M1/M2 for both
offset levels; it does not correspond to the archived table and must not be
cited. That batch was removed from this package.
