# USV-Swarm-Adaptive-Stopping — reproducibility package

Code, configurations, mask data and archived results behind the JOES
manuscript `paper/main.pdf` (*Active Displacement Estimation of Stale
Satellite-Detected Oil Slicks Using Unmanned Surface Vehicles*) and its
supplementary material `paper/SI.pdf`.  The package runs standalone: every
number printed in the paper can be recomputed from the CSVs in `results/`
without the working tree.  The compiled PDFs ship here; the LaTeX source does
not.

`REPRODUCE.md` is the verification log (what was re-run, what matched bit for
bit, what did not). This file describes what the method is, how to run it, and
where each table comes from.

---

## 1. Method in one page

A stale satellite footprint is not discarded as "wrong" — it is read as a
**displacement prior**. The reported footprint is slid over a two-dimensional
lattice of candidate translations; each translation index is one hypothesis for
where the slick sits at task time. The swarm then resolves which hypothesis is
true by sampling, and stops when the surviving alternatives are few enough that
further sampling cannot change the deployment decision.

Four components, in the order the fleet uses them:

1. **Displacement lattice.** An $81$-node grid ($125$ m step, $500$ m half-extent
   in the controlled scenes; $75$ m step, $900$ m half-extent in the field
   scene) translates the reported footprint, one translated copy per node.
2. **Binary sampling.** Each vehicle visit to a cell returns detected / not
   detected, not a concentration. Likelihoods are $\rho = 0.9$ when the cell lies
   on a translated footprint and $\varepsilon = 0.1$ otherwise.
3. **Finite-hypothesis Bayes posterior.** Weight of node $h$ is its prior divided
   by the normaliser, multiplied by the product of the per-visit likelihood ratios.
   The acquisition criterion is expected information gain (default) or the Gini
   index of the occupancy map (`ADD_ACQ=gini|eig`); the two differ only in whether
   the advected template is thresholded before scoring.
4. **Contradiction-count stopping.** When the leader disagrees with the sampled
   cell, the count increments. The run stops when the count reaches
   $m^\* = \lceil \log(K/\eta)/\kappa \rceil$ ($\eta = 0.05$, $\kappa = 1.758$),
   giving $m^\*=5$ for $K=81$ and $6$ for $K=625$, subject to a sample floor of
   $8\times m^\*$ samples. If the budget cannot support the floor, a reserve rule
   (`RESERVE_CONF=0.3`) cuts the run short.

Figures of merit: `deployment_error` (m, distance from the final waypoint set to
the true high-concentration band), `t90` (s to 90 % of the covered band),
`distance` (m sailed), plus round and sample counts.

## 2. Scenarios and data

| Scene | Mask | Image age | Prior offset | Purpose |
|---|---|---|---|---|
| M1 | `00555` | 22 h | 0 m (fresh) / 400 m (stale) | slow drift, small offset |
| M2 | `00423` | 20 h | 150 m / 400 m | two-lobe slick |
| M3 | `00554` | 15 h | 200 m / 500 m | fast drift |
| M4 | `01224` | 16 h | 150 m / 500 m | large, elongated slick |

Masks are 256×256 binary bands in `data/real/mask_fields.npz` (72 keys);
`data/README.md` lists the source scene, age and scale of each. The field-scale
case is the Florida reanalysis scene (`data/real/florida_2019/`, 6 km, 14583-byte
`hf_scene_6km.nc` plus the annotation and hourly HFR files) with
`USV_CONFIG=usv_scale6.yaml` and a 900 m half-extent lattice.

The distinction between `fresh` and `stale` awaits only the injected offset:
`PRIOR_OFFSET` in `experiments/run_real_field.py`, with `START_AT_REPORT=1`
placing every vehicle in a square of half-width 400 m around the report.

### Raw source archive (Baidu netdisk)

This package ships only the derived crops and packed fields the runs read
(`data/real/`). The full upstream raw downloads — the 1200 annotated Sentinel-1
mask TIFFs, the PANGAEA 980773 geometry table, the MADOS verification crops,
the Florida HFR hourly `.nc` archive, and the CMEMS currents/wind files — are
mirrored on Baidu netdisk:

- Share: https://pan.baidu.com/s/1KjD7WLPml-OhT-jNY7OMSQ
- Extract code: `2567`

The raw archive is for provenance and re-cropping only; reproducing the paper
numbers does not require it. Sources and licenses are listed in
`data/README.md` and the per-directory `manifest.json` files.

## 3. Methods compared

| Label | Class | Role |
|---|---|---|
| `ADD` | `src/methods/add_slick.py:ADDOnline` | the method |
| `B1_Greedy` | `b1_greedy.py` | nearest-cell assignment, no sampling |
| `B2_Converge` | `b2_converge.py` | Hungarian assignment on the report, run to convergence |
| `B3_APF` | `b3_apf.py` | artificial potential field, replanning while moving |
| `B4_StaticK` | `b4_static_k.py` | the retired negotiation-length rule, one-shot |
| `B5_Oracle` | `b5_oracle.py` | truth-visible planning, a snapshot reference and **not** an upper bound |
| `B5p_ADD_Oracle` | `add_slick.py:ADDOracle` | oracle waypoints with the shipped sampler and stop rule |
| `T1..T4` | `b6_drift_transit.py`, `run_real_field.py` | operating alternatives: drift-model transit, banded sweep, 1-D and 2-D ADD (`MATRIX=1 SWEEP=1`) |

## 4. Layout

```
.
├── README.md, REPRODUCE.md, requirements.txt
├── config/          usv.yaml (fleet, grid, 20 s sample interval); legacy spill/prior/scenario
├── data/            mask_fields.npz, mask_fields_scale.npz, Florida scene + HFR, data/README.md
├── src/
│   ├── env/         grid.py, usv.py, real_field.py, spill.py, comm.py (legacy)
│   ├── methods/     add_slick.py, b1..b5, b5p in add_slick.py, b6_drift_transit.py, b7_sweep.py
│   ├── gp/, stopping/, reachability/, allocation/   legacy, retained because base/__init__ import them
├── experiments/
│   ├── run_real_field.py        main driver: controlled, field-scale, FL_SCENE, MATRIX/SWEEP
│   ├── run_sweep_bands.py       Fig. 2(d)
│   ├── run_shape_deformation.py §5 deformation sensitivity (imports run_scenario.build_env)
│   ├── run_scenario.py          scene builder shared by run_shape_deformation
│   ├── probe_*.py               likelihood replay, detector consistency, regime counts, separability
│   ├── theory_error_budget.py, theory_budget_derived.py, audit_acq_diag.py
│   ├── plot_panels.py, plot_belief_map.py, run_fig2_traces.py, check_paper_numbers.py
├── results/         archived CSVs and JSON, one directory per study (see §5)
└── paper/           main.pdf, SI.pdf, figures/ (three figure PDFs referenced by the main text)
```

## 5. Where each table and figure comes from

| Paper object | Files under `results/` | Driver |
|---|---|---|
| `tab:scen`, `tab:main`, `tab:cost` | `redo8/all_{fresh,stale}.csv` | `run_real_field.py 5` per regime |
| `tab:mesh` | `redo7/mesh/m250_{fresh,stale}.csv` | `ADD_MESH=250` (archived only) |
| `tab:tpl` | `redo7/tpl2_{fresh,stale}_{none,threshold,occlude}.csv` | `TEMPLATE_DEGRADE=...` |
| `tab:alt` | `real_field/alt_matrix_20261124/alt_summary.csv` (+ 8 CSVs, logs, recipe in its `README.md`) | `MATRIX=1 SWEEP=1` |
| `tab:real` | `repro_check/fc_count07_20261121.csv`, `fc_entropy_20261124.csv`, `real_field/stage1/real/{baselines,b5p_v2}/` | `SCALE_RUN=1`, `ADD_STOP_RULE` |
| `tab:budget` | `real_field/stage1/real/error_budget{,_derived}.json` | `theory_error_budget.py`, `theory_budget_derived.py` |
| `tab:detector` | printed by `probe_detector_consistency_v2.py` from `mask_fields.npz` | same |
| §5.9 count ablation | `real_field/count_filter_20261125/*.csv` (`n_contra` column) | `run_count_filter.ps1` |
| Gini vs EIG (§5.x) | `redo7/acq/{gini,eig}.csv` | `ADD_ACQ=gini|eig`; diagnosis `audit_acq_diag.py` |
| Fig. 1 | `fig2/dump/t0060..t0180.npz`, `fig2/trace_v2/` | `ADD_DUMP_DIR=...`, `run_fig2_traces.py` |
| Fig. 2(a)(b) | `fig2/grid/*.csv` (16) | `FLOW_SCALE`, `PRIOR_OFF_X` |
| Fig. 2(c) | `redo8/all_*.csv` | — |
| Fig. 2(d) | `sweep_all.csv` (+ `sweep_bands_repro_20261125/` re-run) | `run_sweep_bands.py all` |
| Fig. 3 | `redo8/all_*.csv`, `redo7/tpl2_*.csv`, `repro_check/fc_entropy_20261124.csv`, `real_field/stage1/real/` | `plot_panels.py` |
| Two-observation study | `real_field/florida_2019/fl_add_5seeds.csv`, `FL_RUN_README.md` | `FL_SCENE=1` |

## 6. Quick start

```bash
python -m pip install -r requirements.txt

# 1. numerical gate: recompute every table cell from the archived CSVs and
#    check every figure input file is present.  Without the manuscript source
#    the tex-side table-cell and prose comparisons are reported as SKIP; the
#    archive-presence and CSV-recomputation checks still run.
python experiments/check_paper_numbers.py

# 2. one controlled cell end to end (M1, fresh prior, seed 0)
VMAX=2 ADD=1 SCEN=M1 PRIOR_REGIME=fresh OUT_CSV=results/_verify/m1_s0.csv \
  python experiments/run_real_field.py 1
```

Step 1 recomputes the archived table cells and figure inputs from the CSVs.
Step 2 reproduces the archived M1 seed-0 row exactly:
`deployment_error = 40.382616 m`, `t90 = 330 s`, `distance = 2634 m`.

Archive every run: `run_real_field.py` writes `manifest_<name>.json` and
`code_snapshot_<name>.zip` beside its output CSV.

## 7. Environment switches

| Variable | Effect |
|---|---|
| `VMAX=2` | speed of every archived controlled run; the YAML default is 1.5 and reproduces nothing but the field scene |
| `ADD=1`, `METHODS=ADD,B1_Greedy,...` | run the method and the baselines in one pass |
| `PRIOR_REGIME=fresh|stale` | fixed offsets 0/150/200/150 m or 400/400/500/500 m |
| `ADD_ACQ=gini|eig` | acquisition criterion; default `gini` |
| `ADD_MESH=125|250`, `ADD_HALF=500` | lattice step and half-extent |
| `ADD_STOP_RULE=contradiction|entropy` | shipped stop rule; `entropy` is the rejected variant |
| `ADD_CONTEST_ONLY=0|1` | count only cells where a rival probe exists |
| `TEMPLATE_DEGRADE=none|threshold|occlude` | template degradation study |
| `SCALE_RUN=1`, `USV_CONFIG=usv_scale6.yaml`, `HORIZON=1800`, `S1_CASE=...` | field-scale scene |
| `FL_SCENE=1` | Florida two-observation study |
| `MATRIX=1 SWEEP=1` | operating-alternatives matrix |

All paths are relative; there is no absolute path and no network access in the
shipped code except the optional data-fetch scripts
(`fetch_hfr_usegc.py`, `fetch_drifter_fl.py`).

## 8. Provenance caveats

Recorded in full in `REPRODUCE.md` §4; the two that matter for reading the
package:

1. `results/redo8/code_snapshot_redo8.zip` is the build that produced `redo8`.
   The shipped `experiments/run_real_field.py` differs from it by +55/−6 lines
   (the `FL_SCENE` branch, `domain_m`, `crop = SCALE_CROPS.get(...)`, and the
   removed `ours_online` import); `src/methods/add_slick.py` and `src/env/usv.py`
   are identical apart from line endings. The controlled matrix still reproduces
   bit for bit from the shipped tree (REPRODUCE.md §3.1).
2. Fig. 2(d) add residual: re-running the banded sweep with the shipped tree
   reproduces all baseline rows exactly and 209/260 ADD rows exactly; the rest
   land on the neighbouring stop node. The figure plots group means, which stay
   within 10.9 m.

`results/real_field/stage1/real/real_compact6km_report_conf.csv`
comes from an earlier planner that no longer exists and is not cited by the paper.

## License

Code and archived result tables in this package are released under the MIT
License (see `LICENSE`). Source datasets retain their original licenses listed
in `data/README.md`.
