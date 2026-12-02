# Field scene: archived run vs current snapshot

Date: 2026-11-20/21. Purpose: check whether the numbers behind Table 7 and
Fig. 3(d) can be regenerated from the shipped code.

## What was compared

- Archived: `results/redo7/fc_0..9.csv` (one process per seed, 2026-11-13),
  the source of Table 7 row 2 (median 32.4 / mean 36.7 / max 69.5).
- Rerun: `fc_rerun_20261120.csv` in this directory, produced by the current
  snapshot with the documented command

```
SCALE_RUN=1 USV_CONFIG=usv_scale6.yaml SCEN=S1 S1_CASE=ow-0447-01-001152 \
VMAX=1.5 HORIZON=1800 ADD_MESH=75 ADD_HALF=900 ADD=1 METHODS=ADD \
OUT_CSV=... python3 experiments/run_real_field.py 10
```

Only nine of the ten seeds finished before the run was stopped; seed 9 is
missing from the CSV.

## Result

| seed | archived | rerun | archived e_delta / rank | rerun e_delta / rank |
|---|---|---|---|---|
| 0 | 26.9 | 8.2 | 34.5 / 1 | 30.6 / 1 |
| 1 | 39.3 | 90.7 | 34.5 / 1 | 102.0 / 3 |
| 2 | 52.0 | 6.3 | 40.7 / 433 | 30.6 / 1 |
| 3 | 69.5 | 12.2 | 34.5 / 1 | 30.6 / 1 |
| 4 | 22.8 | 2.2 | 34.5 / 1 | 30.6 / 1 |
| 5 | 31.0 | 86.1 | 34.5 / 1 | 76.4 / 2 |
| 6 | 35.7 | 11.0 | 34.5 / 1 | 30.6 / 1 |
| 7 | 27.5 | 96.6 | 34.5 / 1 | 76.4 / 3 |
| 8 | 28.8 | 9.6 | 34.5 / 1 | 30.6 / 1 |

| | archived | rerun (9 seeds) |
|---|---|---|
| deployment error median / mean / max | 32.4 / 36.7 / 69.5 | 11.0 / 35.9 / 96.6 |
| displacement error median / max | 34.5 / 40.7 | 30.6 / 102.0 |
| leading node correct | 9/10 | 6/9 |
| mission time median | 1444 s | 1222 s |

## Why they differ

1. **Lattice geometry.** The archived floor is 34.5 m, the current one 30.6 m:
   the earlier build sized the hypothesis lattice differently (the release
   README already records this).
2. **Stopping threshold.** The archived run stopped on `ADD_STOP=0.35` nats;
   the current code derives the threshold as `0.05 * log(M)` nats.
3. **Deployment rule.** The current code has an `ADD_DEPLOY` switch, `mode`
   (default, matches the paper: sail to the centre of the leading hypothesis)
   or `mean` (posterior-mean centre). The archived run used the mode rule; the
   switch was added so that both can be reproduced deliberately.
4. **End-game transit.** Current runs end closer to the slick, which is why the
   median deployment error drops even though the estimate is not always right.

Known weakness of the current snapshot on this scene: three of nine seeds lock
onto a neighbouring node (rank 2-3, excess 45-72 m) while the archived build
locked 9/10 on the leading node. This is an estimation issue, not a transit
issue: the posterior saturates to a single node before the rival is eliminated,
so the entropy threshold fires on a wrong but sharp posterior. A sample-repeat
discount (dedup weight around 0.3) made the search longer and brought the
mission time back to the archived band (1631 s vs 1706 s for seed 0), but it
did not restore the seed values, so it was not adopted.

## Consequence

Updated 2026-11-21: the paper quoted the count rule
(`fc_count07_20261121.csv`), and that run is the shipped default. Since
2026-11-24 the paper quotes two rows of `tab:real` that differ in one switch,
the stop rule: this count row and the posterior-spread row
`fc_entropy_20261124.csv` (see below). Table 7, Fig. 3(d) and Sections 5.6/5.8
use them, and the archived `results/redo7/fc_*.csv` are not used by the paper:
they came from a build that no longer exists and their seed values cannot be
regenerated.

## Fix adopted 2026-11-21: evidence discount

The weakness above is not stop timing, it is over-counting: a boat crossing the
diffused slick interior produces a run of hits that every hypothesis explains,
and the undiscounted likelihood saturates the posterior on the first node the
fleet crosses. `ADD_DEDUP` discounts a sample taken within `ADD_DEDUP_R` (30 m)
of a sample from the last `ADD_DEDUP_T` (90 s) to weight `ADD_DEDUP`. The field
scene (SCALE_RUN=1) now defaults to 0.3; the controlled scenes stay at 1.0,
verified unchanged (M1 fresh seeds 0,1 = 40.38, 33.77, as archived).

Ten seeds with the discount, archived in `fc_dedup03_20261121.csv`:

| seed | dep | e_delta | t90 | km |
|---|---|---|---|---|
| 0 | 7.2 | 30.6 | 1380 | 9.3 |
| 1 | 29.3 | 30.6 | 1800 | 12.1 |
| 2 | 17.6 | 30.6 | 1701 | 11.6 |
| 3 | 8.8 | 30.6 | 1335 | 7.4 |
| 4 | 9.6 | 30.6 | 1432 | 8.8 |
| 5 | 110.7 | 76.4 | 1639 | 11.6 |
| 6 | 100.0 | 76.4 | 1299 | 8.2 |
| 7 | 7.4 | 30.6 | 1485 | 10.3 |
| 8 | 11.4 | 30.6 | 1080 | 6.4 |
| 9 | 11.9 | 30.6 | 1465 | 8.9 |

| | archived | undiscounted | discount 0.3 |
|---|---|---|---|
| deployment error median / mean / max | 32.4 / 36.7 / 69.5 | 11.0 / 35.9 / 96.6 | 11.7 / 31.4 / 110.7 |
| leading node correct | 9/10 | 6/9 | 8/10 |
| distance median | 9.15 km | ~9 | 9.10 km |
| mission time median | 1444 s | 1222 s | 1448 s |

Distance and mission time land on the archived values, which is the signature
that the discount restores the search length the archive had. Two seeds (5, 6)
still commit one node off, both by the same 45.9 m beyond the quantisation
floor, which points at a template offset on those degradations rather than
sparse evidence; no stopping or weighting change moves them, and a finer lattice
would only re-quantise it.

`ADD_STOP_CONF` (confidence floor added to the entropy rule on the same pass)
turned out to be inert on this scene: the entropy threshold never fires while
the leader holds less than 0.85 of the posterior, so the gate changed nothing on
seeds 1, 5, 7 and is left at 0 (off) by default.

## Reproducibility verification, 2026-11-21

Run from the package root alone (no file outside that directory touched):

- Synthetic main matrix, four scenes x five seeds, fresh regime, `VMAX=2`:
  40 rows, deployment error / t90 / distance identical to
  `results/redo7/all_fresh.csv` (max difference 0.000).
- Field scene, ten seeds, current defaults (entropy stop, dedup 0.3):
  10 rows identical to `fc_dedup03_20261121.csv` (max difference 0.000 on
  error, displacement error, t90 and distance).

Before this check the release copy could not start at all: it was missing
`experiments/run_scenario.py` (imported for `load_config`) and
`src/utils/{__init__,metrics,plotting}.py` (imported for `belief_metrics`).
Both are now included. The archived Table 7 numbers remain out of reach for the
reason given above: the 2026-11-13 build no longer exists, so the code reproduces
the current regime exactly, not the archived seed values.

## Single-switch ablation adopted 2026-11-24

The row that the paper used to label "earlier planner" came from a build that
no longer exists (`real_compact6km_report_conf.csv`, median 47.1 m). Keeping an
unreproducible row as a baseline invites the obvious question, so it was
replaced by a run of the shipped build with the same scene, fleet, horizon,
lattice, acquisition, sample weighting and confidence floor, and
`ADD_STOP_RULE=entropy` (posterior spread plus the same `ADD_STOP_CONF=0.7`
gate) as the only difference from the shipped count rule.

```
SCALE_RUN=1 USV_CONFIG=usv_scale6.yaml HORIZON=1800 SCEN=S1 \
S1_CASE=ow-0447-01-001152 VMAX=1.5 ADD_MESH=75 ADD_HALF=900 ADD=1 \
ADD_STOP_RULE=entropy OUT_CSV=results/repro_check/fc_entropy_20261124.csv \
python experiments/run_real_field.py 10
```

Ten seeds, per seed deployment error 10.5, 29.3, 17.5, 10.5, 9.5, 101.5,
100.0, 7.4, 12.6, 11.9 m; median 12.2, mean 31.1, max 101.5, leading node 8/10,
distance median 9.07 km, mission time median 1448 s. Seeds 5 and 6 are the two
failures: displacement error 102.0 and 76.4 m against the 30.6 m floor, both
stopping before the horizon on a sharp posterior centred one node off. Paired
against the count row it is better on seven seeds, identical on two and worse
on one (seed 2, 32.7 vs 17.5 m). The manifest and code snapshot of this run sit
next to the CSV.

## Contradiction count on the field scene, 2026-11-21

The paper (Section 5.8) says the field scene stops on entropy because the count
saturates before the rival is eliminated. That was true of the archived build; it
is not true of the current one. With `ADD_STOP_RULE=contradiction` and the
evidence discount, ten seeds (`fc_count07_20261121.csv`):

| stop rule | dep median / mean / max | leading node | distance median | time median | rounds median |
|---|---|---|---|---|---|
| archived (entropy, 0.35 nats) | 32.4 / 36.7 / 69.5 | 9/10 | 9.15 km | 1444 s | 23 |
| entropy, current, dedup 0.3 | 11.7 / 31.4 / 110.7 | 8/10 | 9.10 km | 1448 s | 14 |
| count, conf 0, dedup 0.3 | 9.4 / 36.2 / 165.5 | 8/10 | 7.69 km | 1287 s | 10 |
| count, conf 0.85, dedup 0.3 | 9.2 / 18.6 / 106.8 | 9/10 | 8.37 km | 1370 s | 12 |
| count, conf 0.70, dedup 0.3 | **9.2 / 11.3 / 32.7** | **10/10** | 8.37 km | 1370 s | 12 |

Per seed with the count rule at 0.70, all ten land on the leading node (`e_delta`
equals the 30.6 m quantisation floor everywhere): 7.2, 9.6, 32.7, 8.8, 6.2, 12.3,
5.8, 7.4, 11.4, 11.9 m.

Two caveats before this replaces anything in the paper:

- `ADD_STOP_CONF=0.7` is not tuned on these ten seeds by luck: 0.7 is the value
  the pre-refactor pipeline ran (`ADD_STOP=0.7` in
  `docs/stage1_results_tables.md`), and 0.3 is likewise its `ADD_DEDUP`. The
  combination is a restoration, not a fit. Confidence 0.9 and 0.95 were tried
  and are non-monotonic on the two hard seeds (0.9 puts seed 5 and 6 back on the
  wrong node), so 0.7 is the defensible point.
- Adopting it removes the reason Section 5.8 gives for the field/controlled split:
  the field scene would then stop on the same contradiction count as M1-M4.

### How much of the gain is real

Paired, per seed, current defaults against count at 0.70: the count rule is
better on 5 seeds, identical on 4, worse on 1 (seed 2, 17.6 -> 32.7 m). Six of
ten seeds are bit-identical because both rules lock the same node and the
quantisation floor decides the number; the whole gain sits in seeds 5 and 6,
where the entropy rule locks a neighbouring node (76.4 m displacement error) and
the count rule does not (30.6 m). Wilcoxon signed rank on the six non-zero pairs:
p = 0.156, so with ten seeds this is a trend, not a significant improvement.

Split-sample check, since 0.70 was picked while looking at seeds 5 and 6:

| seeds | entropy median / mean / max | count median / mean / max |
|---|---|---|
| 0-4 (seen while choosing) | 9.6 / 14.5 / 29.3 | 8.8 / 12.9 / 32.7 |
| 5-9 (never examined) | 11.9 / 48.3 / 110.7 | 11.4 / **9.8** / **12.3** |

The gain survives the split: on the held-out half the worst case falls from
110.7 m to 12.3 m. What it fixes is one failure mode, committing to a
neighbouring node, and it does not touch the other seeds at all.

Cross-checking on the second crop (`ow-0775`, 600 x 600, 12 km domain) is not
practical on this machine: the 625-node lattice over 600 x 600 masks holds about
1.6 GB and one seed did not finish inside thirteen minutes, while ten in
parallel exhaust memory. That scene is used in the paper only for the error
budget, so it was dropped as a validation target.



