# Count-provenance filter, re-run 2026-11-25 with n_contra archived

Re-run on the current build so that the contradiction count itself lands in the
CSV (`n_contra`); the earlier 2026-11-21 archive did not record that column and
is not shipped in this package.

Recipe (unchanged): four masks x three seeds x {fresh, stale}, controlled
build (125 m step, 81 nodes, `ADD_HALF` default 500), 900 s horizon, offsets
0/150/200/150 m fresh and 400/400/500/500 m stale. The only switch between the
two variants is `ADD_CONTEST_ONLY`: 0 counts every disagreement with the leader,
1 counts only samples at cells where the surviving hypotheses disagree.

    pwsh -NoProfile -File run_count_filter.ps1      # what produced the four CSVs

Program: `experiments/run_real_field.py` (this repository), the engine
`src/methods/add_slick.py`. `code_snapshot_count_filter_20261125.zip` holds the
exact files, and `manifest_count_filter_20261125.json` records their sha256 plus
configs and masks. The manifest is rewritten by each run, so it carries the env
of the last one; the code digest of the first three (44448bf258af8f61) differs
only because `experiments/theory_budget_derived.py` did not exist yet, which
does not touch any file that participates in these runs.

## What the four files say

| file | median n_contra (M1..M4) | median samples | median error (M1..M4) |
|---|---|---|---|
| unfiltered_fresh.csv | 12 / 12 / 116 / 15 | 105 / 95 / 165 / 175 | 33.2 / 57.4 / 79.5 / 63.5 |
| contested_fresh.csv  | 7 / 7 / 15 / 9      | 105 / 170 / 165 / 190 | 33.2 / 48.4 / 79.5 / 63.7 |
| unfiltered_stale.csv | 13 / 7 / 113 / 16    | 135 / 150 / 245 / 245 | 58.5 / 76.0 / 124.8 / 237.7 |
| contested_stale.csv  | 7 / 6 / 7 / 5        | 120 / 230 / 245 / 245 | 57.4 / 40.1 / 124.8 / 237.7 |

The first three columns are the numbers quoted in Section 5.9 of the
manuscript; `experiments/check_paper_numbers.py` recomputes them from these
files. Accuracy moves in two cells (fresh M2 and stale M2) and stays within
1.1 m in the other six; pooled medians 63.5 -> 60.4 m fresh, 75.6 -> 59.4 m
stale.

This archive records the count column alongside deployment error, samples,
rounds and t90; the earlier 2026-11-21 run is not part of the package.
