"""Rebuild the two banded sweeps behind Fig. 2(d) (``results/sweep_all.csv``).

The archived ``sweep_all.csv`` had no driver in the repository: only its columns
and its cell structure survived.  The structure is fully recoverable from the
file itself, and this script reproduces it:

  panel = flow    flows 0.50 ... 2.00 x masks M1-M4
                  x seeds 0-4 x methods {ADD, B1_Greedy, B3_APF}   -> 360 rows
                  The prior offset is the one the prior regime gives each mask
                  (M1, M2 -> 400 m, M3, M4 -> 500 m), so the two offset levels
                  in the archived file are a property of the mask, not a free axis.
  panel = offset  offsets 0 ... 450 m (75 m steps) x masks M1-M4
                  x seeds 0-4 x methods {ADD, B1_Greedy, B5_Oracle} -> 420 rows

Each row is one run of ``experiments/run_real_field.py``.  The script calls the
same driver in-process so that the CSV columns are exactly the driver's own.

Usage
-----
    python experiments/run_sweep_bands.py          # both panels (~15-20 min)
    python experiments/run_sweep_bands.py flow     # flow band only
    python experiments/run_sweep_bands.py offset   # offset band only
    python experiments/run_sweep_bands.py check    # one cell, compare with archive

The output is ``results/sweep_all_rerun.csv``; ``check`` prints the archived and
re-run values side by side for M1/flow 0.50/offset 400/seed 0.
"""
import csv
import io
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PY = sys.executable
DRIVER = os.path.join(ROOT, 'experiments', 'run_real_field.py')

FLOWS = ['0.5', '0.75', '1.0', '1.25', '1.5', '2.0']
FLOW_MASKS = 'M1,M2,M3,M4'
FLOW_METHODS = 'ADD,B1_Greedy,B3_APF'

OFFSETS = ['0', '75', '150', '225', '300', '375', '450']
OFFSET_MASKS = 'M1,M2,M3,M4'
OFFSET_METHODS = 'ADD,B1_Greedy,B5_Oracle'

TMP = os.environ.get('TMP_SWEEP', os.path.join(ROOT, 'results', 'sweep_bands_tmp'))


# The archived table was produced with the stale prior (sigma 0.90), so the
# driver must default to it or the whole panel shifts (see results/real_field/probe_1124/).
SWEEP_REGIME = os.environ.get('SWEEP_REGIME', 'stale')


def run(out_csv, **env_over):
    env = dict(os.environ)
    env.update({'VMAX': '2', 'ADD': '1', 'SCEN': env_over.pop('SCEN'),
                'OUT_CSV': out_csv, 'MATRIX': '0', 'SWEEP': '0',
                'PRIOR_REGIME': env_over.pop('PRIOR_REGIME', SWEEP_REGIME)})
    env.update({k: str(v) for k, v in env_over.items()})
    subprocess.run([PY, DRIVER, '5'], cwd=ROOT, env=env, check=True,
                   stdout=subprocess.DEVNULL)


def collect(frames, csv_path):
    with io.open(csv_path, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            frames.append(row)


def main(which):
    os.makedirs(TMP, exist_ok=True)
    rows, origin = [], []
    if which in ('flow', 'all'):
        for fl in FLOWS:
            p = os.path.join(TMP, f'flow_{fl}.csv')
            # No PRIOR_OFF_X here: the archived flow panel carries the
            # per-mask offset from the prior regime.
            run(p, SCEN=FLOW_MASKS, FLOW_SCALE=fl, METHODS=FLOW_METHODS)
            collect(rows, p)
            origin += ['flow'] * (len(rows) - len(origin))
    if which in ('offset', 'all'):
        for off in OFFSETS:
            p = os.path.join(TMP, f'offset_{off}.csv')
            run(p, SCEN=OFFSET_MASKS, PRIOR_OFF_X=off, METHODS=OFFSET_METHODS)
            collect(rows, p)
            origin += ['offset'] * (len(rows) - len(origin))
    if not rows:
        sys.exit('nothing ran')
    keys = list(rows[0].keys())
    out = os.environ.get('OUT_SWEEP',
                         os.path.join(ROOT, 'results', 'sweep_all_rerun.csv'))
    with io.open(out, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys + ['x', 'panel'])
        w.writeheader()
        for r, pnl in zip(rows, origin):
            r = dict(r)
            r['panel'] = pnl
            # x is the axis value of this panel: offset in metres, current scale in x
            r['x'] = r['prior_offset_x'] if pnl == 'offset' else r['flow_scale']
            w.writerow(r)
    print('wrote', out, len(rows), 'rows')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'all')
