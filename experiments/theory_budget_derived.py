"""Design numbers that Section 5.8 quotes but that no run row stores.

Three quantities are derived rather than measured, and the manuscript quotes
them, so they are written to a JSON next to the error budget:

  m_star             contradictions needed to separate K nodes at confidence
                     delta, from eq. (mstar) with the per-sample KL of the
                     shipped likelihood
  step_for_10m       lattice spacing that keeps the representation term at
                     10 m, from R <= s*sqrt(2)/2
  field offset       the archived prior offset of the Sentinel scene, its
                     distance beyond the controlled 500 m half-extent, and the
                     in-hull floor the run pays instead

Inputs are read from the shipped constants and from the archived run rows, not
re-typed by hand.  Run:

    python experiments/theory_budget_derived.py
"""
import json
import math
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src', 'methods', 'add_slick.py')
OUT = os.path.join(ROOT, 'results/real_field/stage1/real/error_budget_derived.json')
FIELD_RUN = os.path.join(ROOT, 'results/repro_check/fc_count07_20261121.csv')
NOTES = os.path.join(ROOT, 'results/repro_check/NOTES.md')


def const(name, text):
    m = re.search(name + r'\s*=\s*([0-9.]+)', text)
    if not m:
        raise SystemExit(f'constant {name} not found in add_slick.py')
    return float(m.group(1))


def main():
    src = open(SRC, encoding='utf-8').read()
    p_hit = const('P_HIT0', src)
    p_miss = const('P_MISS0', src)
    delta = const('STOP_DELTA', src)
    step_c = float(re.search(r'"ADD_MESH", "([0-9.]+)"', src).group(1))
    half_c = float(re.search(r'"ADD_HALF", "([0-9.]+)"', src).group(1))

    # Per-sample evidence of a contradiction at the shipped likelihood.
    kappa = p_hit * math.log(p_hit / p_miss) + p_miss * math.log(p_miss / p_hit)
    nodes_c = int(round((2 * half_c / step_c + 1) ** 2))

    # Field scene: the 75 m / 900 m lattice is the documented field command
    # (results/repro_check/NOTES.md and run_entropy_detached.ps1).
    notes = open(NOTES, encoding='utf-8').read()
    m = re.search(r'ADD_MESH=([0-9.]+)\s+ADD_HALF=([0-9.]+)', notes)
    if not m:
        raise SystemExit('field lattice command not found in NOTES.md')
    step_f, half_f = float(m.group(1)), float(m.group(2))
    nodes_f = int(round((2 * half_f / step_f + 1) ** 2))

    d = pd.read_csv(FIELD_RUN)
    offset = float(d.prior_offset.iloc[0])
    floor = float(d.e_delta_floor.iloc[0])

    rows = dict(
        kappa_nats=kappa,
        delta=delta,
        lattice=dict(
            controlled=dict(step=step_c, half=half_c, nodes=nodes_c,
                            m_star=math.ceil(math.log(nodes_c / delta) / kappa),
                            floor_max=step_c * math.sqrt(2) / 2),
            field=dict(step=step_f, half=half_f, nodes=nodes_f,
                       m_star=math.ceil(math.log(nodes_f / delta) / kappa),
                       floor_max=step_f * math.sqrt(2) / 2)),
        step_for_10m=2 * 10.0 / math.sqrt(2),
        field_scene=dict(offset_m=offset,
                         floor_m=floor,
                         excess_beyond_controlled_half_m=offset - half_c,
                         inside_field_half=offset <= half_f),
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2)
    print('kappa %.4f nats | m* %d controlled (%d nodes), %d field (%d nodes)'
          % (kappa, rows['lattice']['controlled']['m_star'], nodes_c,
             rows['lattice']['field']['m_star'], nodes_f))
    print('step for a 10 m representation target: %.2f m' % rows['step_for_10m'])
    print('field offset %.2f m, floor %.2f m, excess over 500 m: %.2f m'
          % (offset, floor, rows['field_scene']['excess_beyond_controlled_half_m']))
    print('written', OUT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
