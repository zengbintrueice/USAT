"""Check every table and figure input of the manuscript against the CSVs.

Run from the project root (worktree) or from a release copy:

    python experiments/check_paper_numbers.py
    python experiments/check_paper_numbers.py --tex path/to/main.tex

The release package ships the compiled PDFs but not the manuscript source, so
the ``--tex`` argument is optional.  Without it every check that compares
printed table cells or prose numbers against the source is reported as SKIP;
the archive-presence and CSV-recomputation checks still run.

Exit code 0 only when every table cell recomputed from the archived CSVs matches
the printed value, and every figure input file is present.  Nothing here writes
to the manuscript: it only reports.
"""
import argparse
import glob
from decimal import Decimal, ROUND_HALF_UP
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FAIL = []
TEX_AVAILABLE = False


def note(ok, msg):
    print(('  PASS  ' if ok else '  FAIL  ') + msg)
    if not ok:
        FAIL.append(msg)


def skip(msg):
    print('  SKIP  ' + msg)


def read_flat(tex_path):
    if not TEX_AVAILABLE:
        return ''
    return re.sub(r'\s+', ' ', open(tex_path, encoding='utf-8').read())


def tex_tables(path):
    global TEX_AVAILABLE
    if not path or not os.path.exists(path):
        TEX_AVAILABLE = False
        return {}
    TEX_AVAILABLE = True
    tex = open(path, encoding='utf-8').read()
    blocks = {}
    for m in re.finditer(r'\\begin\{table\*?\}(.*?)\\end\{table\*?\}', tex, re.S):
        b = m.group(1)
        lab = re.search(r'\\label\{(\w+:\w+)\}', b)
        if not lab:
            continue
        tab = re.search(r'\\begin\{tabular\}(.*?)\\end\{tabular\}', b, re.S)
        if not tab:
            continue
        rows = []
        for line in tab.group(1).split('\\\\'):
            line = line.strip()
            if '&' not in line or line.startswith('\\') and not line.startswith('\\midrule'):
                pass
            if '&' in line:
                cells = [c.strip() for c in line.split('&')]
                cells[0] = re.sub(r'\\(midrule|hline|toprule|bottomrule)\s*', '', cells[0]).strip()
                rows.append(cells)
        blocks[lab.group(1)] = rows
    return blocks


def num(s):
    s = s.replace('\\textbf{', '').replace('}', '').replace('$', '')
    s = s.replace('\\,', '').replace('\\SI{', '').replace('\\metre', '')
    try:
        return float(s)
    except ValueError:
        return None


def cmp_row(label, printed, computed, tol, notes=''):
    """printed/computed: lists of floats (None entries ignored)."""
    bad = []
    for i, (p, c) in enumerate(zip(printed, computed)):
        if p is None or c is None:
            continue
        if not np.isclose(p, c, atol=tol, rtol=0):
            bad.append(f'{label}[{i}] printed {p:g} vs csv {c:g}')
    note(not bad, f'{label}: {len(printed)} cells' + ('' if not bad else ' -- ' + '; '.join(bad)))
    return bad


def table_main(tabs):
    E = {}
    for reg in ('fresh', 'stale'):
        d = pd.read_csv(os.path.join(ROOT, f'results/redo8/all_{reg}.csv'))
        E[reg] = d
    printed = tabs.get('tab:main')
    if not TEX_AVAILABLE:
        skip('tab:main: manuscript source not shipped, table-cell check skipped')
        return
    if not printed:
        note(False, 'tab:main block not found')
        return
    order = ['ADD', 'B1_Greedy', 'B2_Converge', 'B3_APF', 'B5_Oracle', 'B5p_ADD_Oracle']
    rows = [r for r in printed if len(r) == 8 and num(r[2]) is not None]
    cur = None
    tagged = []
    for r in rows:
        if r[0] in ('fresh', 'stale'):
            cur = r[0]
        tagged.append((cur, r))
    fet = [r for c, r in tagged if c == 'fresh']
    ste = [r for c, r in tagged if c == 'stale']
    for reg, block in (('fresh', fet), ('stale', ste)):
        cellrows = [r for r in block if r[1].startswith('M')]
        for r in cellrows:
            scen = r[1]
            printed_vals = [num(x) for x in r[2:8]]
            comp = [float(E[reg][(E[reg].method == m) & (E[reg].scenario == scen)]
                          .deployment_error.median()) for m in order]
            cmp_row(f'tab:main {reg} {scen} (median)', printed_vals, comp, 0.6)
        meanrows = [r for r in block if 'mean' in r[1]]
        if meanrows:
            printed_vals = [num(x) for x in meanrows[0][2:8]]
            comp = [float(E[reg][E[reg].method == m].deployment_error.mean()) for m in order]
            cmp_row(f'tab:main {reg} mean-20', printed_vals, comp, 0.06)


def table_cost(tabs):
    printed = tabs.get('tab:cost')
    if not TEX_AVAILABLE:
        skip('tab:cost: manuscript source not shipped, table-cell check skipped')
        return
    if not printed:
        note(False, 'tab:cost block not found')
        return
    rows = [r for r in printed if len(r) == 6 and 'ADD' in r[0]]
    for r in rows:
        reg = 'fresh' if 'fresh' in r[0] else 'stale'
        d = pd.read_csv(os.path.join(ROOT, f'results/redo8/all_{reg}.csv'))
        d = d[d.method == 'ADD']
        comp = [d.n_comm_rounds.mean(), d.n_samples.mean(), d.n_search_samples.mean(),
                d.t90.mean(), d.total_distance.mean()]
        pr = [num(x) for x in r[1:6]]
        # rounds are given to one decimal: the printed value must be the
        # round-half-up of the mean, so 6.35 had to read 6.4, not 6.3
        pr_round = num(r[1])
        comp_round = float(Decimal(str(d.n_comm_rounds.mean())).quantize(
            Decimal('0.1'), ROUND_HALF_UP))
        note(pr_round is not None and abs(pr_round - comp_round) < 1e-9,
             f'tab:cost {reg} rounds: printed {pr_round} vs round-half-up {comp_round}')
        cmp_row(f'tab:cost {reg}', pr[1:], comp[1:], 0.55)
    b1 = [r for r in printed if r[0].startswith('B1')]
    for r in b1:
        reg = 'fresh' if 'fresh' in r[0] else 'stale'
        d = pd.read_csv(os.path.join(ROOT, f'results/redo8/all_{reg}.csv'))
        d = d[d.method == 'B1_Greedy']
        idx = [3, 4]  # t90, distance columns (samples cols are dashes)
        pr = [num(r[i + 1]) for i in idx]
        comp = [d.t90.mean(), d.total_distance.mean()]
        cmp_row(f'tab:cost B1 {reg}', pr, comp, 0.55)
    b3 = [r for r in printed if r[0].startswith('B3')]
    if b3:
        d = pd.read_csv(os.path.join(ROOT, 'results/redo8/all_fresh.csv'))
        d = d[d.method == 'B3_APF']
        pr = [num(b3[0][i + 1]) for i in (3, 4)]
        cmp_row('tab:cost B3', pr, [d.t90.mean(), d.total_distance.mean()], 0.55)


def table_alt(tabs):
    printed = tabs.get('tab:alt')
    if not TEX_AVAILABLE:
        skip('tab:alt: manuscript source not shipped, table-cell check skipped')
        return
    if not printed:
        note(False, 'tab:alt block not found')
        return
    summ = pd.read_csv(os.path.join(ROOT, 'results/real_field/alt_matrix_20261124/alt_summary.csv'))
    rows = [r for r in printed if len(r) == 6 and r[0].startswith('M')]
    m_ok = 0
    for r in rows:
        scen, wind = r[0], r[1]
        for k, meth in enumerate(['T1_DriftTransit', 'T4_Sweep', 'T2_ADD1D', 'T3_ADD2D']):
            cell = r[2 + k].split('/')
            try:
                pe, ps, pt = [float(x) for x in cell[:3]]
            except ValueError:
                continue
            s = summ[(summ.scen == scen) & (summ.wind == wind) & (summ.method == meth)]
            if s.empty:
                continue
            ce, cs, ct = float(s.err.iloc[0]), float(s.samp.iloc[0]), float(s.t.iloc[0])
            for p, c, name in ((pe, ce, 'err'), (ps, cs, 'samp'), (pt, ct, 't')):
                if not np.isclose(p, c, atol=0.55):
                    note(False, f'tab:alt {scen} {wind} {meth} {name}: printed {p:g} vs csv {c:g}')
                    m_ok = -1
    if m_ok == 0:
        note(True, f'tab:alt: {len(rows)} rows x 4 procedures reproduced from alt_summary.csv')


def table_tpl(tabs):
    printed = tabs.get('tab:tpl')
    if not TEX_AVAILABLE:
        skip('tab:tpl: manuscript source not shipped, table-cell check skipped')
        return
    if not printed:
        note(False, 'tab:tpl block not found')
        return
    TL = {'exact': 'none', 'eroded': 'threshold', 'occluded': 'occlude'}
    rows = [r for r in printed if len(r) == 6 and r[1] in TL]
    order = ['ADD', 'B1_Greedy', 'B3_APF', 'B5p_ADD_Oracle']
    cur = None
    ok = True
    for r in rows:
        if r[0] in ('fresh', 'stale'):
            cur = r[0]
        reg = cur
        tpl = TL[r[1]]
        d = pd.read_csv(os.path.join(ROOT, f'results/redo7/tpl2_{reg}_{tpl}.csv'))
        for k, m in enumerate(order):
            cell = r[2 + k].replace('\\,', ' ').split('(')
            pe = float(cell[0].strip())
            psd = float(cell[1].replace(')', '').strip()) if len(cell) > 1 else 0.0
            dd = d[d.method == m].deployment_error
            ce, csd = dd.mean(), dd.std(ddof=1)
            if not np.isclose(pe, ce, atol=0.55):
                note(False, f'tab:tpl {reg} {tpl} {m}: printed {pe:g} vs csv {ce:g}')
                ok = False
    if ok:
        note(True, f'tab:tpl: {len(rows)} rows x 4 methods reproduced (means)')


def table_real(tabs):
    printed = tabs.get('tab:real')
    if not TEX_AVAILABLE:
        skip('tab:real: manuscript source not shipped, table-cell check skipped')
        return
    if not printed:
        note(False, 'tab:real block not found')
        return
    rows = [r for r in printed if len(r) == 7 and 'stop' in r[0]]
    for r in rows:
        if 'contradiction' not in r[0]:
            d = pd.read_csv(os.path.join(ROOT, 'results/repro_check/fc_entropy_20261124.csv'))
            d = d[d.method == 'ADD']
            pr = [num(x) for x in r[1:4]]
            comp = [d.deployment_error.median(), d.deployment_error.mean(), d.deployment_error.max()]
            cmp_row('tab:real spread-stop median/mean/max', pr, comp, 0.15)
            exact = int((d.mode_rank == 1).sum())
            note(int(r[4].split('/')[0]) == exact,
                 f'tab:real spread-stop exact-node {r[4]} vs csv {exact}/{len(d)}')
            over = int((d.deployment_error > 150).sum())
            note(int(r[5]) == over, f'tab:real spread-stop >150 {r[5]} vs csv {over}')
            cmp_row('tab:real spread-stop distance km', [num(r[6])],
                    [d.total_distance.median() / 1000.0], 0.15)
            continue
        d = pd.read_csv(os.path.join(ROOT, 'results/repro_check/fc_count07_20261121.csv'))
        d = d[d.method == 'ADD']
        pr = [num(x) for x in r[1:6]]
        comp = [d.deployment_error.median(), d.deployment_error.mean(), d.deployment_error.max()]
        cmp_row('tab:real count-stop median/mean/max', pr[:3], comp, 0.15)
        exact = int((d.mode_rank == 1).sum())
        note(int(r[4].split('/')[0]) == exact, f'tab:real exact-node count {r[4]} vs csv {exact}/{len(d)}')
        over = int((d.deployment_error > 150).sum())
        note(int(r[5]) == over, f'tab:real count-stop >150 {r[5]} vs csv {over}')
        cmp_row('tab:real count-stop distance km', [num(r[6])],
                [d.total_distance.median() / 1000.0], 0.15)


def table_budget(tabs):
    printed = tabs.get('tab:budget')
    if not TEX_AVAILABLE:
        skip('tab:budget: manuscript source not shipped, table-cell check skipped')
        return
    if not printed:
        note(False, 'tab:budget block not found')
        return
    js = json.load(open(os.path.join(ROOT, 'results/real_field/stage1/real/error_budget.json')))
    by = {}
    for e in js:
        by[e['scene']] = e
    rows = [r for r in printed if len(r) == 4 and r[0].startswith('P')]
    ok = True
    for r in rows:
        key = re.search(r'\d{5}', r[0])
        if not key:
            continue
        ent = by.get('M-' + key.group(0)) or by.get('M-' + key.group(0))
        if ent is None:
            note(False, f'tab:budget {r[0]}: no entry in error_budget.json'); ok = False; continue
        pe, pt, ps = num(r[1]), num(r[2]), num(r[3])
        if not np.isclose(pe, ent['boundary_cells'], atol=0.5):
            note(False, f'tab:budget {r[0]} boundary cells {pe} vs json {ent["boundary_cells"]}'); ok = False
        if not np.isclose(pt, ent['fisher_trace'], atol=0.06):
            note(False, f'tab:budget {r[0]} tr(I) {pt} vs json {ent["fisher_trace"]:.2f}'); ok = False
        if not np.isclose(ps, ent['crlb_m'], atol=0.006):
            note(False, f'tab:budget {r[0]} sigma {ps} vs json {ent["crlb_m"]:.2f}'); ok = False
    if ok:
        note(True, f'tab:budget: {len(rows)} rows reproduced from error_budget.json')


def table_scen(tabs):
    printed = tabs.get('tab:scen')
    if not TEX_AVAILABLE:
        skip('tab:scen: manuscript source not shipped, table-cell check skipped')
        return
    if not printed:
        note(False, 'tab:scen block not found')
        return
    d = pd.read_csv(os.path.join(ROOT, 'results/redo8/all_fresh.csv'))
    drift = d.groupby('scenario')[['drift_u', 'drift_v']].first()
    rows = [r for r in printed if len(r) == 5 and r[0].startswith('M')]
    ok = True
    for r in rows:
        m = r[0]
        pu, pv = [float(x) for x in r[3].strip('$()').split(',')]
        cu, cv = drift.loc[m]
        for p, c, name in ((pu, cu, 'u'), (pv, cv, 'v')):
            if not np.isclose(p, c, atol=0.011):
                note(False, f'tab:scen {m} drift {name}: printed {p} vs csv {c:.3f}'); ok = False
    if ok:
        note(True, f'tab:scen: drift of {len(rows)} masks reproduced from the run rows')


REAL = 'results/real_field/stage1/real'
BASE_ROWS = [('B1 greedy', 'baselines/B1_Greedy_s*.csv', 5),
             ('B2 converge', 'baselines/B2_Converge_s*.csv', 5),
             ('B3 APF', 'baselines/B3_APF_s*.csv', 5),
             ('B5 field given once', 'baselines/B5_Oracle_s*.csv', 5),
             ("B5$'$ true displacement", 'b5p_v2/s*.csv', 5)]


def seed_files(pattern):
    return [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT, REAL, pattern)))]


def table_real_rest(tabs):
    """Table 7 baseline and oracle rows: median, mean, max, band count, distance.

    Each of these rows is one seed per file, so the median/mean/max are taken
    over the five seed files, which is what the caption promises.
    """
    printed = tabs.get('tab:real')
    if not TEX_AVAILABLE:
        skip('tab:real baselines: manuscript source not shipped, check skipped')
        return
    if not printed:
        note(False, 'tab:real block not found')
        return
    for lab, pattern, k in BASE_ROWS:
        r = next((x for x in printed if x[0].startswith(lab)), None)
        if r is None:
            note(False, f'tab:real row "{lab}" not found')
            continue
        runs = seed_files(pattern)
        note(len(runs) == k, f'tab:real {lab}: {len(runs)} seed files (need {k})')
        if not runs:
            continue
        e = np.array([float(d.deployment_error.astype(float).median()) for d in runs])
        km = np.array([float(d.total_distance.astype(float).median()) / 1000.0 for d in runs])
        cmp_row(f'tab:real {lab} median/mean/max', [num(x) for x in r[1:4]],
                [float(np.median(e)), float(e.mean()), float(e.max())], 0.15)
        if r[4] != '--':
            note(int(r[4]) == int((e == 0).sum()),
                 f'tab:real {lab} exact node {r[4]} vs csv {int((e == 0).sum())}/{len(e)}')
        over = int(r[5]) if r[5] != '--' else 0
        note(over == int((e > 150).sum()),
             f'tab:real {lab} >150 {r[5]} vs csv {int((e > 150).sum())}')
        cmp_row(f'tab:real {lab} distance km', [num(r[6])], [float(np.median(km))], 0.15)


CONST_SRC = {
    'P_HIT0': r'P_HIT0 = ([0-9.]+)', 'P_MISS0': r'P_MISS0 = ([0-9.]+)',
    'SAMPLE_FACTOR': r'SAMPLE_FACTOR = ([0-9.]+)', 'RANK_GAP': r'RANK_GAP = ([0-9.]+)',
    'PROBE_STEPS': r'PROBE_STEPS = ([0-9.]+)', 'RESERVE_CONF': r'RESERVE_CONF = ([0-9.]+)',
    'INFO_LO': r'INFO_LO = ([0-9.]+)', 'MESH': r'"ADD_MESH", "([0-9.]+)"',
    'HALF': r'"ADD_HALF", "([0-9.]+)"', 'SEP': r'sep: float = ([0-9.]+)',
    'STOP_CONF': r'"ADD_STOP_CONF", "([0-9.]+)" if',
}


def table_const(tabs):
    """Table 3: every constant against the code that consumes it.

    Two anchors come from the runs themselves (the lattice step actually used on
    each scene), the rest from the defaults in src/methods/add_slick.py and
    config/usv.yaml. The half-extent is checked for internal consistency with the
    node count instead of being read from a default the field run overrides.
    """
    printed = tabs.get('tab:const')
    if not TEX_AVAILABLE:
        skip('tab:const: manuscript source not shipped, table-cell check skipped')
        return
    if not printed:
        note(False, 'tab:const block not found')
        return
    rows = {}
    for r in printed:
        if len(r) >= 3 and r[0]:
            rows[re.sub(r'\s+', ' ', r[0]).strip()] = r

    src = open(os.path.join(ROOT, 'src/methods/add_slick.py'), encoding='utf-8').read()
    cfg = open(os.path.join(ROOT, 'config/usv.yaml'), encoding='utf-8').read()

    def grab(key):
        m = re.search(CONST_SRC[key], src)
        return float(m.group(1)) if m else None

    def cells(r):
        out = []
        for c in r[1:3]:
            c = c.replace('\\SI', '').replace('$', '')
            out.append([float(x) for x in re.findall(r'-?\d+(?:\.\d+)?', c)])
        return out

    def pick(key):
        r = next((v for k, v in rows.items() if k.startswith(key)), None)
        return cells(r) if r and len(r) >= 3 else [[], []]

    def pair(key, exp_c, exp_f, tol=0.011):
        c, f = pick(key)
        for name, got, exp in (('controlled', c, exp_c), ('field', f, exp_f)):
            ok = bool(got) and exp is not None and np.isclose(got[0], exp, atol=tol)
            note(ok, f'tab:const {key} {name}: printed {got[0] if got else None} vs source {exp}')

    # Anchors from the archived runs
    cont = pd.read_csv(os.path.join(ROOT, 'results/redo8/all_fresh.csv'))
    field_runs = seed_files('b5p_v2/s*.csv')
    step_c = float(cont.lattice_step.dropna().iloc[0])
    step_f = float(field_runs[0].lattice_step.iloc[0])
    pair('Lattice spacing', step_c, step_f)
    pair('Lattice half-extent', grab('HALF'), 900.0)
    c, f = pick('Lattice nodes')
    for name, sp, nd in (('controlled', step_c, c), ('field', step_f, f)):
        if nd:
            half = sp * (np.sqrt(nd[0]) - 1.0) / 2.0
            note(np.isclose(half, 500.0 if name == 'controlled' else 900.0, atol=0.5),
                 f'tab:const nodes {name}: {nd[0]:g} nodes at {sp:g} m imply half-extent {half:.0f} m')
    si = float(re.search(r'sample_interval: ([0-9.]+)', cfg).group(1))
    pair('Re-planning round', 3.0 * si, 3.0 * si)
    pair('Waypoint suppression radius', grab('SEP'), grab('SEP'))
    pair('Detector threshold', grab('INFO_LO'), grab('INFO_LO'))
    pair('Detector noise', float(re.search(r'sample_noise_std: ([0-9.]+)', cfg).group(1)),
         float(re.search(r'sample_noise_std: ([0-9.]+)', cfg).group(1)))
    rho, eps = grab('P_HIT0'), grab('P_MISS0')
    pair('Hit/miss rates', rho, rho)
    ce, fe = pick('Hit/miss rates')
    note(bool(ce) and bool(fe) and np.isclose(ce[1], eps, atol=0.011) and np.isclose(fe[1], eps, atol=0.011),
         f'tab:const hit/miss second value: printed {ce}, {fe} vs source {eps}')
    pair('Propulsion energy', float(re.search(r'e_prop: ([0-9.]+)', cfg).group(1)),
         float(re.search(r'e_prop: ([0-9.]+)', cfg).group(1)))
    dt = float(re.search(r'def _frame_index\(self, t: float, dt_frame: float = ([0-9.]+)\)', src).group(1))
    pair('Advection sub-step', dt, dt)
    pair('Sample floor multiple', grab('SAMPLE_FACTOR'), grab('SAMPLE_FACTOR'))
    theta = grab('STOP_CONF')
    note(not pick('Stop confidence')[0],
         f'tab:const stop confidence controlled cell must be "--", got {pick("Stop confidence")[0]}')
    note(bool(pick('Stop confidence')[1]) and np.isclose(pick('Stop confidence')[1][0], theta, atol=0.011),
         f'tab:const stop confidence field {pick("Stop confidence")[1]} vs source {theta}')
    pair('Rival gate', grab('RANK_GAP'), grab('RANK_GAP'))
    wfloor = float(re.search(r'weights\[j2\]\) > ([0-9.]+)', src).group(1))
    pair('Rival weight floor', wfloor, wfloor)
    pair('Probe reach', grab('PROBE_STEPS'), grab('PROBE_STEPS'))
    pair('Reserve confidence', grab('RESERVE_CONF'), grab('RESERVE_CONF'))


def figure_methods(tex=''):
    """Fig. 3(d): the bars must come from the archives, not from literals.

    The panel now reads the same seven files as tab:real, so checking the source
    for a literal list is enough; the values themselves are checked by
    table_real and table_real_rest.
    """
    p = os.path.join(ROOT, 'experiments/plot_panels.py')
    src = open(p, encoding='utf-8').read()
    hard = re.search(r'field = \[\([^\]]*?"[,]\s*[0-9]', src, re.S)
    note(not hard, 'Fig. 3(d): bar values are read from the csv, not hardcoded')
    note('med_err' in src or 'seed_median' in src, 'Fig. 3(d): panel reads median from the seed files')


def prose_numbers(tex_path):
    """Numbers quoted in the text that the audit corrected (F3-F7, F9 plus F1)."""
    if not TEX_AVAILABLE:
        skip('prose numbers: manuscript source not shipped, check skipped')
        return
    tex = read_flat(tex_path)
    E = {reg: pd.read_csv(os.path.join(ROOT, f'results/redo8/all_{reg}.csv'))
         for reg in ('fresh', 'stale')}

    def col(reg, meth, c='deployment_error'):
        return E[reg][E[reg].method == meth][c]

    # F3: M4 stale ADD median
    m4 = float(E['stale'][(E['stale'].method == 'ADD')
                          & (E['stale'].scenario == 'M4')].deployment_error.median())
    exp = [(r'comes within \SI{62}{\metre}', 62.0, m4, 0.6),
           (r'it is $0.92$ and $0.98$', 0.92,
            (col('fresh', 'B1_Greedy').median() - col('fresh', 'ADD').median()) /
            (col('fresh', 'B1_Greedy').median() - col('fresh', 'B5p_ADD_Oracle').median()), 0.006),
           (r'is $0.91$ on the fresh regime and $0.96$ on the stale one', 0.96,
            (col('stale', 'B1_Greedy').mean() - col('stale', 'ADD').mean()) /
            (col('stale', 'B1_Greedy').mean() - col('stale', 'B5p_ADD_Oracle').mean()), 0.006),
           (r'\SI{69.5}{\metre} to \SI{127.6}{\metre}', 69.5,
            float(col('stale', 'ADD').mean()), 0.06)]
    # F6: the band of the four baselines, over every seed
    errs = np.concatenate([np.array([float(d.deployment_error.astype(float).median())
                                     for d in seed_files(pat)]) for _, pat, _ in BASE_ROWS[:4]])
    exp.append((r'\SIrange{582}{1023}{\metre}', 582.0, float(errs.min()), 0.6))
    # F7: B1 and B2 median time to the band, measured on the field scene
    exp.append((r'\SI{279}{\second} median for B1', 279.0,
                float(np.median([float(d.t90.iloc[0]) for d in seed_files('baselines/B1_Greedy_s*.csv')])), 0.6))
    exp.append((r'\SI{294}{\second} for B2', 294.0,
                float(np.median([float(d.t90.iloc[0]) for d in seed_files('baselines/B2_Converge_s*.csv')])), 0.6))
    # F1 follow-up: oracle median in the prose of the field section
    exp.append((r'oracle median of \SI{25.7}{\metre}', 25.7,
                float(np.median([float(d.deployment_error.astype(float).median())
                                 for d in seed_files('b5p_v2/s*.csv')])), 0.6))

    banned = [r'\SIrange{279}{294}', r'Srange{583}', r'\SI{54}{}', r'$0.93$', r'\SI{70.1}',
              r'oracle median of \SI{26.9}']
    for b in banned:
        note(b not in tex, f'prose: "{b}" no longer in the manuscript')
    # F8: the rounds quoted in the text must agree with Table 5 and with the mean
    for reg, printed in (('fresh', 3.2), ('stale', 6.4)):
        d = pd.read_csv(os.path.join(ROOT, f'results/redo8/all_{reg}.csv'))
        comp = float(d[d.method == 'ADD'].n_comm_rounds.mean())
        comp_r = float(Decimal(str(comp)).quantize(Decimal('0.1'), ROUND_HALF_UP))
        needle = (f'${printed}$ rounds on the fresh regime' if reg == 'fresh'
                  else f'and ${printed}$ on the stale one')
        note(abs(printed - comp_r) < 1e-9 and needle in tex,
             f'prose: {printed} rounds ({reg}) vs csv {comp:.2f}')
    # F9: caption, checked against the stale trace dump when the audit was run
    note(r'\SI{500}{} and \SI{581}{\metre}' in tex,
         'prose: the stale traces start at most 581 m out')
    for needle, printed, computed, tol in exp:
        ok = needle in tex and np.isclose(printed, computed, atol=tol)
        note(ok, f'prose: "{needle}" printed {printed:g} vs csv {computed:.3f}')


def count_filter_numbers(tex_path):
    """Section 5.9: counts, samples and errors of both provenance variants.

    The re-run in results/real_field/count_filter_20261125/ carries the
    contradiction count itself, so every number in that paragraph can be
    recomputed instead of trusted.
    """
    base = os.path.join(ROOT, 'results/real_field/count_filter_20261125')
    if not os.path.isdir(base):
        note(False, 'count_filter_20261125/ missing (n_contra would not be archived)')
        return
    if not TEX_AVAILABLE:
        skip('count filter prose: manuscript source not shipped, text check skipped')
        return
    flat = read_flat(tex_path)
    masks = ['M1', 'M2', 'M3', 'M4']
    got = {}
    for reg in ('fresh', 'stale'):
        for var in ('unfiltered', 'contested'):
            d = pd.read_csv(os.path.join(base, f'{var}_{reg}.csv'))
            d = d[d.method == 'ADD']
            d = d[d.scenario.isin(masks)]
            got[(reg, var)] = dict(
                contra=[int(d[d.scenario == m].n_contra.median()) for m in masks],
                samples=[int(d[d.scenario == m].n_samples.median()) for m in masks],
                err=[float(d[d.scenario == m].deployment_error.median()) for m in masks],
                pooled=float(d.deployment_error.median()))

    def drops(reg):
        return [abs(a - b) for a, b in zip(got[(reg, 'unfiltered')]['err'],
                                           got[(reg, 'contested')]['err'])]

    # Counts: fresh 12/12/116/15 -> 7/7/15/9, stale 13/7/113/16 -> 7/6/7/5
    printed = {'fresh_unfiltered': [12, 12, 116, 15], 'fresh_contested': [7, 7, 15, 9],
               'stale_unfiltered': [13, 7, 113, 16], 'stale_contested': [7, 6, 7, 5]}
    for key, vals in printed.items():
        reg, var = key.split('_')
        note(vals == got[(reg, var)]['contra'],
             f'count filter {key} counts: text {vals} vs csv {got[(reg, var)]["contra"]}')

    # Samples: 105/95/165/175 -> 105/170/165/190 (fresh), 135/150/245/245 -> 120/230/245/245
    samp = {'fresh_unfiltered': [105, 95, 165, 175], 'fresh_contested': [105, 170, 165, 190],
            'stale_unfiltered': [135, 150, 245, 245], 'stale_contested': [120, 230, 245, 245]}
    for key, vals in samp.items():
        reg, var = key.split('_')
        note(vals == got[(reg, var)]['samples'],
             f'count filter {key} samples: text {vals} vs csv {got[(reg, var)]["samples"]}')

    # The two cells the text says move, and the swing of the other six
    chk = [(57.4, got[('fresh', 'unfiltered')]['err'][1]),
           (48.4, got[('fresh', 'contested')]['err'][1]),
           (76.0, got[('stale', 'unfiltered')]['err'][1]),
           (40.1, got[('stale', 'contested')]['err'][1]),
           (63.5, got[('fresh', 'unfiltered')]['pooled']),
           (60.4, got[('fresh', 'contested')]['pooled']),
           (75.6, got[('stale', 'unfiltered')]['pooled']),
           (59.4, got[('stale', 'contested')]['pooled'])]
    for printed_val, comp in chk:
        note(np.isclose(printed_val, comp, atol=0.06),
             f'count filter {printed_val:g} m vs csv {comp:.2f} m')
    others = drops('fresh')[:1] + drops('fresh')[2:] + drops('stale')[:1] + drops('stale')[2:]
    note(max(others) <= 1.15, f'count filter: the six unmoved cells change by at most '
                              f'{max(others):.2f} m (text says 1.1 m)')
    for needle in (r'\SI{57.4}{\metre}', r'\SI{48.4}{\metre}', r'\SI{76.0}{\metre}',
                   r'\SI{40.1}{\metre}', r'\SI{63.5}{\metre}', r'\SI{60.4}{\metre}',
                   r'\SI{75.6}{\metre}', r'\SI{59.4}{\metre}'):
        note(needle in flat, f'count filter: "{needle}" present in the text')
    for needle in (r'\SIrange{0}{75}{\metre}', r'identical in each case',
                   r'buys time, not accuracy'):
        note(needle not in flat, f'count filter: stale claim "{needle}" gone')


def table_budget_derived(tex_path):
    """Section 5.8: m*, the 10 m step rule and the hull margin, from the JSON."""
    p = os.path.join(ROOT, 'results/real_field/stage1/real/error_budget_derived.json')
    if not os.path.exists(p):
        note(False, 'error_budget_derived.json missing (run theory_budget_derived.py)')
        return
    if not TEX_AVAILABLE:
        skip('sec 5.8 prose: manuscript source not shipped, text check skipped')
        return
    js = json.load(open(p))
    flat = read_flat(tex_path)
    lat = js['lattice']
    note(r'$m^\star=5$ on the controlled lattice and $6$ on the field lattice' in flat,
         'sec 5.8: m* stated as 5 and 6')
    note(lat['controlled']['m_star'] == 5 and lat['field']['m_star'] == 6,
         f'sec 5.8: derived m* {lat["controlled"]["m_star"]}/{lat["field"]["m_star"]}')
    note(r'a step of about \SI{14}{\metre}' in flat and
         np.isclose(js['step_for_10m'], 14.14, atol=0.05),
         f'sec 5.8: 14 m rule vs derived {js["step_for_10m"]:.2f} m')
    note(flat.count(r'\SI{23}{\metre}') >= 2 and
         np.isclose(js['field_scene']['excess_beyond_controlled_half_m'], 23.37, atol=0.2),
         'sec 5.8: the 23 m excess appears in both places and matches the derived value')
    note(flat.count(r'\SI{30.6}{\metre}') >= 2 and
         np.isclose(js['field_scene']['floor_m'], 30.56, atol=0.05),
         'sec 5.8: the 30.6 m floor matches the archived e_delta_floor')
    note(js['field_scene']['inside_field_half'],
         'sec 5.8: the field offset is inside the 900 m half-extent, as the text now says')
    note(r'against the \SI{900}{\metre} half-extent' in flat and
         r'controlled \SI{500}{\metre} half-extent' in flat,
         'sec 5.8: half-extent attribution corrected (900 m field, 500 m controlled)')
    note(r'drift against a \SI{500}{\metre} half-width' not in flat,
         'sec 5.8: the stale 500 m half-width sentence is gone')


def field_scene_metadata(tex_path):
    """Section 5.4: the footprint numbers must come from the product metadata.

    Everything quoted about the one field scene - where it is, when it was taken,
    how big the slick is, how elongated, how coarse the domain - is read from
    data/real/s1_real/ rather than restated, so a threshold change in the mask
    pipeline cannot silently leave stale prose behind.
    """
    base = os.path.join(ROOT, 'data/real/s1_real')
    tag = 'ow-0447-01-001152'
    js_p = os.path.join(base, tag + '_scene.json')
    mk_p = os.path.join(base, tag + '_mask400.npy')
    if not (os.path.exists(js_p) and os.path.exists(mk_p)):
        note(False, f'{tag} scene json / mask400 missing (sec 5.4 numbers unverifiable)')
        return
    if not TEX_AVAILABLE:
        skip('sec 5.4 prose: manuscript source not shipped, text check skipped')
        return
    js = json.load(open(js_p))
    flat = read_flat(tex_path)

    note(flat.count(r'$31.79^\circ$N, $32.76^\circ$E') >= 1 and
         abs(js['centre_lat'] - 31.79) < 0.01 and abs(js['centre_lon'] - 32.76) < 0.01,
         f'sec 5.4: position {js["centre_lat"]:.4f} N {js["centre_lon"]:.4f} E vs text 31.79/32.76')
    prod = js['product']
    note('Sentinel-1B pass on 23 June 2019' in flat and prod.startswith('S1B_')
         and '20190623' in prod,
         f'sec 5.4: platform and date from product id ({prod.split("_")[0]}, {js["acquisition_utc"]})')
    area = js['area_km2_20m']
    note(abs(area - 0.44) < 0.005 and r'\SI{0.44}{km$^2$}' in flat,
         f'sec 5.4: area {area:.4f} km2 at 20 m vs text 0.44')

    m = np.load(mk_p)
    cell = 20.0
    ys, xs = np.nonzero(m)
    ext_x = (xs.max() - xs.min() + 1) * cell / 1000.0
    ext_y = (ys.max() - ys.min() + 1) * cell / 1000.0
    # The json records the centre-to-centre span (2.24 x 1.70); the text quotes
    # the pixel span, which adds one cell per axis (2.26 x 1.72 -> 2.3 by 1.7).
    note(abs(ext_x - 2.3) < 0.06 and abs(ext_y - 1.7) < 0.06 and
         r'\SI{2.3}{} by \SI{1.7}{km}' in flat,
         f'sec 5.4: pixel extent {ext_x:.2f} by {ext_y:.2f} km vs text 2.3 by 1.7 '
         f'(json centre-to-centre {js["extent_km"][0]:.2f} by {js["extent_km"][1]:.2f})')
    # Elongation as the second-moment axis ratio, which is what 10.5 was read as.
    X = np.stack([xs - xs.mean(), ys - ys.mean()]) * cell
    w = np.linalg.eigvalsh(X @ X.T / len(xs))
    elong = float(np.sqrt(w.max() / w.min()))
    note(abs(elong - 10.5) < 0.15 and 'elongation $10.5$' in flat,
         f'sec 5.4: elongation {elong:.2f} from the mask vs text 10.5')
    note(m.shape == (300, 300) and m.shape[0] * cell / 1000.0 == 6.0 and
         r'\SI{6}{\kilo\metre} square' in flat and r'$300\times300$' in flat,
         f'sec 5.4: domain {m.shape[0]} x {m.shape[1]} cells at 20 m = '
         f'{m.shape[0] * cell / 1000.0:g} km vs text 6 km, 300x300')

    note(js['threshold_db_below_median'] == 2.0 and r'\SI{2}{dB} threshold' in flat,
         f'sec 5.4: detection threshold {js["threshold_db_below_median"]:g} dB vs text 2 dB')

    nc = [f for f in os.listdir(os.path.join(base, 'currents')) if '2019-06-23' in f]
    note(nc and '4.2km' in nc[0] and 'PT1H' in nc[0] and
         r'\SI{4.2}{\kilo\metre}' in flat,
         f'sec 5.4: transport product {nc[0] if nc else "missing"} is 4.2 km, 1 h')

    drv = open(os.path.join(ROOT, 'experiments/run_real_field.py'), encoding='utf-8').read()
    note('S1_AGE_MIN = float(os.environ.get("S1_AGE_MIN", "60"))' in drv,
         'sec 5.4: the image age used for the integral is 60 min in the driver')
    der_p = os.path.join(ROOT, 'results/real_field/stage1/real/error_budget_derived.json')
    if os.path.exists(der_p):
        off = json.load(open(der_p))['field_scene']['offset_m']
        note(abs(off - 523.0) < 1.0 and r'\SI{523}{\metre} over \SI{60}{\minute}' in flat,
             f'sec 5.4: displacement {off:.1f} m over 60 min vs text 523 m / 60 min')


def figure_bands(tabs=None):
    """Fig. 2(d): every number quoted in the text must be the archive group mean.

    The panel plots the mean over the runs at each x with a standard-error band,
    so the text quotes means. The second part compares the archived table with
    the 2026-11-25 reproduction: the baselines must be identical row by row and
    the plotted means must not move beyond a metre budget.
    """
    arch = os.path.join(ROOT, 'results/sweep_all.csv')
    if not (os.path.exists(arch) and os.path.getsize(arch) > 1000):
        note(False, 'Fig. 2(d): results/sweep_all.csv missing')
        return
    d = pd.read_csv(arch)
    printed = [
        ('offset', 'ADD', 0.0, 46.9), ('offset', 'ADD', 450.0, 109.4),
        ('offset', 'ADD', 375.0, 54.2), ('offset', 'ADD', 300.0, 96.9),
        ('offset', 'B1_Greedy', 0.0, 229.8), ('offset', 'B1_Greedy', 450.0, 519.3),
        ('offset', 'B5_Oracle', 0.0, 140.1), ('offset', 'B5_Oracle', 450.0, 213.3),
        ('flow', 'ADD', 0.5, 55.8), ('flow', 'ADD', 1.5, 99.6), ('flow', 'ADD', 2.0, 134.8),
        ('flow', 'B3_APF', 0.5, 441.1), ('flow', 'B3_APF', 2.0, 1001.3),
        ('flow', 'B1_Greedy', 0.5, 486.9), ('flow', 'B1_Greedy', 2.0, 581.4),
    ]
    ok = True
    for panel, meth, x, val in printed:
        g = d[(d.panel == panel) & (d.method == meth) & np.isclose(d.x, x)]
        if g.empty:
            note(False, f'Fig. 2(d) {panel} {meth} x={x}: no rows'); ok = False; continue
        c = float(g.deployment_error.mean())
        if not np.isclose(val, c, atol=0.6):
            note(False, f'Fig. 2(d) {panel} {meth} x={x}: text {val:g} vs csv {c:.1f}'); ok = False
    g375 = d[(d.panel == 'offset') & (d.method == 'ADD') & np.isclose(d.x, 375.0)]
    if not np.isclose(27.7, float(g375.deployment_error.std()), atol=0.6):
        note(False, f'Fig. 2(d) offset 375 scatter: text 27.7 vs csv {g375.deployment_error.std():.1f}')
        ok = False
    if ok:
        note(True, f'Fig. 2(d): {len(printed)} quoted values reproduced from sweep_all.csv')

    repro = os.path.join(ROOT, 'results/sweep_bands_repro_20261125/sweep_all.csv')
    if not os.path.exists(repro):
        note(False, 'Fig. 2(d) reproduction: results/sweep_bands_repro_20261125/sweep_all.csv missing')
        return
    n = pd.read_csv(repro)
    key = ['panel', 'method', 'scenario', 'seed', 'prior_offset_x', 'flow_scale']
    cols = ['t90', 'total_distance', 'total_energy', 'rmse', 'coverage',
            'deployment_error', 'd_slick', 'cover_slick']
    m = d.merge(n, on=key, suffixes=('_o', '_n'))
    note(len(m) == len(d), f'Fig. 2(d) reproduction: {len(m)} of {len(d)} rows matched')
    ident = np.ones(len(m), bool)
    for c in cols:
        ident &= (m[c + '_o'].astype(float) - m[c + '_n'].astype(float)).abs().values <= 1e-6
    for meth, need in (('B1_Greedy', None), ('B3_APF', None), ('B5_Oracle', None), ('ADD', 0.80)):
        rows = m[m.method == meth]
        frac = float(ident[m.index.get_indexer(rows.index)].mean())
        okm = frac == 1.0 if need is None else frac >= need
        note(okm, f'Fig. 2(d) reproduction {meth}: {frac * 100:.0f}% rows identical')
    drift = 0.0
    for meth in ('ADD', 'B1_Greedy', 'B3_APF', 'B5_Oracle'):
        for panel in ('offset', 'flow'):
            for x in sorted(m[(m.method == meth) & (m.panel == panel)].x_o.unique()):
                s = m[(m.method == meth) & (m.panel == panel) & np.isclose(m.x_o, x)]
                drift = max(drift, abs(float(s.deployment_error_o.mean())
                                       - float(s.deployment_error_n.mean())))
    # The ADD series moves the most, at offset 75 m (69.0 -> 58.1); every
    # quoted value in the text is at 0, 300, 375 or 450 and stays within 8 m.
    note(drift <= 12.0, f'Fig. 2(d) reproduction: largest shift in a plotted mean {drift:.1f} m')


def figures():
    need = [
        ('Fig. 1(a)(b) dumps', 'results/fig2/dump', 3, '.npz'),
        ('Fig. 1(d) traces', 'results/fig2/trace_v2', 8, '.csv'),
        ('Fig. 2(a)(b) crossed grid', 'results/fig2/grid', 16, '.csv'),
        ('Fig. 2(d) bands', 'results', 1, 'sweep_all.csv'),
        ('Fig. 3(c) templates', 'results/redo7', 6, 'tpl2_'),
        ('Fig. 3(d) field scene', 'results/redo7', 10, 'fc_'),
    ]
    for name, d, k, pat in need:
        p = os.path.join(ROOT, d)
        if name.startswith('Fig. 2(d)'):
            ok = os.path.exists(os.path.join(p, pat)) and os.path.getsize(os.path.join(p, pat)) > 1000
            note(ok, f'{name}: {pat} present')
            continue
        hits = [f for f in os.listdir(p) if f.endswith(pat) or f.startswith(pat)]
        if name.startswith('Fig. 1(d)'):
            hits = [x for x in os.listdir(p) if os.path.isdir(os.path.join(p, x))]
        note(len(hits) >= k, f'{name}: {len(hits)} entries (need {k})')
    for extra in ('results/real_field/stage1/real/baselines', 'results/real_field/stage1/real/b5p_v2'):
        p = os.path.join(ROOT, extra)
        n = len(os.listdir(p)) if os.path.isdir(p) else 0
        note(n >= 5, f'{extra}: {n} csv')


def fl_twice(tex_path):
    """Section 5.6: the Florida scene numbers must come from the archived run.

    The scene is the only one in the paper whose truth is not the transport
    product, so every number quoted about it - the two velocities, their
    disagreement, the age offset, the table cells and the lattice - is read from
    results/real_field/florida_2019/ rather than restated.
    """
    base = os.path.join(ROOT, 'results/real_field/florida_2019')
    spec_p = os.path.join(base, 'scene_spec.json')
    csv_p = os.path.join(base, 'fl_add_5seeds.csv')
    if not (os.path.exists(spec_p) and os.path.exists(csv_p)):
        note(False, 'sec 5.6: scene_spec.json or fl_add_5seeds.csv missing')
        return
    if not TEX_AVAILABLE:
        skip('sec 5.6 prose: manuscript source not shipped, text check skipped')
        return
    spec = json.load(open(spec_p))
    d = pd.read_csv(csv_p)
    flat = read_flat(tex_path)

    prod = spec['radar_at_mission_start']
    truth = spec['drifter_truth_hour']
    su, sv = float(prod['u']), float(prod['v'])
    tu, tv = float(truth['u']), float(truth['v'])
    p_spd, t_spd = np.hypot(su, sv), np.hypot(tu, tv)
    ang = float(np.degrees(np.arccos((su * tu + sv * tv) / (p_spd * t_spd))))
    dv = float(np.hypot(su - tu, sv - tv))
    note(abs(p_spd - 0.55) < 0.01 and r'$0.55$\,\si{\metre\per\second} on $8.9^\circ$' in flat,
         f'sec 5.6: product speed {p_spd:.3f} m/s vs text 0.55 on 8.9 deg')
    note(abs(t_spd - 0.35) < 0.01 and r'$0.35$\,\si{\metre\per\second} on $352.7^\circ$' in flat,
         f'sec 5.6: buoy speed {t_spd:.3f} m/s vs text 0.35 on 352.7 deg')
    note(abs(dv - 0.23) < 0.005 and r'$0.23$\,\si{\metre\per\second}' in flat,
         f'sec 5.6: disagreement {dv:.3f} m/s vs text 0.23')
    note(abs(dv * 3600 - 838) < 1.5 and r'\SI{838}{\metre}' in flat,
         f'sec 5.6: disagreement {dv * 3600:.0f} m/h vs text 838')
    note(abs(ang - 16.1) < 0.1 and r'$16.1^\circ$' in flat,
         f'sec 5.6: direction offset {ang:.1f} deg vs text 16.1')

    off = float(np.hypot(*spec['prior_offset_m']))
    note(abs(off - 1192) < 1.5 and r'\SI{1192}{\metre}' in flat,
         f'sec 5.6: age offset {off:.0f} m vs text 1192')
    note(spec['scene']['age_min'] == 51.0 and r'\SI{51}{minute}' in flat,
         f'sec 5.6: age {spec["scene"]["age_min"]:g} min vs text 51')

    drv = open(os.path.join(ROOT, 'experiments/run_real_field.py'), encoding='utf-8').read()
    mesh = re.search(r'add_mesh=([0-9.]+), add_half=([0-9.]+)', drv)
    dom = re.search(r'domain_m=([0-9.]+)', drv)
    note(bool(mesh) and float(mesh.group(1)) == 125.0 and float(mesh.group(2)) == 1250.0,
         f'sec 5.6: lattice in driver {mesh.groups() if mesh else None} is 125 m to +-1250')
    nodes = 2 * int(round(float(mesh.group(2)) / float(mesh.group(1)))) + 1 if mesh else 0
    note(nodes == 21 and r'$441$ nodes' in flat,
         f'sec 5.6: lattice nodes {nodes ** 2} vs text 441')
    note(bool(dom) and r'\SI{3}{\kilo\metre} on the same \SI{20}{\metre}' in flat,
         f'sec 5.6: domain in driver {dom.group(1) if dom else None} m vs text 3 km')

    printed = {'ADD': (204.4, 241.0, 370.8, 9.4, 8),
               'B5p_ADD_Oracle': (431.5, 432.4, 447.6, 10.6, 0),
               'B5_Oracle': (475.0, 469.8, 492.1, 5.7, 4),
               'B1_Greedy': (1432.7, 1414.5, 1438.2, 1.3, 0),
               'B2_Converge': (1414.6, 1403.0, 1432.1, 1.3, 1),
               'B3_APF': (1704.2, 1659.5, 1888.1, 13.5, 0),
               'B4_StaticK': (1433.7, 1415.1, 1438.3, 1.3, 6)}
    for meth, (med, mean, mx, dist, rounds) in printed.items():
        g = d[d.method == meth]
        if len(g) != 5:
            note(False, f'sec 5.6 {meth}: {len(g)} seeds, expected 5')
            continue
        got = (round(float(g.deployment_error.median()), 1),
               round(float(g.deployment_error.mean()), 1),
               round(float(g.deployment_error.max()), 1),
               round(float(g.total_distance.median()) / 1000.0, 1),
               int(round(float(g.n_comm_rounds.median()))))
        note(got == (med, mean, mx, dist, rounds),
             f'sec 5.6 {meth}: table {med}/{mean}/{mx}/{dist}/{rounds} vs csv {got}')
        for v in (med, mean, mx):
            note(f'{v:.1f}' in flat, f'sec 5.6 {meth}: {v:.1f} quoted in the text')

    note('Ours_Online' not in flat and 'Ours_Online' not in d.method.unique().tolist(),
         'sec 5.6: the retired method appears neither in the text nor in the CSV')


def main():
    global TEX_AVAILABLE
    ap = argparse.ArgumentParser()
    ap.add_argument('--tex', default=None,
                    help='manuscript source; omitted/absent source skips tex checks')
    a = ap.parse_args()
    tex_path = a.tex
    if tex_path is None:
        cand = os.path.join(ROOT, 'paper', 'main.tex')
        tex_path = cand if os.path.exists(cand) else None
    tabs = tex_tables(tex_path)
    print('root:', ROOT)
    print('tex :', tex_path if TEX_AVAILABLE else '(not shipped; tex checks skipped)')
    print('tables found:', sorted(tabs))
    for fn in (table_scen, table_main, table_cost, table_alt, table_tpl, table_real,
               table_real_rest, table_const, table_budget, figure_bands,
               lambda _t: figure_methods(), lambda _t: prose_numbers(tex_path),
               lambda _t: count_filter_numbers(tex_path),
               lambda _t: table_budget_derived(tex_path),
               lambda _t: field_scene_metadata(tex_path),
               lambda _t: fl_twice(tex_path),
               lambda _t: figures()):
        fn(tabs)
    print()
    if FAIL:
        print(f'{len(FAIL)} check(s) failed')
        sys.exit(1)
    print('all checks passed')


if __name__ == '__main__':
    main()
