"""Audit diagnostic: are the Gini and EIG waypoint paths the same criterion?

The paper states that under the symmetric binary likelihood the exact one-step
mutual information is a monotone transform of the Gini score, so the two
criteria must rank cells identically.  This script checks what the code
actually computes on one controlled scene, without re-running any experiment:

* ``p_gray``  -- the occupancy score the Gini path uses: ``_prob_map`` averages
  the *un-thresholded* advected template values (order-1 interpolation leaves
  fractional rims).
* ``p_bin``   -- the same average after thresholding the predicted masks at 0.5,
  i.e. the binary occupancy indicator ``b`` of the paper.
* ``eig``     -- ``_eig_map``, which thresholds the masks at 0.5 as well.

For each planning round the script records the argmax of each score map and
whether the waypoints actually issued differ.  Two missions are run (acq=gini
and acq=eig) with the same seed, so the trajectory divergence is also visible.

Usage (from the release directory):
    python experiments/audit_acq_diag.py [SCEN] [SEED]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Scene settings must be in place before run_real_field is imported, because it
# reads them at module level.
os.environ.setdefault("SCALE_RUN", "0")
os.environ.setdefault("VMAX", "2")
os.environ.setdefault("PRIOR_REGIME", "stale")
os.environ.setdefault("TEMPLATE_DEGRADE", "none")
os.environ.setdefault("ADD_STOP_RULE", "contradiction")

import numpy as np

from experiments.run_real_field import build
from src.methods.add_slick import ADDOnline

SCEN = sys.argv[1] if len(sys.argv) > 1 else "M1"
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0


class Recorder(ADDOnline):
    """ADD with a per-round record of the three score maps."""

    name = "ADD_diag"

    def __init__(self, grid, spill, usvs, gp, config):
        super().__init__(grid, spill, usvs, gp, config)
        self.rounds = []

    def _waypoints(self, t, n, sep=180.0):
        points = super()._waypoints(t, n, sep)
        masks = self._predicted_masks(t)
        w = np.asarray(self.weights, dtype=float)
        p_gray = np.tensordot(w, masks, axes=(0, 0))
        p_bin = np.tensordot(w, (masks > 0.5).astype(np.float32), axes=(0, 0))
        eig = self._eig_map(t)
        arg = lambda m: tuple(int(v) for v in np.unravel_index(int(np.argmax(m)), m.shape))
        self.rounds.append({
            "t": float(t),
            "pmax": float(w.max()),
            "frac_frac": float(np.mean(masks > 0.0) - np.mean(masks > 0.5)),
            "arg_gray": arg(p_gray * (1.0 - p_gray)),
            "arg_bin": arg(p_bin * (1.0 - p_bin)),
            "arg_eig": arg(eig),
            "pts": [(round(a), round(b)) for a, b in points],
        })
        return points


def run(acq):
    grid, spill, usvs, gp, cfg = build(SCEN, SEED)
    cfg = dict(cfg)
    cfg["add_acq"] = acq
    method = Recorder(grid, spill, usvs, gp, cfg)
    out = method.run()
    return method, out


def main():
    print(f"scene={SCEN} seed={SEED} prior_regime={os.environ['PRIOR_REGIME']}")
    results = {}
    for acq in ("gini", "eig"):
        method, out = run(acq)
        results[acq] = (method, out)
        print(f"\n[{acq}] t90={out['t90']:.0f}s err={out['deployment_error']:.1f}m "
              f"epoch={out['e_delta']:.1f}m samples={out['n_samples']} "
              f"contra={out['n_contra']} rounds={len(method.rounds)}")

    g, e = results["gini"][0], results["eig"][0]
    n = min(len(g.rounds), len(e.rounds))
    print("\nround | t(s) | argmax gray-Gini | bin-Gini | EIG | same(gray,bin) same(bin,eig) | pts equal")
    same_pt = 0
    for k in range(n):
        gr, er = g.rounds[k], e.rounds[k]
        print(f"{k:5d} | {gr['t']:6.0f} | {gr['arg_gray']} {gr['arg_bin']} {gr['arg_eig']} | "
              f"{gr['arg_gray'] == gr['arg_bin']!s:>12} {gr['arg_bin'] == gr['arg_eig']!s:>14} | "
              f"{gr['pts'] == er['pts']}")
        same_pt += int(gr["pts"] == er["pts"])
    print(f"rounds compared: {n}; identical waypoint sets in {same_pt} rounds")
    print(f"fractional (un-thresholded) rim cells: "
          f"{np.mean([r['frac_frac'] for r in g.rounds]):.3f} of the domain")

    # Sampling: does the 20 s interval really put every reading 40 m from the
    # previous one?  A boat that reaches its waypoint before the round ends
    # keeps sampling at the same position.
    grid, _, _, _, _ = build(SCEN, SEED)
    log = results["gini"][0].sample_log
    cells = [grid.xy_to_ij(x, y) for (x, y, _t, _c) in log]
    seen, dup = set(), 0
    for c in cells:
        if c in seen:
            dup += 1
        seen.add(c)
    print(f"samples={len(log)} in {len(seen)} distinct cells; "
          f"repeat-cell samples={dup} ({100.0 * dup / max(len(log), 1):.1f}%)")


if __name__ == "__main__":
    main()
