"""Analytic error budget for displacement estimation from a binary footprint.

Three terms, all computable before a mission is flown:

  1. representation  - distance from the truth to the nearest lattice node,
  2. evidence        - Cramer-Rao bound of the translation, divided by the
                       number of independent samples,
  3. coverage        - the part of the bound the fleet never pays because it
                       never samples the informative boundary band.

Run: python3 experiments/theory_error_budget.py
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RHO, EPS = 0.9, 0.1          # P(hit|oil), P(hit|no oil): the shipped likelihood


def fisher_translation(mask, cs, rho=RHO, eps=EPS):
    """Fisher information of a 2-D translation from binary hit/miss samples.

    p(x; theta) = rho inside the shifted footprint, eps outside; only the
    footprint boundary carries gradient, so tr(I) scales with boundary length.
    """
    m = mask.astype(float)
    gx = (np.roll(m, 1, axis=1) - np.roll(m, -1, axis=1)) / (2 * cs)
    gy = (np.roll(m, 1, axis=0) - np.roll(m, -1, axis=0)) / (2 * cs)
    p = np.where(m > 0.5, rho, eps)
    wgt = (rho - eps) ** 2 / (p * (1 - p))
    I = np.array([[(wgt * gx ** 2).sum(), (wgt * gx * gy).sum()],
                  [(wgt * gx * gy).sum(), (wgt * gy ** 2).sum()]])
    crlb = np.linalg.inv(I)
    nb = int(((gx != 0) | (gy != 0)).sum())
    return I, float(np.sqrt(np.trace(crlb))), nb


def quant_floor(step, truth=None, offsets=None):
    """Representation term: truth-to-nearest-node, or step/sqrt(12) on average."""
    if truth is not None and offsets is not None:
        d = np.array([np.hypot(o[0] - truth[0], o[1] - truth[1]) for o in offsets])
        return float(d.min())
    return float(step / np.sqrt(12.0))


def main():
    scenes = {}
    z = np.load(os.path.join(ROOT, "data/real/mask_fields_scale.npz"))
    for key in ("00011", "00493", "00260", "00630"):
        scenes["M-" + key] = (z[key].astype(bool), 20.0, 400)
    p = os.path.join(ROOT, "data/real/s1_real/ow-0447-01-001152_mask400.npy")
    scenes["ow-0447"] = (np.load(p).astype(bool), 20.0, 600)
    p = os.path.join(ROOT, "data/real/s1_real/ow-0775-01-001824_mask400.npy")
    scenes["ow-0775"] = (np.load(p).astype(bool), 20.0, 1200)

    rows = []
    for name, (mask, cs, half) in scenes.items():
        I, crlb, nb = fisher_translation(mask, cs)
        # lattice used for this scene: 75 m step, half as above
        step = 75.0
        offsets = [(dx, dy) for dx in np.arange(-half, half + 1e-9, step)
                   for dy in np.arange(-half, half + 1e-9, step)]
        q = quant_floor(step, offsets=offsets, truth=(0.0, 0.0))
        rows.append(dict(scene=name, boundary_cells=nb,
                         fisher_trace=float(np.trace(I)), crlb_m=crlb,
                         floor_m=q, mesh_nodes=len(offsets),
                         samples_for_30m=float((crlb / 30.0) ** 2),
                         samples_for_10m=float((crlb / 10.0) ** 2)))
    for r in rows:
        print("%-10s bnd %5d | tr(I) %8.3g | CRLB %5.2f m | floor %5.1f m | "
              "nodes %5d | N(30 m) %4.1f | N(10 m) %4.1f"
              % (r["scene"], r["boundary_cells"], r["fisher_trace"], r["crlb_m"],
                 r["floor_m"], r["mesh_nodes"], r["samples_for_30m"],
                 r["samples_for_10m"]))
    out = os.path.join(ROOT, "results/real_field/stage1/real/error_budget.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=2)
    print("written", out)


if __name__ == "__main__":
    sys.exit(main())
