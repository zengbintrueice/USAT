"""Synthetic shape-deformation sensitivity analysis.

The method conditions its posterior on a fixed footprint (Sec. 2.2). This
experiment asks what an imperfect footprint costs, without training and without
a fluid solver: the reported template is deformed by four lightweight operators
and the estimator is re-run unchanged on exactly the same scenes and seeds.

    stretch   anisotropic scaling along the major axis, constant area
              (1 + a) along it and 1 / (1 + a) across it, shear-front analogue
    scale     isotropic growth or shrinkage of the area, spreading analogue
    holes     k discs of fixed radius removed from the interior, break-up
              analogue
    rotate    rigid rotation about the centroid, direction-change analogue

Every operator is applied about the template centroid, so the centroid and the
prior offset are unchanged and only the outline differs: the comparison isolates
shape from position. Metrics are the ones the paper already uses --
deployment error (fleet to true centre), displacement error against its lattice
floor, whether the truth node is the mode, and the stopping rule's own
quantities (samples, contradictions, t90).

This is a sensitivity analysis on synthetic deformation, not a validation of
slick deformation in the field.
"""
import argparse
import copy
import csv
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from run_scenario import build_env  # noqa: E402
from src.methods.add_slick import ADDOnline  # noqa: E402

C_DET = 0.2


class _SyntheticFlow:
    """Adds the two methods the estimator calls to the synthetic spill.

    The controlled scenes translate the field with a constant vector, which is
    what the analytic slick already does; the shim makes that explicit for the
    template advection without touching src/.
    """

    def __init__(self, spill):
        self._spill = spill

    def flow_at(self, t):
        return float(getattr(self._spill, "u_c", 0.0)), float(getattr(self._spill, "v_c", 0.0))

    def __getattr__(self, key):
        return getattr(self._spill, key)


def base_template(spill, grid, prior_dx, prior_dy):
    """The reported footprint: the image mask, placed at the reported position."""
    tpl = (np.asarray(spill.concentration_field(grid, 0.0)) > C_DET)
    if abs(prior_dx) > 1e-9 or abs(prior_dy) > 1e-9:
        tpl = ndi.shift(tpl.astype(float), (prior_dy / grid.cell_size,
                                            prior_dx / grid.cell_size),
                        order=0, mode="constant", cval=0.0) > 0.5
    return tpl.astype(bool)


def _affine(tpl, sx, sy, angle_deg=0.0):
    """Scale about the centroid, then rotate about it; returns a bool mask."""
    cy, cx = ndi.center_of_mass(tpl)
    A = np.array([[1.0 / sx, 0.0], [0.0, 1.0 / sy]])
    if angle_deg:
        th = np.deg2rad(angle_deg)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        A = A @ R
    off = np.array([cy, cx]) - A @ np.array([cy, cx])
    out = ndi.affine_transform(tpl.astype(np.float32), A, offset=off,
                               output_shape=tpl.shape, order=1,
                               mode="constant", cval=0.0)
    return out > 0.5


def _holes(tpl, k, radius_m, cell_size, rng):
    """Remove k discs of the given radius from the interior of the mask."""
    out = tpl.copy()
    inside = ndi.binary_erosion(tpl, iterations=max(1, int(radius_m / cell_size) + 1))
    cand = np.argwhere(inside)
    if len(cand) == 0:
        return out
    idx = rng.choice(len(cand), size=min(k, len(cand)), replace=False)
    rr = radius_m / cell_size
    yy, xx = np.mgrid[0:tpl.shape[0], 0:tpl.shape[1]]
    for (cy, cx) in cand[idx]:
        out[(yy - cy) ** 2 + (xx - cx) ** 2 <= rr * rr] = False
    return out


def _grow(tpl, delta_m, cell_size):
    """Isotropic growth (positive) or shrinkage (negative) in metres."""
    it = max(1, int(round(abs(delta_m) / cell_size)))
    if delta_m >= 0:
        return ndi.binary_dilation(tpl, iterations=it)
    return ndi.binary_erosion(tpl, iterations=it)


def families():
    """(family, label, operator) with the magnitude expressed in metres."""
    out = [("exact", "exact", lambda tpl, cs, rng: tpl)]
    for a in (0.05, 0.10, 0.20):
        out.append(("stretch", "major +%d%%" % round(a * 100),
                    (lambda a: (lambda tpl, cs, rng: _affine(tpl, 1 + a, 1 / (1 + a))))(a)))
        out.append(("stretch", "major -%d%%" % round(a * 100),
                    (lambda a: (lambda tpl, cs, rng: _affine(tpl, 1 / (1 + a), 1 + a)))(a)))
    for d in (-40, -20, 20, 40):
        out.append(("scale", "area %+d m" % d,
                    (lambda d: (lambda tpl, cs, rng: _grow(tpl, d, cs)))(d)))
    for k in (3, 6, 12):
        out.append(("holes", "%d holes r=20 m" % k,
                    (lambda k: (lambda tpl, cs, rng: _holes(tpl, k, 20.0, cs, rng)))(k)))
    for ang in (5, 10, 20):
        out.append(("rotate", "%d deg" % ang,
                    (lambda ang: (lambda tpl, cs, rng: _affine(tpl, 1.0, 1.0, ang)))(ang)))
    return out


def run_case(grid, spill, usvs, gp, config, tpl, label):
    cfg = copy.deepcopy(config)
    cfg["c_det"] = C_DET
    cfg["prior_template"] = tpl.astype(np.float32)
    cfg["prior_cx"] = 700.0 + float(cfg.get("prior_offset_x", 0.0))
    cfg["prior_cy"] = 1000.0 + float(cfg.get("prior_offset_y", 0.0))
    r = ADDOnline(grid, _SyntheticFlow(spill), usvs, gp, cfg).run()
    keep = ("t90", "n_samples", "n_contra", "n_contested", "deployment_error",
            "e_delta", "e_delta_floor", "e_delta_excess", "mode_rank",
            "posterior_at_truth", "success_delta", "success_excess")
    row = {k: r.get(k) for k in keep}
    row["coverage"] = r.get("coverage")
    row["label"] = label
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="mask", choices=["mask", "controlled"])
    ap.add_argument("--masks", default="M1,M2,M3,M4")
    ap.add_argument("--scen", default="S4")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "verify_1127", "shape_deformation"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    rows = []
    t0 = time.time()
    if args.mode == "mask":
        # Same operating point as the archived stale runs (results/redo8 manifest):
        # stale prior regime, cruise 2 m/s, no template degradation of our own.
        os.environ.setdefault("PRIOR_REGIME", "stale")
        os.environ.setdefault("VMAX", "2")
        os.environ.setdefault("TEMPLATE_DEGRADE", "none")
        from run_real_field import build as build_masked
    key_list = [None] if args.mode == "controlled" else [m for m in args.masks.split(",") if m]
    for key in key_list:
      for seed in seeds:
        if args.mode == "mask":
            grid, spill, usvs, gp, config = build_masked(key, seed)
            tpl0 = np.asarray(config["prior_template"]).astype(bool)
        else:
            grid, spill, usvs, gp, config = build_env(args.scen, seed)
            tpl0 = base_template(spill, grid, float(config.get("prior_offset_x", 0.0)),
                                 float(config.get("prior_offset_y", 0.0)))
        area0 = int(tpl0.sum())
        print("%s seed %d: template %d cells" % (key or args.scen, seed, area0))
        for fam, label, op in families():
            rng = np.random.default_rng(7000 + seed * 31 + len(label))
            tpl = op(tpl0, grid.cell_size, rng)
            if tpl.sum() == 0:
                print("  %-24s degenerate, skipped" % label)
                continue
            row = run_case(grid, spill, usvs, gp, config, tpl, label)
            row.update({"family": fam, "scen": key or args.scen, "seed": seed,
                        "template_area_cells": int(tpl.sum()),
                        "template_area_ratio": float(tpl.sum() / max(area0, 1))})
            rows.append(row)
            print("  %-24s area %.2fx  err %s  e_d %.0f  rank %s  t90 %s"
                  % (label, tpl.sum() / max(area0, 1), row.get("deployment_error"),
                     row.get("e_delta") or -1, row.get("mode_rank"), row.get("t90")))
            print("  [%.0f s elapsed]" % (time.time() - t0))

    out_csv = os.path.join(args.out, "shape_deformation_%s.csv" % (args.mode if args.mode == "mask" else args.scen))
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", out_csv, "(%d runs)" % len(rows))


if __name__ == "__main__":
    main()
