"""Is the generative observation model the same object as the likelihood?

Section 2.4 generates z_i = 1[C_hat(p_i, t_i) + eps > c_det] with eps ~ N(0, sigma_n^2),
while Section 3.2 updates with the constant pair (rho, eps) = (0.9, 0.1).  Those
are not the same model unless the field is flat at c_det everywhere, so this
probe measures what the generator actually produces:

  1. P(z=1 | x, y) = Phi((C(x,y) - c_det) / sigma_n), evaluated on a fine grid
     for the shipped scenario, and averaged over the oil mask and the water;
  2. the width and area of the transition band where 0.05 < P < 0.95;
  3. the realised rates as a function of signed distance to the c_det contour,
     checked against a Monte-Carlo replay through the simulator's own sampling
     path (Gaussian noise, clamp at zero, threshold at c_det).

Nothing here changes the algorithm; it only reports what the data are.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def field_on_grid(spill, x0, y0, step, nx, ny, t):
    """C(x, y, t) on a regular fine grid (vectorised, no per-cell loop)."""
    xs = x0 + step * np.arange(nx)
    ys = y0 + step * np.arange(ny)
    xx, yy = np.meshgrid(xs, ys)
    out = np.zeros_like(xx)
    cx, cy = spill.center(t)
    sx, sy = spill.sigma(t)
    if spill.shape == "gaussian":
        out = spill.M * np.exp(-((xx - cx) ** 2 / (2 * sx ** 2) + (yy - cy) ** 2 / (2 * sy ** 2)))
    elif spill.shape == "bimodal":
        c1 = spill.M * np.exp(-((xx - cx) ** 2 / (2 * sx ** 2) + (yy - cy) ** 2 / (2 * sy ** 2)))
        c2 = (spill.M * spill.bimodal_weight) * np.exp(
            -((xx - (cx + spill.bimodal_offset_x)) ** 2 / (2 * (sx * 0.7) ** 2)
              + (yy - (cy + spill.bimodal_offset_y)) ** 2 / (2 * (sy * 0.7) ** 2)))
        out = c1 + c2
    else:
        for j, yv in enumerate(ys):
            for i, xv in enumerate(xs):
                out[j, i] = spill.concentration(float(xv), float(yv), t)
    return xs, ys, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S4")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--times", default="0,60")
    ap.add_argument("--mc", type=int, default=200000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "verify_1127", "model_consistency"))
    args = ap.parse_args()

    from experiments.run_scenario import build_env  # noqa: E402
    from src.methods.add_slick import P_HIT0, P_MISS0  # noqa: E402

    grid, spill, usvs, gp, config = build_env(args.scenario, seed=args.seed)
    c_det = 0.2
    sigma_n = 0.02
    Lx, Ly = grid.M * grid.cell_size, grid.N * grid.cell_size

    nx = int(round(Lx / args.step))
    ny = int(round(Ly / args.step))
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for t in [float(v) for v in args.times.split(",")]:
        xs, ys, C = field_on_grid(spill, 0.0, 0.0, args.step, nx + 1, ny + 1, t)
        P = ndtr((C - c_det) / sigma_n)
        oil = C > c_det

        band = (P > 0.05) & (P < 0.95)
        band_area = band.sum() * args.step ** 2 / 1e6
        # signed distance to the c_det contour, in metres
        d_out = ndi.distance_transform_edt(~oil) * args.step
        d_in = ndi.distance_transform_edt(oil) * args.step
        sd = np.where(oil, -d_in, d_out)  # negative inside

        # analytic rates, area-weighted over oil and water
        hit_inside = float(P[oil].mean()) if oil.any() else float("nan")
        fa_outside = float(P[~oil].mean()) if (~oil).any() else float("nan")
        # what a uniform random sample would realise (not area-weighted)
        inside_frac = float(oil.mean())

        # Monte-Carlo through the simulator's own path
        rng = np.random.default_rng(1234 + int(t))
        k = args.mc
        sx_ = rng.uniform(0, Lx, k)
        sy_ = rng.uniform(0, Ly, k)
        c_true = np.array([spill.concentration(float(a), float(b), t) for a, b in zip(sx_, sy_)])
        c_obs = np.maximum(0.0, c_true + rng.normal(0, sigma_n, k))
        z = c_obs > c_det
        mc_inside = float(z[c_true > c_det].mean()) if (c_true > c_det).any() else float("nan")
        mc_outside = float(z[c_true <= c_det].mean()) if (c_true <= c_det).any() else float("nan")
        mc_inside_share = float((c_true > c_det).mean())

        # rates versus signed distance, from the analytic map
        bins = [-400, -200, -100, -50, -25, -10, 0, 10, 25, 50, 100, 200, 400]
        prof = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (sd >= lo) & (sd < hi)
            if not sel.any():
                continue
            prof.append({"d_lo": lo, "d_hi": hi, "area_km2": round(float(sel.sum() * args.step ** 2 / 1e6), 3),
                         "P_mean": round(float(P[sel].mean()), 4),
                         "C_mean": round(float(C[sel].mean()), 3)})
        rec = {
            "t_s": t,
            "p_hit_inside_analytic": round(hit_inside, 4),
            "p_fa_outside_analytic": round(fa_outside, 4),
            "p_hit_inside_mc": round(mc_inside, 4),
            "p_fa_outside_mc": round(mc_outside, 4),
            "oil_area_share": round(inside_frac, 4),
            "oil_area_share_mc": round(mc_inside_share, 4),
            "transition_band_area_km2": round(float(band_area), 3),
            "transition_band_share_of_oil": round(float(band.sum()) / max(int(oil.sum()), 1), 4),
            "assumed_rho": P_HIT0, "assumed_eps": P_MISS0,
            "c_det": c_det, "sigma_n": sigma_n, "cell_size_m": grid.cell_size,
        }
        rows.append(rec)
        print(json.dumps(rec))
        with open(os.path.join(args.out, "distance_profile_t%03d.csv" % int(t)), "w",
                  newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(prof[0].keys()))
            w.writeheader()
            w.writerows(prof)
        print("  profile (m from contour -> P(z=1)):")
        for pr in prof:
            print("   %+7.0f..%+7.0f  P=%.3f  C=%.3f  area=%.3f km2"
                  % (pr["d_lo"], pr["d_hi"], pr["P_mean"], pr["C_mean"], pr["area_km2"]))

    path = os.path.join(args.out, "summary.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"scenario": args.scenario, "rows": rows}, fh, indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
