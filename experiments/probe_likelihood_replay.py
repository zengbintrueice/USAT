"""Score three likelihoods on one and the same observation stream.

The generator thresholds a Gaussian sample of the concentration field (Sec. 2.4),
so "P(z=1|oil)=0.9, P(z=1|water)=0.1" is an assumption rather than a property of
the data -- probe_detector_consistency.py measures the realised rates.  This
script asks what the assumption costs, holding the evidence fixed:

  * one sample stream is drawn from the simulator's own sampling path
    (concentration + N(0, sigma_n) + clamp at zero + threshold at c_det) on a
    fixed survey pattern, so the policy cannot confound the comparison;
  * the same stream is replayed under three likelihoods:
      fixed     (0.9, 0.1)                       -- the shipped likelihood
      matched   the realised global rates
      boundary  P(z=1) from the signed distance to each hypothesis' contour
                (0.5 on the edge, ~1 deep inside), which is what a hard
                threshold on a smooth field actually produces;
  * the posterior from each is scored by its own metrics (mode error, mode rank,
    posterior mass at the truth node) and by the samples needed for the truth
    node to reach 0.9.

Geometry follows the shipped method: the same lattice helper, the same
template rule (image footprint at the reported position, advected by the
constant drift of the scenario).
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

from experiments.run_scenario import build_env  # noqa: E402
from src.methods.add_slick import P_HIT0, P_MISS0, _lattice  # noqa: E402

C_DET = 0.2
SIGMA_N = 0.02


def build_geometry(grid, spill, config, step=125.0, half=500.0):
    """Lattice, template and constant-drift advection, mirroring the shipped method."""
    cs = grid.cell_size
    offsets = np.asarray(_lattice(step, half, "2d", (1.0, 0.0)), dtype=float)
    tpl = (spill.concentration_field(grid, 0.0) > C_DET).astype(np.float32)
    prior_dx = float(config.get("prior_offset_x", 0.0))
    prior_dy = float(config.get("prior_offset_y", 0.0))
    if abs(prior_dx) > 1e-9 or abs(prior_dy) > 1e-9:
        tpl = ndi.shift(tpl, (prior_dy / cs, prior_dx / cs), order=0, mode="nearest")
    return offsets, (tpl > 0.5).astype(np.float32), (-prior_dx, -prior_dy)


def masks_at(tpl, offsets, spill, t, grid):
    """Binary prediction of every hypothesis at time t (template advected)."""
    cs = grid.cell_size
    try:
        u, v = spill.flow_at(t)
    except AttributeError:
        u, v = spill.u_c, spill.v_c
    base = ndi.shift(tpl, (v * t / cs, u * t / cs), order=0, mode="constant", cval=0.0)
    out = np.zeros((len(offsets), grid.M, grid.N), dtype=np.float32)
    for k, (dx, dy) in enumerate(offsets):
        out[k] = ndi.shift(base, (dy / cs, dx / cs), order=0, mode="constant", cval=0.0)
    return out > 0.5


def sample_stream(spill, grid, n, rng, t_max, edge_share=0.25):
    """Samples drawn the way the simulator draws them; a quarter of them are
    placed near the c_det contour, where the two models disagree most."""
    Lx, Ly = grid.M * grid.cell_size, grid.N * grid.cell_size
    n_edge = int(round(edge_share * n))
    xs, ys, ts, cs_obs, hits = [], [], [], [], []
    # uniform cover
    xu = rng.uniform(0, Lx, n - n_edge)
    yu = rng.uniform(0, Ly, n - n_edge)
    # boundary band: walk out from the contour
    t0 = float(t_max) / 3.0
    for _ in range(n_edge):
        th = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(-30, 30)
        cx, cy = spill.center(t0)
        sx, sy = spill.sigma(t0)
        # a point on the 0.2 contour of the first lobe, then a small radial offset
        R = np.sqrt(2 * np.log(max(spill.M / C_DET, 1.0)))
        xe, ye = cx + R * sx * np.cos(th), cy + R * sy * np.sin(th)
        xs_n = xe + r * np.cos(th)
        ys_n = ye + r * np.sin(th)
        xu = np.concatenate([xu, [xs_n]])
        yu = np.concatenate([yu, [ys_n]])
    tt = rng.uniform(0, t_max, n)
    c_true = np.array([spill.concentration(float(a), float(b), float(t))
                       for a, b, t in zip(xu, yu, tt)])
    c_obs = np.maximum(0.0, c_true + rng.normal(0, SIGMA_N, n))
    return xu, yu, tt, c_true, c_obs, c_obs > C_DET


def sdf(mask, cell_size, half_cells=6):
    """Signed distance to the contour, metres, negative outside."""
    if not mask.any():
        return -1e6
    if mask.all():
        return 1e6
    d_in = ndi.distance_transform_edt(mask) * cell_size
    d_out = ndi.distance_transform_edt(~mask) * cell_size
    s = np.where(mask, -d_in, d_out)
    return np.clip(s, -half_cells * cell_size, half_cells * cell_size)


def score(logw, offsets, truth_offset):
    w = np.exp(logw - logw.max())
    w /= w.sum()
    d = np.array([np.hypot(dx - truth_offset[0], dy - truth_offset[1]) for dx, dy in offsets])
    k_mode, k_truth = int(np.argmax(w)), int(np.argmin(d))
    return {"e_delta": float(d[k_mode]), "e_delta_floor": float(d[k_truth]),
            "e_delta_excess": float(d[k_mode] - d[k_truth]),
            "mode_rank": int(1 + np.sum(w > w[k_truth])),
            "posterior_at_truth": float(w[k_truth]),
            "success_delta": int(d[k_mode] <= 125.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--edge-m", type=float, default=12.0)
    ap.add_argument("--floor", type=float, default=0.02)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "verify_1127", "model_consistency"))
    args = ap.parse_args()

    grid, spill, usvs, gp, config = build_env(args.scenario, args.seed)
    t_max = float(config.get("max_time", 900.0))
    offsets, tpl, truth_offset = build_geometry(grid, spill, config)
    rng = np.random.default_rng(20261127 + args.seed)
    xs, ys, ts, c_true, c_obs, z = sample_stream(spill, grid, args.n, rng, t_max)

    hit_stats = {
        "n": int(z.size),
        "hit_rate_inside": float(z[c_true > C_DET].mean()) if (c_true > C_DET).any() else float("nan"),
        "hit_rate_outside": float(z[c_true <= C_DET].mean()),
        "share_inside": float((c_true > C_DET).mean()),
        "hit_rate_inside_deep": float(z[c_true > 2 * C_DET].mean()) if (c_true > 2 * C_DET).any() else float("nan"),
    }

    models = {"fixed": (P_HIT0, P_MISS0), "matched": (0.9804, 0.0016),
              "loose": (0.7, 0.3), "tight": (0.99, 0.01)}
    logw = {m: np.zeros(len(offsets)) for m in list(models) + ["boundary", "boundary_capped"]}
    lock = {m: None for m in logw}
    seen = np.zeros(len(offsets))
    frame_cache = {}
    hist = []

    for n_, (x, y, t, c, zb) in enumerate(zip(xs, ys, ts, c_obs, z), 1):
        ti = int(round(t / 10.0))
        if ti not in frame_cache:
            m = masks_at(tpl, offsets, spill, ti * 10.0, grid)
            sd = np.stack([sdf(m[k], grid.cell_size) for k in range(len(offsets))])
            frame_cache[ti] = (m, sd)
        masks, sdmaps = frame_cache[ti]
        i, j = grid.xy_to_ij(float(x), float(y))
        if not (0 <= i < grid.M and 0 <= j < grid.N):
            continue
        pred = masks[:, i, j]
        for m, (a, b) in models.items():
            logw[m] += np.where(pred == zb, np.log(a), np.log(b))
        p_raw = ndtr(sdmaps[:, i, j] / args.edge_m)
        p = np.clip(p_raw, 1e-6, 1 - 1e-6)
        logw["boundary"] += np.where(zb, np.log(p), np.log(1 - p))
        # capped: the same shape but with the error floor the data actually show,
        # so that a mask which over-covers cannot win for free
        pc = np.clip(p_raw, args.floor, 1 - args.floor)
        logw["boundary_capped"] += np.where(zb, np.log(pc), np.log(1 - pc))
        for m in logw:
            s = score(logw[m], offsets, truth_offset)
            if lock[m] is None and s["posterior_at_truth"] >= 0.9:
                lock[m] = n_
        hist.append({m: score(logw[m], offsets, truth_offset) for m in logw})

    out = {}
    for m in logw:
        final = score(logw[m], offsets, truth_offset)
        # samples needed to commit: count of updates until posterior_at_truth>=0.9
        out[m] = dict({k: round(v, 4) if isinstance(v, float) else v for k, v in final.items()},
                      n_lock_0_9=lock[m])
    res = {"scenario": args.scenario, "seed": args.seed, "n_samples": int(len(hist)),
           "edge_m": args.edge_m, "truth_offset": truth_offset,
           "lattice": {"step_m": 125.0, "half_m": 500.0, "n_hypotheses": int(len(offsets))},
           "realised": hit_stats, "models": out}
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "replay_%s_seed%d.json" % (args.scenario, args.seed))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    mnames = list(logw)
    qnames = list(hist[0][mnames[0]])
    with open(os.path.join(args.out, "replay_%s_seed%d_trace.csv" % (args.scenario, args.seed)),
              "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["n"] + ["%s_%s" % (m, q) for m in mnames for q in qnames])
        for k, h in enumerate(hist, 1):
            w.writerow([k] + [h[m][q] for m in mnames for q in qnames])
    print(json.dumps(res, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
