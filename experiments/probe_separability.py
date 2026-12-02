"""Offline probe: is a deforming slick still explainable by a rigidly
translated template, and can a fleet of a few samples tell the candidate
displacements apart?

Two questions, both answered without running the fleet:
  1. Deformation: for each scenario and time, the best rigid translation of the
     t=0 mask is compared with the advected truth (IoU).  High IoU means the
     template + displacement representation is viable.
  2. Separability: a set of candidate displacements is scored against samples
     drawn from the truth, and the posterior over displacements is updated.
     The success rate as a function of the number of samples says how many
     field measurements are needed to identify the displacement.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.run_real_field import SCENARIOS, build  # noqa: E402

TIMES = [60, 180, 300, 600, 900]
HYP_GRID = [-500, -250, 0, 250, 500]      # candidate displacements, x and y
SEQ_N = [5, 10, 20, 40, 80]
TRIALS = 200


def shift_mask(mask, dx, dy, cs):
    """Translate a boolean mask by (dx, dy) metres (integer cells)."""
    rows = int(round(dy / cs))
    cols = int(round(dx / cs))
    out = np.zeros_like(mask)
    M, N = mask.shape
    src_r = slice(max(0, -rows), min(M, M - rows))
    dst_r = slice(max(0, rows), min(M, M + rows))
    src_c = slice(max(0, -cols), min(N, N - cols))
    dst_c = slice(max(0, cols), min(N, N + cols))
    out[dst_r, dst_c] = mask[src_r, src_c]
    return out


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def probe(scen, seed=0):
    g, s, u, gp, c = build(scen, seed)
    cs = g.cell_size
    t0 = s.concentration_field(g, 0.0) > 0.2
    res = {"deform": {}, "sep": {}}

    for t in TIMES:
        truth = s.concentration_field(g, float(t)) > 0.2
        best, best_d = -1.0, None
        for dx in range(-600, 601, 50):
            for dy in range(-600, 601, 50):
                v = iou(shift_mask(t0, dx, dy, cs), truth)
                if v > best:
                    best, best_d = v, (dx, dy)
        c0 = s.centre_offset(0.0)
        cen = np.asarray(s.center(0.0)) - np.asarray(s.center(float(t)))
        rigid = iou(shift_mask(t0, -cen[0], -cen[1], cs), truth)
        res["deform"][t] = {"best_iou": round(best, 3),
                            "best_shift": best_d,
                            "centroid_iou": round(rigid, 3)}

    # Separability at a mid-mission time, displacements on a 5x5 grid
    t = 300.0
    truth = s.concentration_field(g, t) > 0.2
    hyps = [(dx, dy) for dx in HYP_GRID for dy in HYP_GRID]  # metres
    pred = np.array([shift_mask(t0, dx, dy, cs) for dx, dy in hyps])
    # Candidate sampling sites: cells where the hypotheses disagree
    vote = pred.mean(axis=0)
    band = np.logical_and(vote > 0.05, vote < 0.95)
    idx = np.argwhere(band)
    if len(idx) == 0:
        return res
    # The displacement the template actually underwent between t=0 and t
    c0 = np.asarray(s.center(0.0))
    ct = np.asarray(s.center(t))
    d_true = ct - c0
    true_h = int(np.argmin([abs(dx - d_true[0]) + abs(dy - d_true[1])
                            for dx, dy in hyps]))

    for n in SEQ_N:
        ok = 0
        rng = np.random.default_rng(0)
        for _ in range(TRIALS):
            sel = idx[rng.choice(len(idx), size=n, replace=False)]
            logw = np.zeros(len(hyps))
            noise = rng.random(n)
            for k, (r, col) in enumerate(sel):
                y = bool(truth[r, col]) if noise[k] > 0.05 else (not truth[r, col])
                logw += np.log(np.where(pred[:, r, col] == y, 0.9, 0.1))
            post = np.exp(logw - logw.max())
            post /= post.sum()
            if int(np.argmax(post)) == true_h:
                ok += 1
        res["sep"][n] = round(ok / TRIALS, 3)
    return res


def main():
    out = {}
    for scen in SCENARIOS:
        r = probe(scen)
        out[scen] = r
        d = r["deform"]
        print(f"== {scen} deform (best rigid IoU / centroid-only / best shift)")
        for t, v in d.items():
            print(f"   t={t:4d}s  best={v['best_iou']:.2f} shift={v['best_shift']}"
                  f"  centroid={v['centroid_iou']:.2f}")
        print(f"   separability vs samples: {r['sep']}")
    import json
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "results", "real_field", "probe_separability.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
