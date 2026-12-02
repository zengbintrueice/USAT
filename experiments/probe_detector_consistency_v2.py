"""Does the binary observation match the fixed hit/false-alarm likelihood?

Second, wider pass over the same question as probe_detector_consistency.py.
That first probe measured two rates on one synthetic scene at two instants.
This one asks where the two models actually differ, and by how much, on every
controlled scene and on the four measured masks:

  * the generator is z = 1[C(x,y,t) + N(0, sigma_n) > c_det], i.e. the detection
    probability is Phi((C - c_det)/sigma_n) and therefore a function of the
    local concentration, not a constant;
  * the likelihood assumes P(z=1|inside)=rho and P(z=1|outside)=eps, two
    constants for the whole footprint.

Stratifying by the local concentration makes the comparison exact and avoids
measuring distances: at C = c_det + sigma_n * Phi^{-1}(rho) the two models agree
on the interior rate, everything below that inside the mask is where the assumed
rho is optimistic, and the strip just outside the threshold is where the assumed
eps is optimistic. The area shares of those two strips are what the likelihood
gets wrong, and the average Bernoulli-KL between the two models over the domain
is what it costs per sample.

Also records the fraction of samples that fall where hypotheses disagree, taken
from the shipped runs, since only those samples carry lattice evidence.
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

C_DET = 0.2
SIGMA_N = 0.02
RHO, EPS = 0.9, 0.1
C_RHO = C_DET + SIGMA_N * norm.ppf(RHO)      # 0.2256: real p equals the assumed 0.9
C_EPS = C_DET - SIGMA_N * norm.ppf(1 - EPS)  # 0.1744: real p equals the assumed 0.1


def bern_kl(p, q):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    q = np.clip(q, 1e-12, 1 - 1e-12)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def audit_field(C, rng, n_mc=400):
    """Stratify a concentration field and compare both models on it."""
    in_mask = C > C_DET
    area = C.size
    shares = {
        "inside": float(in_mask.mean()),
        "inside_below_assumed_rho": float(((C > C_DET) & (C < C_RHO)).mean()),   # assumed 0.9 too high
        "outside_above_assumed_eps": float(((C <= C_DET) & (C > C_EPS)).mean()), # assumed 0.1 too high
    }
    # measured rates per concentration bin, MC on the simulator's own path
    bins = [(0.0, 0.05), (0.05, 0.1), (0.1, 0.1744), (0.1744, 0.2),
            (0.2, 0.2256), (0.2256, 0.3), (0.3, 0.5), (0.5, 9.0)]
    table = []
    for lo, hi in bins:
        cells = np.argwhere((C >= lo) & (C < hi))
        if len(cells) == 0:
            table.append({"lo": lo, "hi": hi, "cells": 0, "p_measured": None,
                          "p_analytic": None, "p_assumed": RHO if lo >= C_DET else EPS})
            continue
        idx = rng.choice(len(cells), size=min(n_mc, len(cells)), replace=False)
        vals = C[cells[idx, 0], cells[idx, 1]]
        z = np.maximum(0.0, vals + rng.normal(0, SIGMA_N, len(vals))) > C_DET
        table.append({"lo": lo, "hi": hi, "cells": int(len(cells)),
                      "area_share": float(len(cells) / area),
                      "p_measured": float(z.mean()),
                      "p_analytic": float(ndtr((vals.mean() - C_DET) / SIGMA_N)),
                      "p_assumed": RHO if lo >= C_DET else EPS})
    # per-sample Bernoulli KL between the real and the assumed model, weighted by area
    p_real = ndtr((C - C_DET) / SIGMA_N)
    p_ass = np.where(in_mask, RHO, EPS)
    kl_area = float(bern_kl(p_real, p_ass).mean())
    # what the assumed model would have implied about the two ways of being wrong
    real_inside = float(1.0 - p_real[in_mask].mean()) if in_mask.any() else float("nan")
    real_outside = float(p_real[~in_mask].mean()) if (~in_mask).any() else float("nan")
    return {"shares": shares, "kl_area_mean": kl_area,
            "real_miss_rate": real_inside, "real_fa_rate": real_outside,
            "volumes": {"assumed_area": {"miss": float((1 - RHO) * shares["inside"]),
                                         "fa": float(EPS * (1 - shares["inside"]))},
                        "real_area": {"miss": float((1 - p_real[in_mask]).mean() * shares["inside"]) if in_mask.any() else 0.0,
                                      "fa": float(p_real[~in_mask].mean() * (1 - shares["inside"])) if (~in_mask).any() else 0.0}},
            "bins": table}


def source_audit():
    """Every site where a reading becomes a bit, and every scripted rate."""
    pats = [r"np\.random\.normal\(0,\s*(noise_std|sigma)", r"random\.normal\(\s*0",
            r">\s*self\.c_det", r">\s*c_det", r"c_det\s*:", r"bernoulli",
            r"rng\.random\(", r"P_HIT0", r"P_MISS0"]
    hits = []
    for sub in ("src", "experiments"):
        for dirpath, _, files in os.walk(os.path.join(ROOT, sub)):
            for f in sorted(files):
                if not f.endswith(".py"):
                    continue
                path = os.path.join(dirpath, f)
                rel = os.path.relpath(path, ROOT).replace("\\", "/")
                with open(path, encoding="utf-8") as fh:
                    for n, line in enumerate(fh, 1):
                        for p in pats:
                            if re.search(p, line):
                                hits.append({"file": rel, "line": n, "pattern": p,
                                             "text": line.strip()[:120]})
                                break
    return hits


def controlled(scens, seeds, times, n_mc, rng):
    from experiments.run_scenario import build_env
    out = {}
    for scen in scens:
        for seed in seeds:
            grid, spill, usvs, gp, config = build_env(scen, seed)
            for t in times:
                C = np.asarray(spill.concentration_field(grid, float(t)), dtype=float)
                out["%s_s%d_t%d" % (scen, seed, int(t))] = audit_field(C, rng, n_mc)
    return out


def measured(masks, times, n_mc, rng, seed=0):
    from experiments.run_real_field import build
    out = {}
    for key in masks:
        grid, spill, usvs, gp, config = build(key, seed)
        for t in times:
            C = np.asarray(spill.concentration_field(grid, float(t)), dtype=float)
            out["%s_t%d" % (key, int(t))] = audit_field(C, rng, n_mc)
    return out


def informative_share():
    """Samples that can move the lattice, from the shipped controlled runs."""
    path = os.path.join(ROOT, "results", "redo8", "all_stale.csv")
    if not os.path.exists(path):
        return {}
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    add = [r for r in rows if r.get("method") == "ADD" and r.get("scenario") == "M1"]
    if not add:
        return {}
    ns = np.array([float(r["n_samples"]) for r in add])
    nc = np.array([float(r["n_contested"]) for r in add])
    nr = np.array([float(r["n_contra"]) for r in add])
    return {"runs": len(add), "n_samples_median": float(np.median(ns)),
            "n_contested_median": float(np.median(nc)),
            "contested_share_median": float(np.median(nc / ns)),
            "n_contra_median": float(np.median(nr)),
            "contra_share_median": float(np.median(nr / ns) if (ns > 0).all() else float("nan"))}


def summarise(block):
    vols = []
    for v in block.values():
        vols.append(v)
    return {
        "fields": len(vols),
        "inside_share_mean": float(np.mean([v["shares"]["inside"] for v in vols])),
        "band_inside_share_mean": float(np.mean([v["shares"]["inside_below_assumed_rho"] for v in vols])),
        "band_outside_share_mean": float(np.mean([v["shares"]["outside_above_assumed_eps"] for v in vols])),
        "kl_area_mean": float(np.mean([v["kl_area_mean"] for v in vols])),
        "real_miss_rate_mean": float(np.nanmean([v["real_miss_rate"] for v in vols])),
        "real_fa_rate_mean": float(np.nanmean([v["real_fa_rate"] for v in vols])),
        "miss_volume_ratio": float(np.nanmean([v["volumes"]["real_area"]["miss"]
                                               / max(v["volumes"]["assumed_area"]["miss"], 1e-12)
                                               for v in vols])),
        "fa_volume_ratio": float(np.nanmean([v["volumes"]["real_area"]["fa"]
                                             / max(v["volumes"]["assumed_area"]["fa"], 1e-12)
                                             for v in vols])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scens", default="S1,S2,S3,S4")
    ap.add_argument("--masks", default="M1,M2,M3,M4")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--times", default="0,300,600,900")
    ap.add_argument("--n-mc", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "verify_1127", "model_consistency_v2"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(1127)
    scens = [s for s in args.scens.split(",") if s]
    masks = [m for m in args.masks.split(",") if m]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    times = [float(t) for t in args.times.split(",") if t]

    res = {"constants": {"c_det": C_DET, "sigma_n": SIGMA_N, "rho": RHO, "eps": EPS,
                         "c_where_real_equals_rho": C_RHO, "c_where_real_equals_eps": C_EPS},
           "source_audit": source_audit()}
    res["controlled"] = controlled(scens, seeds, times, args.n_mc, rng)
    res["controlled_summary"] = summarise(res["controlled"])
    res["measured"] = measured(masks, times, args.n_mc, rng)
    res["measured_summary"] = summarise(res["measured"])
    res["informative"] = informative_share()

    with open(os.path.join(args.out, "audit_v2.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.join(args.out, "bins_controlled.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "lo", "hi", "cells", "area_share", "p_measured", "p_analytic", "p_assumed"])
        for k, v in res["controlled"].items():
            for b in v["bins"]:
                w.writerow([k, b["lo"], b["hi"], b["cells"], b.get("area_share", ""),
                            b["p_measured"], b["p_analytic"], b["p_assumed"]])
    with open(os.path.join(args.out, "bins_measured.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "lo", "hi", "cells", "area_share", "p_measured", "p_analytic", "p_assumed"])
        for k, v in res["measured"].items():
            for b in v["bins"]:
                w.writerow([k, b["lo"], b["hi"], b["cells"], b.get("area_share", ""),
                            b["p_measured"], b["p_analytic"], b["p_assumed"]])

    print(json.dumps({"controlled_summary": res["controlled_summary"],
                      "measured_summary": res["measured_summary"],
                      "informative": res["informative"]}, indent=1))
    print("source audit hits:", len(res["source_audit"]))
    for h in res["source_audit"]:
        print("  %-34s:%-4d %s" % (h["file"], h["line"], h["text"]))
    print("saved", args.out)


if __name__ == "__main__":
    main()
