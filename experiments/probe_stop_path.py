"""Bisect the three redo7 seeds that the current build does not reproduce.

The archived rows differ from the current ones only in stopping time / rounds,
never in which node the fleet commits to.  The candidates are the two switches
that moved after 2026-11-13: the provenance filter on the contradiction count
(ADD_CONTEST_ONLY, default 0) and the repeat-sample discount (ADD_DEDUP, default
1.0 on the controlled scenes).  Each combination is run on the three seeds that
disagree, at the speed the archived matrix used (VMAX=2).

Usage
-----
    python experiments/probe_stop_path.py
"""
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "real_field", "probe_1124")

CASES = [
    ("M3", "fresh", 0),
    ("M1", "stale", 0),
    ("M1", "fresh", 4),
]
COMBOS = {
    "default": {},
    "contest_only": {"ADD_CONTEST_ONLY": "1"},
    "dedup03": {"ADD_DEDUP": "0.3"},
    "contest_dedup": {"ADD_CONTEST_ONLY": "1", "ADD_DEDUP": "0.3"},
    "deploy_mean": {"ADD_DEPLOY": "mean"},
    "contest_mean": {"ADD_CONTEST_ONLY": "1", "ADD_DEPLOY": "mean"},
    "flat_guard": {"ADD_FLAT_GUARD": "1"},
}


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for mask, reg, seed in CASES:
        tag = f"{mask}_{reg}_s{seed}"
        for combo, extra in COMBOS.items():
            env = dict(os.environ)
            for k in ("ADD_CONTEST_ONLY", "ADD_DEDUP", "ADD_DUMP_DIR",
                      "MATRIX", "SWEEP", "ONLY_ADD"):
                env.pop(k, None)
            fcsv = os.path.join(OUT, f"{tag}_{combo}.csv")
            env.update({
                "SCEN": mask, "PRIOR_REGIME": reg, "VMAX": "2", "ADD": "1",
                "METHODS": "ADD", "SEED0": str(seed), "OUT_CSV": fcsv,
            })
            env.update(extra)
            print(f"--- {tag} [{combo}] ---", flush=True)
            subprocess.run([sys.executable, os.path.join(HERE, "run_real_field.py"), "1"],
                           cwd=ROOT, env=env, check=True)

            r = pd.read_csv(fcsv)
            r = r[r.method == "ADD"].iloc[-1]
            rows.append({
                "case": tag, "mask": mask, "regime": reg, "seed": seed,
                "combo": combo,
                "deployment_error": round(r.deployment_error, 2),
                "t90": r.t90, "rounds": r.n_comm_rounds,
                "samples": r.n_samples, "contra": r.get("n_contra", None),
                "e_delta": round(r.e_delta, 2), "mode": r.offset_mode,
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "probe_summary.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
