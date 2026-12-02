"""Regenerate the belief traces behind fig:belief panel (d).

One ADD mission per (regime, mask) at seed 0, with a posterior snapshot after
every re-planning round plus one after the deployment transit.  Writes

    results/fig2/trace_v2/<regime>_<mask>/t####.npz, final.npz
    results/fig2/trace_v2/traces.csv

Usage
-----
    python experiments/run_fig2_traces.py
"""
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "fig2", "trace_v2")
MASKS = ["M1", "M2", "M3", "M4"]
REGIMES = ["fresh", "stale"]


def main():
    rows = []
    for reg in REGIMES:
        for mask in MASKS:
            tag = f"{reg}_{mask}"
            ddir = os.path.join(OUT, tag)
            fcsv = os.path.join(OUT, f"{tag}.csv")
            os.makedirs(ddir, exist_ok=True)
            if os.path.exists(fcsv):
                os.remove(fcsv)
            env = dict(os.environ)
            env.update({
                "SCEN": mask,
                "PRIOR_REGIME": reg,
                "ONLY_ADD": "1",
                "ADD": "1",
                "METHODS": "ADD",
                # The controlled scenes run at 2 m/s (release README); the
                # config default of 1.5 m/s belongs to no archived run.
                "VMAX": "2",
                "SEED0": "0",
                "OUT_CSV": fcsv,
                "ADD_DUMP_DIR": ddir,
            })
            print(f"--- {tag} ---", flush=True)
            subprocess.run([sys.executable, os.path.join(HERE, "run_real_field.py"), "1"],
                           cwd=ROOT, env=env, check=True)
            row = pd.read_csv(fcsv).iloc[0]
            rows.append(row)

    all_rows = os.path.join(OUT, "traces.csv")
    pd.DataFrame(rows).to_csv(all_rows, index=False)
    print(f"\n{len(rows)} traces -> {all_rows}")

    sys.path.insert(0, ROOT)
    from src.utils.provenance import write_manifest
    write_manifest(OUT, "fig2_traces",
                   note="seed 0, one ADD mission per regime x mask, "
                        "round dumps plus final deployment dump",
                   extra={"cells": [f"{r}_{m}" for r in REGIMES for m in MASKS]})


if __name__ == "__main__":
    main()
