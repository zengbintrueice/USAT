"""Which count did the archived matrix stop on?

Runs the whole ADD matrix (four masks, five seeds) for one regime under the two
provenance conventions for the contradiction count:

    unfiltered  every disagreement with the leader counts (ADD_CONTEST_ONLY=0,
                the current default)
    contested   only samples taken where the surviving hypotheses disagree
                (ADD_CONTEST_ONLY=1)

and prints rounds, search samples and mission time against the archived rows.

Usage
-----
    python experiments/probe_regime_counts.py fresh
    python experiments/probe_regime_counts.py stale
"""
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "real_field", "probe_1124")
VARIANTS = {"unfiltered": "0", "contested": "1"}
MASKS = ["M1", "M2", "M3", "M4"]
SEEDS = 5


def main():
    reg = sys.argv[1] if len(sys.argv) > 1 else "stale"
    os.makedirs(OUT, exist_ok=True)
    for name, flag in VARIANTS.items():
        env = dict(os.environ)
        for k in ("SCEN", "ADD_CONTEST_ONLY", "ADD_DEDUP", "ADD_DUMP_DIR",
                  "MATRIX", "SWEEP", "ONLY_ADD", "SEED0", "VMAX"):
            env.pop(k, None)
        fcsv = os.path.join(OUT, f"regime_{reg}_{name}.csv")
        env.update({
            "SCEN": ",".join(MASKS), "PRIOR_REGIME": reg, "VMAX": "2",
            "ADD": "1", "METHODS": "ADD", "SEED0": "0", "OUT_CSV": fcsv,
            "ADD_CONTEST_ONLY": flag,
        })
        print(f"--- {reg} [{name}] ---", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, "run_real_field.py"),
                        str(SEEDS)], cwd=ROOT, env=env, check=True)

    arch = pd.read_csv(os.path.join(ROOT, "results", "redo7", f"all_{reg}.csv"))
    arch = arch[arch.method == "ADD"].set_index(["scenario", "seed"])
    for name in VARIANTS:
        cur = pd.read_csv(os.path.join(OUT, f"regime_{reg}_{name}.csv"))
        cur = cur[cur.method == "ADD"].set_index(["scenario", "seed"])
        j = arch[["n_comm_rounds", "t90", "n_samples"]].join(
            cur[["n_comm_rounds", "t90", "n_samples"]],
            lsuffix="_a", rsuffix="_c")
        j["d_rounds"] = j.n_comm_rounds_c - j.n_comm_rounds_a
        j["d_t90"] = j.t90_c - j.t90_a
        print(f"\n== {reg} / {name} (c - a) ==")
        print(j.round(1).to_string())
        print("rounds identical: %d/%d   t90 within 5 s: %d/%d" % (
            (j.d_rounds == 0).sum(), len(j), (j.d_t90.abs() <= 5).sum(), len(j)))


if __name__ == "__main__":
    main()
