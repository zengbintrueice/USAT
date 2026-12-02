"""Belief portrait: how the posterior over displacements is resolved.

Panel (a): the lattice belief at each re-planning round of one mission, with
the true displacement marked. Panel (b): the occupancy belief at the stopping
time against the true footprint. Panel (c): one row through the middle of the
domain, where the belief is read against the truth.
"""
import os, glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
DUMP = os.path.join(ROOT, "results", "fig2", "dump")
OUT = os.path.join(ROOT, "paper", "figures", "fig_belief.pdf")

plt.rcParams.update({"font.size": 8, "figure.dpi": 300,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})

snaps = [np.load(f) for f in sorted(glob.glob(os.path.join(DUMP, "*.npz")))]
K = len(snaps[0]["w"])
n_side = int(round(np.sqrt(K)))
step = float(np.min(np.diff(np.unique(snaps[0]["off"][:, 0]))))
half = step * (n_side - 1) / 2.0
truth = (-float(snaps[0]["off"][int(np.argmax(snaps[0]["w"]))][0]) * 0 +
         float(snaps[0].get("truth_off", np.nan)) if False else None)

# the true displacement of this run is recorded in the csv of the same build
import csv
row = list(csv.DictReader(open(os.path.join(ROOT, "results", "fig2", "m1_fresh.csv"))))[0]

fig = plt.figure(figsize=(7.0, 4.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.2], hspace=0.58, wspace=0.34)

for k, d in enumerate(snaps):
    ax = fig.add_subplot(gs[0, k])
    w = d["w"].reshape(n_side, n_side)
    im = ax.imshow(w, cmap="magma", origin="lower", vmin=0,
                   vmax=max(float(w.max()), 1e-9),
                   extent=[-half, half, -half, half])
    ax.plot(0, 0, marker="s", ms=7, mfc="none", mec="#57e0ea", mew=1.3)
    ax.set_xlabel("$d_x$ (m)", fontsize=7)
    if k == 0:
        ax.set_ylabel("$d_y$ (m)", fontsize=7)
    ax.set_title(f"round {k+1}, $t$ = {d['t']:.0f} s\n"
                 f"max $w$ = {w.max():.2f},  $H$ = "
                 f"{-np.sum(w[w>0]*np.log(w[w>0])):.2f} nats", fontsize=6.8, pad=4)
cb = fig.colorbar(im, ax=fig.get_axes()[:len(snaps)], fraction=0.02,
                  pad=0.01, shrink=0.7, aspect=18)
cb.set_label("posterior weight", fontsize=6.5)
cb.ax.tick_params(labelsize=6)

d = snaps[-1]
ax = fig.add_subplot(gs[1, :2])
b = d["b"]
im2 = ax.imshow(b, cmap="magma", origin="lower", vmin=0, vmax=1)
ax.contour((d["truth"] > 0.2).astype(float), levels=[0.5],
           colors="#57e0ea", linewidths=1.0)
ax.set_xticks([]); ax.set_yticks([])
ax.set_title("occupancy belief $b(\\mathbf{c})$ at the stopping time\n"
             "cyan: edge of the true footprint", fontsize=7, pad=4)
cb2 = fig.colorbar(im2, ax=ax, orientation="horizontal", fraction=0.05,
                   pad=0.06, aspect=28)
cb2.set_label("$b(\\mathbf{c})$", fontsize=6.5)
cb2.ax.tick_params(labelsize=6)

ax3 = fig.add_subplot(gs[1, 2:])
mid = b.shape[0] // 2
ax3.fill_between(np.arange(b.shape[1]), 0, b[mid], color="#c8442b",
                 alpha=0.30, lw=0, label="belief $b$")
ax3.plot(b[mid], color="#c8442b", lw=1.0)
ax3.step(np.arange(b.shape[1]), (d["truth"][mid] > 0.2).astype(float),
         color="#1f6f8b", lw=1.0, ls="--", where="mid",
         label="truth footprint")
ax3.set_xlabel("cell index through the middle of the domain", fontsize=7)
ax3.set_ylabel("probability of oil", fontsize=7)
ax3.set_xlim(0, b.shape[1] - 1); ax3.set_ylim(-0.05, 1.05)
ax3.legend(fontsize=7, frameon=False, loc="upper right")
ax3.grid(alpha=0.25, lw=0.4)
ax3.set_title(f"one transect; deployment error {float(row['deployment_error']):.0f} m",
              fontsize=7, pad=4)

fig.savefig(OUT)
print("wrote", OUT, "panels:", len(snaps))
