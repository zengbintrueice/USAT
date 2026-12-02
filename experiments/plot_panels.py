"""Panel figures, four panels each, one claim per figure.

p1  accuracy landscape   (a),(b) crossed heat maps  (c) run matrix  (d) sweep bands
p2  the belief           (a) lattice rounds (b) occupancy (c) transect (d) traces
p3  against baselines     (a) radar  (b) error-effort plane  (c) template heat map
                          (d) the measured field scene
"""
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6,
                     "figure.dpi": 300, "savefig.bbox": "tight",
                     "pdf.fonttype": 42, "axes.titlesize": 8,
                     "axes.labelsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 6.5})
RED, BLUE, GREY = "#c8442b", "#1f6f8b", "#2f6b4f"
CMAP = LinearSegmentedColormap.from_list("err", ["#fbf7ee", "#f7c99b", "#e07a35", "#8d1b1b"])
CMAPR = "magma_r"


def tag(ax, s, dx=-0.12, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="top", ha="left")


def p1():
    g = pd.concat([pd.read_csv(f) for f in
                   sorted(glob.glob(os.path.join(ROOT, "results/fig2/grid/*.csv")))])
    fresh = pd.read_csv(os.path.join(ROOT, "results/redo8/all_fresh.csv"))
    stale = pd.read_csv(os.path.join(ROOT, "results/redo8/all_stale.csv"))
    sw = pd.read_csv(os.path.join(ROOT, "results/sweep_all.csv"))

    fig = plt.figure(figsize=(7.0, 4.7))
    gs = GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.30,
                  left=0.09, right=0.925, top=0.93, bottom=0.085)

    offs = sorted(g.prior_offset.unique())
    flows = sorted(g.flow_scale.unique())
    for k, (col, unit) in enumerate([("deployment_error", "deployment"),
                                     ("e_delta", "displacement")]):
        ax = fig.add_subplot(gs[0, k])
        m = np.array([[np.nanmedian(g[(g.flow_scale == f) & (g.prior_offset == o)][col].astype(float))
                       for o in offs] for f in flows])
        im = ax.imshow(m, origin="lower", cmap=CMAPR, aspect="auto")
        ax.set_xticks(range(len(offs))); ax.set_xticklabels([f"{int(o)}" for o in offs])
        ax.set_yticks(range(len(flows))); ax.set_yticklabels([f"{f:.2f}" for f in flows])
        ax.set_xlabel("prior offset (m)")
        if k == 0:
            ax.set_ylabel("current scale")
        vmax = float(np.nanmax(m))
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=6.4,
                        color="white" if m[i, j] > 0.60 * vmax else "#1a1a1a")
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05,
                          pad=0.22, aspect=28)
        cb.set_label(f"{unit} error (m)", fontsize=6.0, labelpad=9)
        cb.ax.tick_params(labelsize=5.5, length=2, pad=1)
        tag(ax, f"({chr(97+k)})")

    ax = fig.add_subplot(gs[1, 0])
    mat, labels = [], []
    for t, df in (("fresh", fresh), ("stale", stale)):
        for m_ in ["M1", "M2", "M3", "M4"]:
            d = df[(df.method == "ADD") & (df.scenario == m_)].sort_values("seed")
            mat.append(list(d.deployment_error.values)); labels.append(f"{t[0].upper()}${m_}$")
    mat = np.asarray(mat, float)
    im = ax.imshow(mat, aspect="auto", cmap=CMAP, vmin=20, vmax=200)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=6.6)
    ax.tick_params(axis="y", pad=1)
    ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels(range(mat.shape[1]))
    ax.set_xlabel("seed")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.2,
                    color="white" if v > 140 else "#1a1a1a")
    ax.axhline(3.5, color="white", lw=2.4)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05,
                      pad=0.30, aspect=24)
    cb.set_label("error (m)", fontsize=6.0, labelpad=9)
    cb.ax.tick_params(labelsize=5.5, length=2, pad=1)
    tag(ax, "(c)", dx=-0.15, dy=1.10)

    sub = gs[1, 1].subgridspec(2, 1, hspace=0.40)
    styles = {"ADD": dict(c=RED, ls="-", mk="o", lb="ADD"),
              "B1_Greedy": dict(c=GREY, ls="--", mk="s", lb="B1 greedy"),
              "B5_Oracle": dict(c=BLUE, ls=":", mk="D", lb="B5 oracle"),
              "B3_APF": dict(c="#a98b6a", ls="-.", mk="^", lb="B3 coverage")}
    for k, (panel, xl) in enumerate([("offset", "prior offset (m)"),
                                     ("flow", "current scale")]):
        ax = fig.add_subplot(sub[k])
        for m_, st in styles.items():
            d = sw[(sw.method == m_) & (sw.panel == panel)]
            if not len(d):
                continue
            s_ = d.groupby("x").deployment_error.agg(["mean", "std", "count"]).sort_index()
            e = s_["std"].fillna(0) / np.sqrt(s_["count"].clip(lower=1))
            ax.plot(s_.index, s_["mean"], color=st["c"], ls=st["ls"], marker=st["mk"],
                    ms=3.0, lw=1.0, label=st["lb"], zorder=3)
            ax.fill_between(s_.index, s_["mean"] - e, s_["mean"] + e, color=st["c"],
                            alpha=0.16, lw=0, zorder=1)
        ax.set_xlabel(xl if k else "", fontsize=7)
        ax.grid(alpha=0.25, lw=0.4)
        ax.tick_params(labelsize=6.4)
        ax.set_ylabel("error (m)", fontsize=7)
        ax.set_title(f"{panel} sweep", fontsize=6.6, pad=2, loc="left")
        if k == 0:
            ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.9,
                      handletextpad=0.3, columnspacing=0.7)
            tag(ax, "(d)", dx=-0.11, dy=1.14)
    fig.savefig(os.path.join(OUT, "fig_p1_landscape.pdf"))
    plt.close(fig)


def p2():
    snaps = [np.load(f) for f in
             sorted(glob.glob(os.path.join(ROOT, "results/fig2/dump/*.npz")))]
    K = len(snaps[0]["w"]); side = int(round(np.sqrt(K)))
    step = float(np.min(np.diff(np.unique(snaps[0]["off"][:, 0])))); half = step * (side - 1) / 2

    fig = plt.figure(figsize=(7.0, 4.5))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.28,
                  left=0.075, right=0.93, top=0.92, bottom=0.10)

    sub = gs[0, 0].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.10], wspace=0.30)
    strip_ax = []
    for k, d in enumerate(snaps[:3]):
        ax = fig.add_subplot(sub[k])
        w = d["w"].reshape(side, side)
        # One shared log scale for all three rounds: with a per-panel linear
        # scale the surviving alternatives sit two decades below the mode and
        # vanish, so every round looks like a single bright cell.
        ax.imshow(w, cmap="magma", origin="lower",
                  norm=matplotlib.colors.LogNorm(vmin=1e-3, vmax=1.0),
                  extent=[-half, half, -half, half])
        ax.plot(0, 0, marker="s", ms=5.0, mfc="none", mec="#57e0ea", mew=1.1)
        ax.set_xlabel("$d_x$ (m)", fontsize=6.4)
        ax.tick_params(labelsize=6)
        if k == 0:
            ax.set_ylabel("$d_y$ (m)", fontsize=6.4)
        else:
            ax.tick_params(labelleft=False)
        H = -np.sum(w[w > 0] * np.log(w[w > 0]))
        alive = int((w > 1e-3).sum())
        ax.set_title(f"r{k+1}: $H$ {H:.2f}, {alive} left", fontsize=6.0, pad=2)
        if k == 0:
            tag(ax, "(a)", dx=-0.44, dy=1.30)
        strip_ax.append(ax)
    cax = fig.add_subplot(sub[3])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.LogNorm(vmin=1e-3, vmax=1.0), cmap="magma"), cax=cax)
    cb.set_label("posterior", fontsize=5.6, labelpad=2.0)
    cb.ax.tick_params(labelsize=5.2, length=1.6, pad=1.2)
    cax.set_box_aspect(6.0)

    d = snaps[-1]
    ax = fig.add_subplot(gs[0, 1])
    ys, xs = np.where(d["truth"] > 0.2)
    pad = int(0.35 * max(ys.max() - ys.min(), xs.max() - xs.min()))
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, d["b"].shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, d["b"].shape[1])
    bcr = d["b"][y0:y1, x0:x1]; tcr = d["truth"][y0:y1, x0:x1]
    im = ax.imshow(bcr, cmap="magma", origin="lower", vmin=0, vmax=1)
    ax.contour((tcr > 0.2).astype(float), levels=[0.5], colors="#57e0ea", linewidths=0.9)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("occupancy belief $b(\\mathbf{c})$ at the stop", fontsize=7, pad=3)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.06, aspect=22)
    cb.ax.tick_params(labelsize=5.5, length=2); cb.set_label("$b$", fontsize=6, labelpad=1)
    tag(ax, "(b)", dx=-0.20, dy=1.18)

    ax = fig.add_subplot(gs[1, 0])
    mid = d["b"].shape[0] // 2
    ax.fill_between(np.arange(d["b"].shape[1]), 0, d["b"][mid], color=RED, alpha=0.25, lw=0)
    ax.plot(d["b"][mid], color=RED, lw=1.1)
    ax.step(np.arange(d["b"].shape[1]), (d["truth"][mid] > 0.2).astype(float),
            color=BLUE, lw=1.1, ls="--", where="mid")
    ax.set_xlabel("cell index", fontsize=7)
    ax.set_ylabel("probability of oil", fontsize=7)
    ax.set_ylim(-0.05, 1.12); ax.grid(alpha=0.25, lw=0.4)
    ax.text(0.35, 0.86, "belief $b$", color=RED, fontsize=6.2, transform=ax.transAxes)
    ax.text(0.35, 0.74, "truth footprint", color=BLUE, fontsize=6.2, transform=ax.transAxes)
    ax.set_title("one transect through the middle", fontsize=7, pad=3)
    tag(ax, "(c)")

    ax = fig.add_subplot(gs[1, 1])
    for f in sorted(glob.glob(os.path.join(ROOT, "results/fig2/trace_v2/*_M?.csv"))):
        tg = os.path.basename(f)[:-4]; reg, _ = tg.split("_")
        off = float(pd.read_csv(f).iloc[0].prior_offset)
        d = os.path.join(ROOT, "results/fig2/trace_v2", tg)
        sn = [np.load(x) for x in sorted(glob.glob(os.path.join(d, "t*.npz")))]
        Ds = [np.linalg.norm(s["off"][int(np.argmax(s["w"]))] - np.array([-off, 0.0]))
              for s in sn]
        fin = np.load(os.path.join(d, "final.npz"))
        Df = np.linalg.norm(fin["off"][int(np.argmax(fin["w"]))] - np.array([-off, 0.0]))
        c = RED if reg == "stale" else BLUE
        ax.plot(np.arange(1, len(Ds) + 1), Ds, color=c, lw=1.0, marker="o",
                ms=2.8, alpha=0.9)
        ax.plot([len(Ds) + 1], [Df], ls="none", marker="s", ms=3.2, mfc="none",
                mec=c, mew=0.8)
    ax.set_xlabel("re-planning round", fontsize=7)
    ax.set_ylabel("mode-to-truth (m)", fontsize=7)
    ax.grid(alpha=0.25, lw=0.4)
    ax.plot([], [], color=GREY, lw=0, marker="o", ms=2.8, label="end of a round")
    ax.plot([], [], color=GREY, lw=0, marker="s", ms=3.2, mfc="none", label="at deployment")
    ax.set_ylim(-30, 680)
    ax.legend(loc="center left", frameon=False, fontsize=5.8, handletextpad=0.3)
    ax.set_title("eight missions, one seed each", fontsize=7, pad=3)
    tag(ax, "(d)")

    fig.savefig(os.path.join(OUT, "fig_p2_belief.pdf"))
    plt.close(fig)


def p3():
    fresh = pd.read_csv(os.path.join(ROOT, "results/redo8/all_fresh.csv"))
    stale = pd.read_csv(os.path.join(ROOT, "results/redo8/all_stale.csv"))

    fig = plt.figure(figsize=(7.0, 5.1))
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.34,
                  left=0.075, right=0.92, top=0.79, bottom=0.11,
                  height_ratios=[0.95, 1.0])

    methods = ["ADD", "B5p_ADD_Oracle", "B1_Greedy", "B2_Converge", "B3_APF"]
    names = {"ADD": "ADD", "B5p_ADD_Oracle": "B5$'$", "B1_Greedy": "B1",
             "B2_Converge": "B2", "B3_APF": "B3"}
    cols = {"ADD": RED, "B5p_ADD_Oracle": BLUE, "B1_Greedy": GREY,
            "B2_Converge": "#6f5b7e", "B3_APF": "#a98b6a"}
    axes_d = [("median error", "deployment_error", np.median),
              ("worst error", "deployment_error", np.max),
              ("rounds", "n_comm_rounds", np.mean),
              ("travel", "total_distance", np.mean),
              ("mission time", "t90", np.mean)]
    vals = {}
    for m_ in methods:
        vals[m_] = np.array([fn(pd.concat([fresh[fresh.method == m_][c],
                                           stale[stale.method == m_][c]]).astype(float).values)
                             for _, c, fn in axes_d])
    nmax = np.vstack([vals[m_] for m_ in methods]).max(axis=0)
    ang = np.linspace(0, 2 * np.pi, len(axes_d), endpoint=False)
    ax = fig.add_subplot(gs[0, 0], polar=True)
    for m_ in methods:
        s = 1.0 - vals[m_] / nmax
        ax.plot(np.r_[ang, ang[0]], np.r_[s, s[0]], color=cols[m_], lw=1.1, marker="o",
                ms=2.6, label=names[m_])
    ax.set_xticks(ang); ax.set_xticklabels([a[0] for a in axes_d], fontsize=6.2)
    ax.tick_params(axis="x", pad=2)
    ax.set_yticklabels([]); ax.set_ylim(0, 1.55)
    hd, lb = ax.get_legend_handles_labels()
    ax.legend(hd, lb, loc="upper center", bbox_to_anchor=(0.5, 1.38), ncol=5,
              frameon=False, fontsize=5.8, columnspacing=0.9, handletextpad=0.3)
    tag(ax, "(a)", dx=-0.30, dy=1.34)

    ax = fig.add_subplot(gs[0, 1])
    for m_ in methods:
        pts = []
        for reg, df in (("fresh", fresh), ("stale", stale)):
            e = float(np.median(df[df.method == m_].deployment_error.astype(float)))
            x = float(np.median(df[df.method == m_].total_distance.astype(float))) / 1000.0
            pts.append((x, e, float(np.median(df[df.method == m_].t90.astype(float)))))
        (x0, e0, t0), (x1, e1, t1) = pts
        ax.annotate("", xy=(x1, e1), xytext=(x0, e0),
                    arrowprops=dict(arrowstyle="-|>", color=cols[m_], lw=0.8,
                                    shrinkA=5, shrinkB=5, alpha=0.85), zorder=2)
        ax.scatter([x0], [e0], s=26 + t0 / 20, facecolor=cols[m_], edgecolor="white", lw=0.5, zorder=3)
        ax.scatter([x1], [e1], s=26 + t1 / 20, facecolor="white", edgecolor=cols[m_], lw=1.0, zorder=3)
        ax.annotate(names[m_], (x0, e0), textcoords="offset points",
                    xytext={"B5p_ADD_Oracle": (5, 6), "B2_Converge": (7, -7),
                            "ADD": (6, 5), "B1_Greedy": (7, 4), "B3_APF": (5, 5)}[m_],
                    fontsize=6.0, color=cols[m_])
    ax.set_xlabel("median travel (km)"); ax.set_ylabel("median error (m)", labelpad=2)
    ax.set_ylim(20, 800); ax.set_xlim(0.5, 10.3)
    ax.grid(alpha=0.25, lw=0.4)
    ax.scatter([], [], marker="o", facecolor=GREY, edgecolor="white", s=26, label="fresh")
    ax.scatter([], [], marker="o", facecolor="white", edgecolor=GREY, s=26, label="stale")
    ax.legend(frameon=False, loc="upper left", handletextpad=0.2, borderpad=0.2)
    tag(ax, "(b)", dx=-0.22, dy=1.12)

    ax = fig.add_subplot(gs[1, 0])
    conds = ["none", "threshold", "occlude"]
    cnames = ["exact", "eroded", "occluded"]
    tpl = {}
    for reg in ("fresh", "stale"):
        for c in conds:
            d = pd.read_csv(os.path.join(ROOT, f"results/redo7/tpl2_{reg}_{c}.csv"))
            tpl[(reg, c)] = [np.median(d[d.method == m_].deployment_error.astype(float))
                             for m_ in ["ADD", "B1_Greedy", "B3_APF", "B5p_ADD_Oracle"]]
    rows = [(r, c) for r in ("fresh", "stale") for c in conds]
    mm = np.array([tpl[(r, c)] for r, c in rows])
    im = ax.imshow(mm, cmap=CMAP, aspect="auto", vmin=30, vmax=520)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{'F' if r == 'fresh' else 'S'}, {'exact' if c == 'none' else cnames[conds.index(c)]}"
                        for r, c in rows], fontsize=6.2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([names[m_] for m_ in ["ADD", "B1_Greedy", "B3_APF", "B5p_ADD_Oracle"]], fontsize=6.6)
    for i in range(mm.shape[0]):
        for j in range(mm.shape[1]):
            ax.text(j, i, f"{mm[i, j]:.0f}", ha="center", va="center", fontsize=6.2,
                    color="white" if mm[i, j] > 300 else "#1a1a1a")
    ax.axhline(2.5, color="white", lw=2.4)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.12, aspect=22)
    cb.set_label("error (m)", fontsize=6.0, labelpad=1)
    cb.ax.tick_params(labelsize=5.5, length=2, pad=1)
    ax.set_title("template degraded, three seeds", fontsize=7, pad=3)
    tag(ax, "(c)", dx=-0.16, dy=1.12)

    ax = fig.add_subplot(gs[1, 1])
    # Read the seven medians instead of hardcoding them, so the panel can never
    # drift away from the archived runs behind tab:real again.
    real = os.path.join(ROOT, "results/real_field/stage1/real")

    def seed_median(pattern):
        vals = []
        for f in sorted(glob.glob(os.path.join(real, pattern))):
            vals.append(float(pd.read_csv(f).deployment_error.astype(float).median()))
        assert vals, pattern
        return float(np.median(vals))

    def run_median(path):
        d = pd.read_csv(os.path.join(ROOT, path))
        return float(d[d.method == "ADD"].deployment_error.astype(float).median())

    field = [("ADD", run_median("results/repro_check/fc_count07_20261121.csv"), RED),
             ("spread stop", run_median("results/repro_check/fc_entropy_20261124.csv"), "#b07c5c"),
             ("B5$'$", seed_median("b5p_v2/s*.csv"), BLUE),
             ("B1", seed_median("baselines/B1_Greedy_s*.csv"), "#8d8d8d"),
             ("B2", seed_median("baselines/B2_Converge_s*.csv"), "#8d8d8d"),
             ("B3", seed_median("baselines/B3_APF_s*.csv"), "#8d8d8d"),
             ("B5", seed_median("baselines/B5_Oracle_s*.csv"), "#8d8d8d")]
    ypos = np.arange(len(field))[::-1]
    for yp, (lab, v, c) in zip(ypos, field):
        ax.barh(yp, v, height=0.62, color=c, alpha=0.92, zorder=3)
        ax.text(v * 1.06, yp, f"{v:.0f}", va="center", fontsize=6.4, color="#1a1a1a")
    ax.set_yticks(ypos); ax.set_yticklabels([f[0] for f in field], fontsize=6.8)
    ax.set_xscale("log"); ax.set_xlim(5, 1400)
    ax.set_xlabel("median deployment error (m)", fontsize=7)
    ax.axvline(150, color=GREY, ls=":", lw=0.8)
    ax.grid(alpha=0.22, lw=0.35, axis="x")
    ax.set_title("measured slick, Sentinel-1 scene", fontsize=7, pad=3)
    tag(ax, "(d)", dx=-0.16, dy=1.12)

    fig.savefig(os.path.join(OUT, "fig_p3_methods.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    p1(); p2(); p3()
    print("wrote panel figures to", OUT)
