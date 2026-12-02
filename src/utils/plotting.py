"""绘图工具。"""
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict


def plot_results_bar(summary: Dict, save_path: str = None):
    """画各方法在各场景下的 T90 柱状图。"""
    methods = list(summary.keys())
    t90_means = [summary[m]["t90"]["mean"] for m in methods]
    t90_stds = [summary[m]["t90"]["std"] for m in methods]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(methods))
    ax.bar(x, t90_means, yerr=t90_stds, capsize=5, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=30, ha="right")
    ax.set_ylabel("Time to 90% Coverage (s)")
    ax.set_title("T90 Comparison Across Methods")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_uncertainty_decay(unc_history: List[float],
                           sample_counts: List[int],
                           save_path: str = None):
    """画 GP 后验不确定度随采样点数衰减曲线。"""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sample_counts, unc_history, "o-")
    ax.set_xlabel("Number of Samples")
    ax.set_ylabel("Mean GP Posterior Std")
    ax.set_title("GP Uncertainty Decay")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_trajectory(usvs, grid, spill, t: float = 0.0,
                    save_path: str = None):
    """画代表性轨迹快照。"""
    fig, ax = plt.subplots(figsize=(8, 8))

    # 真实油膜
    field = spill.concentration_field(grid, t)
    extent = [0, grid.width, 0, grid.height]
    ax.imshow(field, extent=extent, origin="lower", cmap="YlOrRd",
              alpha=0.5)

    # USV 位置
    for usv in usvs:
        ax.plot(usv.x, usv.y, "bo", markersize=8)
        if usv.target:
            ax.plot([usv.x, usv.target[0]], [usv.y, usv.target[1]],
                    "b--", alpha=0.5)

    # 通信连线
    for i in range(len(usvs)):
        for j in range(i + 1, len(usvs)):
            d = usvs[i].distance_to(usvs[j].x, usvs[j].y)
            if d <= usvs[i].R_c:
                ax.plot([usvs[i].x, usvs[j].x],
                        [usvs[i].y, usvs[j].y],
                        "g-", alpha=0.3, linewidth=1)

    ax.set_xlim(0, grid.width)
    ax.set_ylim(0, grid.height)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"USV Swarm Trajectory (t={t:.0f}s)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()
