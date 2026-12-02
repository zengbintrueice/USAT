# ARCHIVED: this script studies the retired Ours_Online method. It is kept for the
# record only; the method is not part of the paper and must not be re-run.
"""单场景运行：跑所有方法，输出结果 CSV。"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import yaml
import numpy as np
import pandas as pd
from typing import List, Dict

from src.env.grid import EnvironmentGrid
from src.env.spill import OilSpill
from src.env.real_field import RealMaskField
from src.env.usv import USV
from src.gp.gp_field import GPField
from src.methods.b1_greedy import B1Greedy
from src.methods.b2_converge import B2Converge
from src.methods.b3_apf import B3APF
from src.methods.b4_static_k import B4StaticK
from src.methods.b5_oracle import B5Oracle
from src.methods.ours_online import OursOnline


def load_config():
    base = os.path.join(os.path.dirname(__file__), "..", "config")
    with open(os.path.join(base, "spill.yaml")) as f:
        spill_cfg = yaml.safe_load(f)
    with open(os.path.join(base, "prior.yaml")) as f:
        prior_cfg = yaml.safe_load(f)
    usv_name = os.environ.get("USV_CONFIG", "usv.yaml")
    with open(os.path.join(base, usv_name)) as f:
        usv_cfg = yaml.safe_load(f)
    with open(os.path.join(base, "scenario.yaml")) as f:
        scen_cfg = yaml.safe_load(f)
    return spill_cfg, prior_cfg, usv_cfg, scen_cfg


def build_env(scenario_name: str, seed: int = 42, overrides: Dict = None):
    """Build the simulation environment for one scenario.

    ``overrides`` allows the sensitivity study to replace selected scenario
    or solver parameters without duplicating the whole builder, e.g.
    {"c_comm": 100.0} or {"u_c": -1.0} or {"prior_offset": 450.0}.
    """
    overrides = overrides or {}
    np.random.seed(seed)
    spill_cfg, prior_cfg, usv_cfg, scen_cfg = load_config()

    # Uniform geometric scaling: every length in the problem (grid, slick,
    # prior, link radius, obstacles, starting box, kernel length scale, cost
    # scale) is multiplied by ``geom_scale`` while the number of cells and the
    # fleet size stay fixed. This is how the domain-size check is run, and it
    # keeps the ratio of every length to every other length unchanged.
    geom = float(overrides.get("geom_scale", 1.0))
    eff_cell = overrides.get("cell_size", usv_cfg["grid"]["cell_size"] * geom)

    # 栅格
    grid = EnvironmentGrid(
        M=usv_cfg["grid"]["M"],
        N=usv_cfg["grid"]["N"],
        cell_size=eff_cell,
    )
    for obs in usv_cfg["obstacles"]:
        grid.add_obstacle_rect(obs["x_min"] * geom, obs["x_max"] * geom,
                               obs["y_min"] * geom, obs["y_max"] * geom)
    grid.set_boundary(margin=2)

    # 油膜
    s = spill_cfg["spill"]
    sc = scen_cfg["scenarios"][scenario_name]
    u_c = overrides.get("u_c", sc["u_c"])
    D_x = overrides.get("D_x", sc["D_x"])
    D_y = overrides.get("D_y", sc["D_y"])
    max_time = overrides.get("max_time", scen_cfg["max_time"])
    # Diffusion is scaled separately: a length scale of 2 with the same
    # window needs D x 4, while a length scale of 2 with a window of 2 needs
    # D x 2. Callers set ``D_scale`` explicitly.
    d_scale = float(overrides.get("D_scale", 1.0))
    D_x, D_y = D_x * d_scale, D_y * d_scale
    blobs = []
    for blob in sc.get("blobs", ()):
        blobs.append({k: (v * geom if k in ("dx", "dy", "a", "b") else v)
                      for k, v in blob.items()})
    if "mask_key" in overrides:
        # Measured mode: real Sentinel-1 mask + real HF-radar transport.
        spill = RealMaskField(
            grid=grid,
            mask_key=overrides["mask_key"],
            hour=int(overrides.get("mask_hour", 12)),
            zoom=float(overrides.get("mask_zoom", 0.75)),
            x0=float(overrides.get("x0", 900.0)),
            y0=float(overrides.get("y0", 1000.0)),
            diffusion=float(overrides.get("diffusion", 0.5)),
            horizon=max_time,
        )
    else:
        spill = OilSpill(
        x0=overrides.get("x0", s["x0"] * geom),
        y0=overrides.get("y0", s["y0"] * geom), M=s["M"],
        sigma0=overrides.get("sigma0", s["sigma0"] * geom),
        D_x=D_x, D_y=D_y,
        u_c=u_c, v_c=0.0,
        shape=overrides.get("shape", sc.get("shape", s["shape"])),
        blobs=tuple(blobs),
        bimodal_offset_x=s["bimodal"]["offset_x"] * geom,
        bimodal_offset_y=s["bimodal"]["offset_y"] * geom,
        bimodal_weight=s["bimodal"]["weight"],
    )

    # USV
    usvs = []
    n = usv_cfg["usv"]["N"]
    for i in range(n):
        xr = overrides.get("init_x_range", [v * geom for v in usv_cfg["usv"]["init_x_range"]])
        yr = overrides.get("init_y_range", [v * geom for v in usv_cfg["usv"]["init_y_range"]])
        x = np.random.uniform(*xr)
        y = np.random.uniform(*yr)
        usvs.append(USV(
            id=i, x=x, y=y,
            v_max=usv_cfg["usv"]["v_max"],
            R_c=usv_cfg["usv"]["R_c"] * geom,
            e_prop=usv_cfg["usv"]["e_prop"],
        ))

    # GP
    gp = GPField(grid, init_variance=prior_cfg["prior"]["initial_variance"],
                 length_scale=200.0 * geom,
                 noise_std=usv_cfg["usv"]["sample_noise_std"])

    # Prior footprint: the area the fleet is currently searching. U(t) is
    # averaged over this region so that it decreases monotonically.
    if "prior_offset" in overrides:
        prior_offset_val = overrides["prior_offset"]
    else:
        prior_offset_val = sc.get("prior_offset", 0.0) * geom
    prior_dx = overrides.get("prior_offset_x", prior_offset_val)
    prior_dy = overrides.get("prior_offset_y", 0.0)
    cs = grid.cell_size
    cx_prior = 700.0 * geom + prior_dx
    cy_prior = 1000.0 * geom + prior_dy
    half = float(overrides.get("prior_half", 150.0 * geom))
    prior_mask = np.zeros((grid.M, grid.N), dtype=bool)
    j0 = max(0, int((cx_prior - half) / cs))
    j1 = min(grid.N, int((cx_prior + half) / cs))
    i0 = max(0, int((cy_prior - half) / cs))
    i1 = min(grid.M, int((cy_prior + half) / cs))
    prior_mask[i0:i1, j0:j1] = True

    # 公共配置
    config = {
        "max_time": max_time,
        "dt": scen_cfg["dt"] * geom,
        "c_comm": overrides.get("c_comm", 20.0),
        "alpha": overrides.get("alpha", 5.0),
        "rho": overrides.get("rho", 0.7),
        "sample_interval": usv_cfg["usv"]["sample_interval"] * geom,
        "u_threshold": 0.1,
        "u_ref": float(gp.init_std),
        "delta0": 300.0 * geom,
        "dt_round": 10.0 * geom,
        "prior_offset": prior_offset_val,
        "prior_offset_x": prior_dx,
        "prior_offset_y": prior_dy,
        "prior_mask": prior_mask,
        "trigger_dist": 80.0 * geom,
        "min_remaining_time": 80.0 * geom,
        "record_trace": overrides.get("record_trace", False),
        "debug": overrides.get("debug", False),
    }
    # Any override that is not mapped above is forwarded as-is, so that
    # method-level switches can be swept without editing this builder.
    for key, val in overrides.items():
        config.setdefault(key, val)

    return grid, spill, usvs, gp, config


def run_one(method_cls, scenario: str, seed: int, overrides: Dict = None) -> Dict:
    """Run one (method, scenario, seed) trial."""
    grid, spill, usvs, gp, config = build_env(scenario, seed, overrides)
    method = method_cls(grid, spill, usvs, gp, config)
    result = method.run()
    result["scenario"] = scenario
    result["seed"] = seed
    return result


def main():
    scenarios = ["S1", "S2", "S3", "S4"]
    methods = [B1Greedy, B2Converge, B3APF, B4StaticK, B5Oracle, OursOnline]
    n_seeds = 5  # 先跑 5 个种子验证

    all_results = []
    for scen in scenarios:
        for method_cls in methods:
            for seed in range(n_seeds):
                print(f"Running {scen} / {method_cls.name} / seed={seed}")
                try:
                    r = run_one(method_cls, scen, seed)
                    all_results.append(r)
                    print(f"  -> t90={r['t90']:.1f}s, dist={r['total_distance']:.0f}m")
                except Exception as e:
                    print(f"  -> ERROR: {e}")

    # 保存 CSV
    df = pd.DataFrame(all_results)
    out_path = os.path.join(os.path.dirname(__file__), "..",
                            "results", "raw", "results.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")
    print(df.groupby(["scenario", "method"])[
        ["t90", "total_distance", "n_comm_rounds"]
    ].mean().round(2))


if __name__ == "__main__":
    main()
