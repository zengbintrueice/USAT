"""L2 experiment: fleet deployment on measured slick masks with measured currents.

Each scenario pairs one real Sentinel-1 pixel mask (Zenodo 8346860) with one
real hourly HF-radar current field (UCSD Florida Strait).  The slick is
advected through the whole mission, so the fleet samples a raster that is
itself being transported by the observed flow.

Scenarios differ in the mask, in the radar hour (i.e. in the current speed)
and in how far the satellite prior is displaced from the true slick.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy import ndimage as ndi
import pandas as pd

from src.env.grid import EnvironmentGrid
from src.env.real_field import RealMaskField
from src.env.usv import USV
from src.gp.gp_field import GPField
from src.methods.b1_greedy import B1Greedy
from src.methods.b2_converge import B2Converge
from src.methods.b3_apf import B3APF
from src.methods.b4_static_k import B4StaticK
from src.methods.b5_oracle import B5Oracle
from src.methods.b6_drift_transit import B6DriftTransit
from src.methods.b7_sweep import B7Sweep
from src.methods.add_slick import ADDOnline, ADDOracle
from experiments.run_scenario import load_config

OUT = os.environ.get("OUT_CSV") or os.path.join(
    os.path.dirname(__file__), "..", "results", "real_field", "real_field.csv")
OUT = os.path.abspath(OUT)

def _current_integral(nc_path, t0, age, wind_path="", wind_k=0.0):
    """Displacement of the slick over the age of the satellite image.

    The simulator advects with the *interpolated* hourly field, so the reported
    offset has to come from the same integral.  Using a constant mean vector
    instead leaves a mismatch of a few hundred metres, and the truth then sits
    off the hypothesis manifold.
    """
    import xarray as xr
    ds = xr.open_dataset(nc_path)
    uo, vo = ds["uo"], ds["vo"]
    if "depth" in uo.dims:
        uo, vo = uo.isel(depth=0), vo.isel(depth=0)
    t = np.array([(np.datetime64(x) - np.datetime64("1970-01-01T00:00:00"))
                  / np.timedelta64(1, "s") for x in uo["time"].values], dtype=float)
    u = np.asarray(uo.values, float).reshape(len(t), -1).mean(axis=1)
    v = np.asarray(vo.values, float).reshape(len(t), -1).mean(axis=1)
    ds.close()
    grid = np.linspace(t0 - age, t0, 61)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    if wind_path and wind_k > 0 and os.path.exists(wind_path):
        dw = xr.open_dataset(wind_path)
        wu, wv = dw["eastward_wind"], dw["northward_wind"]
        tw = np.array([(np.datetime64(x) - np.datetime64("1970-01-01T00:00:00"))
                       / np.timedelta64(1, "s") for x in wu["time"].values], dtype=float)
        uw = np.asarray(wu.values, float).reshape(len(tw), -1).mean(axis=1)
        vw = np.asarray(wv.values, float).reshape(len(tw), -1).mean(axis=1)
        dw.close()
        ui = np.interp(grid, t, u) + wind_k * np.interp(grid, tw, uw)
        vi = np.interp(grid, t, v) + wind_k * np.interp(grid, tw, vw)
        return float(trapz(ui, grid)), float(trapz(vi, grid))
    return float(trapz(np.interp(grid, t, u), grid)), \
        float(trapz(np.interp(grid, t, v), grid))


SCALE_RUN = os.environ.get("SCALE_RUN", "0") == "1"
HORIZON = float(os.environ.get("HORIZON", "1800" if SCALE_RUN else "900"))
HALF = float(os.environ.get("ADD_HALF_PRIOR", "250"))
LENGTH_SCALE = 100.0  # satellite footprint radius: a 600 m box, as a real prior

# mask_key, radar hour, zoom, satellite prior displacement (m)
# Prior age is a controlled factor: a satellite pass a few hours old leaves
# the reported footprint several hundred metres behind the advected slick.
PRIOR_OFFSET = {"fresh": (0.0, 150.0, 200.0, 150.0),
                "stale": (400.0, 400.0, 500.0, 500.0)}
# Displace the reported footprint along minus the current instead of a fixed
# +x.  With this on, the injected offset is by construction the drift over the
# documented image age, so a drift model reproduces it exactly when the current
# product is right -- the condition under which the operational alternative is
# a fair competitor.
ALONG_CURRENT = os.environ.get("OFFSET_ALONG_CURRENT", "0") == "1"
# Unknown wind drift: the truth rides current + wind_vec while the fleet's
# current product carries the current only.  WIND_MAG is the 10 m wind speed and
# the drift coefficient is drawn per seed in [WIND_K_MIN, WIND_K_MAX].
WIND_MAG = float(os.environ.get("WIND_MAG", "0") or 0.0)
WIND_ANGLE = float(os.environ.get("WIND_ANGLE_DEG", "50"))
WIND_K_MIN = float(os.environ.get("WIND_K_MIN", "0.02"))
WIND_K_MAX = float(os.environ.get("WIND_K_MAX", "0.04"))
PRIOR_REGIME = os.environ.get("PRIOR_REGIME", "stale")
# Uniform override, used by the prior-age sweep: one offset for all four masks.
PRIOR_OFF_X = os.environ.get("PRIOR_OFF_X")
# How far the samples are allowed to pull the posterior away from the satellite
# footprint used as the GP mean function.  A fresh footprint leaves little room,
# a stale one leaves almost all of it.
PRIOR_MEAN = os.environ.get("PRIOR_MEAN", "1") == "1"
# Noise level assigned to the footprint once it is entered as virtual
# observations.  Small when the image is recent, large when it has aged and the
# slick has drifted away from the reported position.
PRIOR_SIGMA = {"fresh": float(os.environ.get("PRIOR_SIGMA_FRESH", 0.10)),
               "stale": float(os.environ.get("PRIOR_SIGMA_STALE", 0.90))}

SCENARIOS = {
    "M1": dict(mask_key="00555", mask_hour=22, mask_zoom=0.55,
               prior_offset=(float(PRIOR_OFF_X) if PRIOR_OFF_X else PRIOR_OFFSET[PRIOR_REGIME][0])),
    "M2": dict(mask_key="00423", mask_hour=20, mask_zoom=0.55,
               prior_offset=(float(PRIOR_OFF_X) if PRIOR_OFF_X else PRIOR_OFFSET[PRIOR_REGIME][1])),
    "M3": dict(mask_key="00554", mask_hour=15, mask_zoom=0.55,
               prior_offset=(float(PRIOR_OFF_X) if PRIOR_OFF_X else PRIOR_OFFSET[PRIOR_REGIME][2])),
    "M4": dict(mask_key="01224", mask_hour=16, mask_zoom=0.50,
               prior_offset=(float(PRIOR_OFF_X) if PRIOR_OFF_X else PRIOR_OFFSET[PRIOR_REGIME][3])),
}


VMAX_OVERRIDE = float(os.environ.get("VMAX", "0") or 0)
ADD_ACQ = os.environ.get("ADD_ACQ", "gini")
SCEN_FILTER = [s for s in os.environ.get("SCEN", "").split(",") if s]

# ---- Stage 1: real ground sample distance -------------------------------
# 2048 px masks at the documented 10 m/px = 20.48 km scenes.  An 8 km window
# (800 px) is cropped around the largest annotated body, every connected body
# is kept, and the crop is decimated by 2 to the 20 m work grid.
SCALE_KEYS = {"M1": "00011", "M2": "00493", "M3": "00260", "M4": "00630"}
# Current averaged over each slick footprint, measured from the HF-radar field
# on the 20 m work grid: M1 (-0.180,+0.065), M2 (-0.252,-0.080),
# M3 (-0.259,+0.565), M4 (-0.150,+0.685) m/s.  The displacement the estimator
# must recover is this current times the age of the satellite image.
SCALE_FLOW = {"M1": (-0.180, 0.065), "M2": (-0.252, -0.080),
              "M3": (-0.259, 0.565), "M4": (-0.150, 0.685)}
# Prior age in minutes.  A 30 min age leaves a 350 m displacement on a 3.6 km
# slick, which is below the geometric resolution of the template; the default
# follows operational satellite delivery, where an image may be hours old.
PRIOR_AGE_MIN = float(os.environ.get("PRIOR_AGE_MIN", "90"))
# Domain-mean surface current over the real scene, from the CMEMS subset
# downloaded for 2019-10-02 14-18 UTC (0.263 m/s, heading 150-196 deg).
SCENE_FLOW_S1 = (float(os.environ.get("S1_U", "0.039")),
                 float(os.environ.get("S1_V", "-0.260")))
# Optional: pick the prior age per scene so every scene carries the same
# displacement magnitude.  This keeps the scenarios comparable and inside the
# band that a 30 min mission can both identify and reach.
PRIOR_DISP_TARGET = float(os.environ.get("PRIOR_DISP_TARGET", "0"))
# ---- Stage 1b: one scene taken end to end from real data ----------------
# Image: Sentinel-1 GRD from the AWS open mirror, geolocated through the
# product annotation grid.  Transport: CMEMS hourly Mediterranean reanalysis.
# The mission starts S1_AGE_MIN after the satellite pass, so the displacement
# the estimator has to recover is the integral of the measured current over
# that age, not a hand-set number.
S1_CASE = os.environ.get("S1_CASE", "")
S1_AGE_MIN = float(os.environ.get("S1_AGE_MIN", "60"))
SCALE_CROPS = {}
if SCALE_RUN:
    _npz = os.path.join(os.path.dirname(__file__), "..", "data", "real",
                        "mask_fields_scale.npz")
    with np.load(_npz) as _z:
        SCALE_CROPS = {k: _z[k] for k in _z.files}
    for _k, _key in SCALE_KEYS.items():
        SCENARIOS[_k]["mask_scale"] = _key
        _u, _v = SCALE_FLOW[_k]
        _age = PRIOR_AGE_MIN * 60.0
        if PRIOR_DISP_TARGET > 0:
            _age = PRIOR_DISP_TARGET / max(np.hypot(_u, _v), 1e-6)
        _dx, _dy = _u * _age, _v * _age
        # The satellite image shows the slick where it was, i.e. upstream of
        # the true position by one prior age.
        _off = (-_dx, -_dy)
        if PRIOR_REGIME != "stale":
            _off = (0.1 * _off[0], 0.1 * _off[1])
        if PRIOR_OFF_X:
            _off = (float(PRIOR_OFF_X), 0.0)
        SCENARIOS[_k]["prior_offset"] = _off

    FL_SCENE = os.environ.get("FL_SCENE", "0") == "1"
    if FL_SCENE:
        # Florida Straits, February 2019. The transport is observed twice: the
        # hourly HF-radar grid is the product the fleet is handed, and the drifter
        # displacement over the image age is the truth the slick actually follows.
        # Numbers come from results/real_field/florida_2019/scene_spec.json, written
        # by build_florida_scene.py.
        _fl = os.path.join(os.path.dirname(__file__), "..", "results", "real_field",
                           "florida_2019", "scene_spec.json")
        _spec = json.load(open(_fl))
        _nc = os.path.join(os.path.dirname(__file__), "..", "data", "real", "florida_2019",
                           "hf_scene_" + _spec["scene"]["res"] + ".nc")
        _start = datetime.fromisoformat(_spec["scene"]["mission_start_utc"]).replace(tzinfo=timezone.utc)
        SCENARIOS["FL"] = dict(mask_key="00555", mask_hour=15, mask_zoom=1.0,
                               mask_scale="",
                               prior_offset=tuple(_spec["prior_offset_m"]),
                               currents_nc=_nc,
                               t_origin=_start.timestamp() - datetime(1970, 1, 1, tzinfo=timezone.utc).timestamp(),
                               truth_vec=(_spec["drifter_truth_hour"]["u"],
                                          _spec["drifter_truth_hour"]["v"]),
                               domain_m=3000.0, center_prior=True,
                               add_mesh=125.0, add_half=1250.0,
                               age_min=_spec["scene"]["age_min"])

    if S1_CASE:
        # Mask already cut at 20 m from the real product; the currents file
        # carries the measured hours around the acquisition.
        _dir = os.path.join(os.path.dirname(__file__), "..", "data", "real", "s1_real")
        SCALE_CROPS["s1"] = np.load(os.path.join(_dir, S1_CASE + "_mask400.npy"))
        _scene = json.load(open(os.path.join(_dir, S1_CASE + "_scene.json")))
        # One subset per scene, named with its own date and cell block.
        import glob as _glob
        _cand = sorted(_glob.glob(os.path.join(_dir, "currents",
                                               "cmems_mod_med_phy-cur_*.nc")))
        _date = _scene["acquisition_utc"][:10]
        _nc = next((c for c in _cand if _date in os.path.basename(c)), "")
        _age = S1_AGE_MIN * 60.0
        _acq = datetime.fromisoformat(_scene["acquisition_utc"]).replace(tzinfo=timezone.utc)
        _t0 = _acq.timestamp() + _age
        _wind = os.environ.get("S1_WIND", "0") == "1"
        _wk = float(os.environ.get("S1_WIND_K", "0.035"))
        _wnc = next((c for c in sorted(_glob.glob(os.path.join(_dir, "wind", "*.nc")))
                     if _date in os.path.basename(c)), "")
        _dx, _dy = _current_integral(_nc, _t0, _age, _wnc if _wind else "", _wk) if _nc and os.path.exists(_nc) else \
            (SCENE_FLOW_S1[0] * _age, SCENE_FLOW_S1[1] * _age)
        SCENARIOS["S1"] = dict(mask_key="00011", mask_hour=15, mask_zoom=1.0,
                               mask_scale="s1", prior_offset=(-_dx, -_dy),
                               currents_nc=_nc if os.path.exists(_nc) else "",
                               wind_nc=_wnc if (_wind and os.path.exists(_wnc)) else "",
                               wind_k=_wk if _wind else 0.0,
                               t_origin=_t0 - datetime(1970, 1, 1, tzinfo=timezone.utc).timestamp(),
                               age_min=S1_AGE_MIN)



def _shear_field(shape, amp_cells, corr_cells, seed):
    """Zero-mean, spatially smooth displacement field for template deformation.

    The mean is removed so that the deformation changes the outline without
    translating the footprint; a net shift would be confounded with the
    displacement the estimator is supposed to find.
    """
    rng = np.random.default_rng(seed + 777)
    M, N = shape
    ch = max(2, int(round(M / corr_cells)) + 3)
    cw = max(2, int(round(N / corr_cells)) + 3)
    coarse = rng.normal(size=(ch, cw))
    fx = ndi.zoom(coarse, M / ch, order=1)[:M, :N]
    fy = ndi.zoom(rng.normal(size=(ch, cw)), M / ch, order=1)[:M, :N]
    fx -= fx.mean()
    fy -= fy.mean()
    norm = np.abs(fx).max() + np.abs(fy).max() + 1e-9
    return amp_cells * fx / norm * 2.0, amp_cells * fy / norm * 2.0


def _degrade_template(tpl, mode, seed, cell_size):
    """Shape mismatch between the reported footprint and the slick.

    All strengths are expressed in metres, so the operator means the same
    thing at any ground sample distance.
    """
    if mode in ("", "none"):
        return tpl
    if mode == "threshold":
        # The satellite threshold and the onboard detector disagree about the
        # edge: 40 m of rim, i.e. the same magnitude as the pixel footprint.
        it = max(1, int(round(40.0 / cell_size)))
        return ndi.binary_erosion(tpl, iterations=it)
    if mode == "deform":
        # 30 min of differential advection distorts the outline by ~60 m while
        # leaving its position unchanged.
        amp = max(1.0, 60.0 / cell_size)
        dx, dy = _shear_field(tpl.shape, amp, 50, seed)  # corr length 1 km
        yy, xx = np.mgrid[0:tpl.shape[0], 0:tpl.shape[1]].astype(np.float32)
        warped = ndi.map_coordinates(tpl.astype(np.float32),
                                     [yy - dy, xx - dx], order=1,
                                     mode="constant", cval=0.0)
        return warped > 0.5
    if mode == "occlude":
        # 15 % of the footprint lost to cloud / sun glitter, in 100 m blocks.
        rng = np.random.default_rng(seed + 12345)
        blk = max(1, int(round(100.0 / cell_size)))
        M, N = tpl.shape
        by, bx = M // blk, N // blk
        drop = rng.random((by, bx)) < 0.15
        out = tpl.copy()
        for i in range(by):
            for j in range(bx):
                if drop[i, j]:
                    out[i * blk:(i + 1) * blk, j * blk:(j + 1) * blk] = False
        return out
    raise ValueError(f"unknown TEMPLATE_DEGRADE={mode}")


def build(scen: str, seed: int):
    spill_cfg, prior_cfg, usv_cfg, scen_cfg = load_config()
    cfg = SCENARIOS[scen]
    np.random.seed(seed)
    domain = usv_cfg["grid"]["M"] * usv_cfg["grid"]["cell_size"]
    cx0 = domain / 2.0
    crop = SCALE_CROPS.get(cfg["mask_scale"]) if SCALE_RUN else None

    grid = EnvironmentGrid(M=usv_cfg["grid"]["M"], N=usv_cfg["grid"]["N"],
                           cell_size=usv_cfg["grid"]["cell_size"])
    for obs in usv_cfg["obstacles"]:
        grid.add_obstacle_rect(obs["x_min"], obs["x_max"],
                               obs["y_min"], obs["y_max"])
    grid.set_boundary(margin=2)

    # First pass to learn the transport, then place the slick so that its
    # trajectory stays inside the box for the whole window.
    def _make(xx, yy, wind_vec=(0.0, 0.0), wind_unknown=False):
        return RealMaskField(grid=grid, mask_key=cfg["mask_key"],
                             hour=cfg["mask_hour"], zoom=cfg["mask_zoom"],
                             x0=xx, y0=yy, horizon=HORIZON, crop=crop,
                             currents_nc=cfg.get("currents_nc", ""),
                             t_origin=cfg.get("t_origin", 0.0),
                             truth_vec=cfg.get("truth_vec", None),
                             wind_nc=cfg.get("wind_nc", ""),
                             wind_k=cfg.get("wind_k", 0.0),
                             wind_vec=wind_vec, wind_unknown=wind_unknown)

    probe = _make(cx0, cx0)
    # Unknown wind drift: the coefficient is drawn per seed, the direction is
    # taken at a fixed angle to the site current once that current is known.
    wind_vec = (0.0, 0.0)
    if WIND_MAG > 0:
        k = float(np.random.uniform(WIND_K_MIN, WIND_K_MAX))
        spd0 = float(np.hypot(probe.u_c, probe.v_c)) or 1.0
        ang = np.deg2rad(WIND_ANGLE)
        ux, uy = probe.u_c / spd0, probe.v_c / spd0
        wind_vec = (float((ux * np.cos(ang) - uy * np.sin(ang)) * k * WIND_MAG),
                    float((ux * np.sin(ang) + uy * np.cos(ang)) * k * WIND_MAG))
    probe = _make(cx0, cx0, wind_vec, WIND_MAG > 0)
    x0 = cx0 - probe.u_c * HORIZON / 2.0
    y0 = cx0 - probe.v_c * HORIZON / 2.0
    # Optional: place the reported position and the truth symmetrically about
    # the domain centre, so that a large prior offset does not push either of
    # them off the grid.  The offset itself is unchanged.
    if os.environ.get("CENTER_PRIOR", "0") == "1" and PRIOR_OFF_X:
        x0 -= float(PRIOR_OFF_X) / 2.0
    # Field-scale scenes may need a larger box: the Florida age offset is 1.19 km,
    # which does not fit a 2 km domain together with the drift over the horizon.
    if cfg.get("domain_m"):
        n = int(round(cfg["domain_m"] / float(usv_cfg["grid"]["cell_size"])))
        usv_cfg["grid"]["M"] = n
        usv_cfg["grid"]["N"] = n
        usv_cfg["obstacles"] = []
        domain = n * float(usv_cfg["grid"]["cell_size"])
        cx0 = domain / 2.0
        grid = EnvironmentGrid(M=n, N=n, cell_size=usv_cfg["grid"]["cell_size"])
        grid.set_boundary(margin=2)
        probe = _make(cx0, cx0, wind_vec, WIND_MAG > 0)
        x0 = cx0 - probe.u_c * HORIZON / 2.0
        y0 = cx0 - probe.v_c * HORIZON / 2.0
    spill = _make(x0, y0, wind_vec, WIND_MAG > 0)

    # The fleet is on station near the reported slick when the mission starts:
    # a response boat is launched from a support vessel, it does not cross
    # half an ocean first.  This keeps the measured comparison about tracking
    # an advected slick rather than about the transit leg.
    # The fleet knows only the reported (stale) position, not the truth.  Anchoring
    # the launch box on the truth centre would hand the operator information that
    # the satellite pass cannot provide, and would shorten the transit leg that the
    # comparison is meant to include.  START_AT_REPORT=0 restores the old behaviour
    # for backwards comparisons only.
    # The field-scale scenes displace along both axes, so the offset is a 2-tuple;
    # the synthetic scenes only displace along the current, so it is still a scalar.
    # Accept both so that one frozen build serves the controlled and the field setting.
    _off = cfg["prior_offset"]
    if isinstance(_off, (tuple, list, np.ndarray)):
        _mag = float(np.hypot(float(_off[0]), float(_off[1])))
        offx, offy = float(_off[0]), float(_off[1])
    else:
        _mag = abs(float(_off))
        offx, offy = float(_off), 0.0
    drift_age = 0.0
    axis = (1.0, 0.0)
    if ALONG_CURRENT and _mag > 0:
        # The reported footprint sits upstream of the truth by the transport
        # accumulated over the image age.  The age is what sets the size of the
        # offset; with a wind term the truth moves along the total transport,
        # while the fleet's current product only carries the current part.
        age_s = float(os.environ.get("DRIFT_AGE_MIN", "30")) * 60.0
        u0, v0 = spill.flow_at(0.0)
        uc, vc = float(np.mean(u0)), float(np.mean(v0))
        ut, vt = uc + float(wind_vec[0]), vc + float(wind_vec[1])
        offx, offy = -ut * age_s, -vt * age_s
        _mag = float(np.hypot(offx, offy))
        drift_age = age_s
        # The drift axis the product can offer is the current direction, not
        # the total transport: the wind term is exactly what it cannot see.
        spd = float(np.hypot(uc, vc)) or 1.0
        axis = (uc / spd, vc / spd)
    if cfg.get("center_prior") and _mag > 0:
        # Place truth and reported footprint symmetrically about the centre so a
        # long age offset does not push the launch box off the grid. The offset
        # itself is unchanged.
        x0 -= offx / 2.0
        y0 -= offy / 2.0
        spill = _make(x0, y0, wind_vec, WIND_MAG > 0)
    if os.environ.get("START_AT_REPORT", "1") == "1":
        launch_x, launch_y = x0 + offx, y0 + offy
    else:
        launch_x, launch_y = x0, y0
    usvs = []
    for i in range(usv_cfg["usv"]["N"]):
        x = np.random.uniform(max(0.0, launch_x - 400.0), min(domain, launch_x + 400.0))
        y = np.random.uniform(max(0.0, launch_y - 400.0), min(domain, launch_y + 400.0))
        usvs.append(USV(id=i, x=x, y=y, v_max=usv_cfg["usv"]["v_max"],
                        R_c=usv_cfg["usv"]["R_c"],
                        e_prop=usv_cfg["usv"]["e_prop"]))

    # The reported footprint is the truth shifted by -(offx, offy).
    prior_dx, prior_dy = offx, offy
    # The satellite image is a pixel mask of the slick at its acquisition
    # position.  It enters the estimator as a fixed mean function, blurred to
    # the resolution at which the thickness proxy is meaningful, and shifted to
    # the reported footprint centre.
    prior_field = None
    if PRIOR_MEAN:
        cs0 = grid.cell_size
        prior_field = spill.concentration_field(grid, 0.0)
        if abs(prior_dx) > 1e-9 or abs(prior_dy) > 1e-9:
            # ndimage rows are y, so the reported mask is the truth displaced
            # by (+dx, +dy): the image predates the drift and sits upstream.
            prior_field = ndi.shift(prior_field,
                                    (prior_dy / cs0, prior_dx / cs0),
                                    order=1, mode="nearest")
        prior_field = ndi.gaussian_filter(prior_field, 1.5)

    gp = GPField(grid, init_variance=prior_cfg["prior"]["initial_variance"],
                 length_scale=float(LENGTH_SCALE),
                 noise_std=usv_cfg["usv"]["sample_noise_std"])
    if prior_field is not None:
        cs0 = grid.cell_size
        M, N = grid.M, grid.N
        rows, cols = np.mgrid[0:M:3, 0:N:3]
        xs = (cols + 0.5) * cs0
        ys = (rows + 0.5) * cs0
        vals = prior_field[rows, cols]
        keep = vals > 0.15
        gp.add_prior_observations(
            np.stack([xs[keep], ys[keep]], axis=1), vals[keep],
            PRIOR_SIGMA[PRIOR_REGIME])
    half = float(HALF)
    cs = grid.cell_size
    cx_prior = x0 + prior_dx
    cy_prior = y0 + prior_dy
    prior_mask = np.zeros((grid.M, grid.N), dtype=bool)
    j0 = max(0, int((cx_prior - half) / cs))
    j1 = min(grid.N, int((cx_prior + half) / cs))
    i0 = max(0, int((cy_prior - half) / cs))
    i1 = min(grid.M, int((cy_prior + half) / cs))
    prior_mask[i0:i1, j0:j1] = True

    # Displacement the fleet's drift product would predict: the current part
    # only, over the image age.  With an unknown wind term this is exactly the
    # term the product cannot see.
    if drift_age > 0:
        _mu_model = (uc * drift_age, vc * drift_age)
    else:
        _mu_model = (-offx, -offy)

    config = {
        "add_acq": ADD_ACQ,
        "max_time": HORIZON,
        "dt": scen_cfg["dt"],
        "c_comm": 20.0,
        "alpha": 5.0,
        "rho": 0.7,
        "sample_interval": usv_cfg["usv"]["sample_interval"],
        "u_threshold": 0.1,
        "u_ref": float(gp.init_std),
        "delta0": 300.0,
        "dt_round": 10.0,
        "prior_offset": prior_dx,
        "prior_offset_x": prior_dx,
        "prior_offset_y": prior_dy,
        "prior_mask": prior_mask,
        "prior_cx": x0,
        "prior_cy": y0,
        "trigger_dist": 80.0,
        "min_remaining_time": 80.0,
        "record_trace": False,
        "debug": os.environ.get("ADD_DEBUG", "0") == "1",
        # Measured masks have sharp edges and an exactly-zero background;
        # enable the robust-mode switches of the proposed method for this experiment only.
        "c_det": 0.2,
        # Posterior-entropy stopping threshold; overridable so that a lattice of
        # different size can be given a comparable (log N scaled) threshold.
        "sharp_mode": True,
        "drift_vy_max": 1.5,
        # One stopping rule for both scenes (Sec. results): the contradiction
        # count against the information bound.  The field scene additionally
        # needs a confidence floor, because a 625-node lattice can resolve to a
        # neighbour before the count saturates; ADD_STOP_CONF=0.7 is that floor
        # and is left at 0 on the controlled scenes, whose archived numbers are
        # bit-identical.  ADD_STOP_RULE still overrides the rule for comparison.
        "stop_rule": os.environ.get("ADD_STOP_RULE", "contradiction"),
        # The hypothesis lattice must contain the true displacement, otherwise
        # the estimator is asked to report a value it cannot represent.
        # The Florida scene carries an age offset of 1191 m, so its search lattice
        # has to reach that far; every other scene keeps the configured default.
        "add_mesh": float(cfg.get("add_mesh") or os.environ.get("ADD_MESH", "125")),
        "add_half": float(cfg.get("add_half") or os.environ.get("ADD_HALF", "500")),
        # Operating alternatives: the drift-model transit, and the same
        # estimator with a drift-consistent one-dimensional lattice.
        "drift_age": drift_age,
        "lattice_axis": axis,
        "prior_mode": "flat",
        # The drift-consistent prior is the drift the *product* predicts: the
        # current part only.  With an unknown wind term the prior is therefore
        # displaced by exactly the term the model cannot see.
        "prior_mu": _mu_model,
        "prior_sigma": float(os.environ.get("PRIOR_SD", "0") or 0.0) or
                       (0.12 * _mag + 30.0),
        # Sensed footprint of the detector, and the search box the operator
        # would draw around the projected point from the product's own stated
        # uncertainty.
        "sensor_radius": 50.0,
        "sweep_half": 0.35 * float(np.hypot(*_mu_model)) + 150.0,
    }
    # The reported polygon itself, carried by the business drift model: the
    # single particle (a single particle does not reproduce the motion of a
    # sheared footprint's centroid).
    if prior_field is not None:
        rows, cols = np.mgrid[0:grid.M:3, 0:grid.N:3]
        xs = (cols + 0.5) * grid.cell_size
        ys = (rows + 0.5) * grid.cell_size
        vals = prior_field[rows, cols]
        keep = vals > 0.05
        config["drift_points"] = np.stack([xs[keep], ys[keep]], axis=1)
        config["drift_weights"] = vals[keep].astype(float)
    if VMAX_OVERRIDE > 0:
        for u in usvs:
            u.v_max = VMAX_OVERRIDE
    # Satellite footprint at the reported position: the shape is taken from the
    # image, the location is the reported one (possibly stale).  Used by the
    # displacement-disambiguation method as its template.
    tpl = (spill.concentration_field(grid, 0.0) > 0.2).astype(float)
    if abs(prior_dx) > 1e-9 or abs(prior_dy) > 1e-9:
        # The footprint is the image placed at the reported (stale) position,
        # so it must be displaced along both axes; shifting x only leaves a
        # permanent cross-flow error that no estimator can remove.
        tpl = ndi.shift(tpl, (prior_dy / grid.cell_size, prior_dx / grid.cell_size),
                        order=0, mode="nearest")
    tpl = tpl > 0.5
    deg = os.environ.get("TEMPLATE_DEGRADE", "none")
    tpl = _degrade_template(tpl, deg, seed, grid.cell_size)
    config["prior_template"] = tpl
    return grid, spill, usvs, gp, config


class T2ADD1D(ADDOnline):
    """The same estimator with a drift-consistent prior and a one-dimensional
    lattice along the transport: the "smart simple" alternative."""
    name = "T2_ADD1D"

    def __init__(self, grid, spill, usvs, gp, config):
        c = dict(config)
        c["lattice_mode"] = "1d"
        c["prior_mode"] = "gauss"
        super().__init__(grid, spill, usvs, gp, c)


class T3ADD2D(ADDOnline):
    """The shipped method: flat prior, square lattice."""
    name = "T3_ADD2D"

    def __init__(self, grid, spill, usvs, gp, config):
        c = dict(config)
        c["lattice_mode"] = "2d"
        c["prior_mode"] = "flat"
        super().__init__(grid, spill, usvs, gp, c)


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    # Ours_Online is retired: it was never part of the paper and it does not
    # converge on the field scenes, so it is no longer run here.
    methods = [B1Greedy, B2Converge, B3APF, B4StaticK, B5Oracle]
    if os.environ.get("ONLY_ADD", "0") == "1":
        methods = []
    if os.environ.get("MATRIX", "0") == "1":
        methods = [B6DriftTransit, T2ADD1D, T3ADD2D]
        if os.environ.get("SWEEP", "0") == "1":
            methods.append(B7Sweep)
    if os.environ.get("ADD", "0") == "1":
        methods.append(ADDOnline)
        methods.append(ADDOracle)
    keep = os.environ.get("METHODS", "")
    if keep:
        want = {m.strip() for m in keep.split(",") if m.strip()}
        methods = [m for m in methods if m.name in want]
    rows = []
    scen_list = [s for s in SCENARIOS if not SCEN_FILTER or s in SCEN_FILTER]
    for scen in scen_list:
        for cls in methods:
            seed0 = int(os.environ.get("SEED0", "0"))
            for seed in range(seed0, seed0 + n_seeds):
                t0 = time.time()
                try:
                    grid, spill, usvs, gp, cfg = build(scen, seed)
                    method = cls(grid, spill, usvs, gp, cfg)
                    r = method.run()
                    # Metrics that make sense for a compact measured slick:
                    # distance from each boat to the nearest oil cell, and how
                    # much of the slick is within sensor range of a boat.
                    field = spill.concentration_field(grid, method.t)
                    ys, xs = np.where(field > 0.2)
                    cs = grid.cell_size
                    oil = np.column_stack([(xs + 0.5) * cs, (ys + 0.5) * cs])
                    pos = np.array([[u.x, u.y] for u in usvs])
                    if len(oil):
                        d = np.sqrt(((pos[:, None, :] - oil[None, :, :]) ** 2).sum(-1))
                        r["d_slick"] = float(d.min(axis=1).mean())
                        near = d.min(axis=0) < 100.0
                        r["cover_slick"] = float(near.mean())
                    else:
                        r["d_slick"] = float("nan")
                        r["cover_slick"] = 0.0
                    r["scenario"] = scen
                    r["seed"] = seed
                    r["drift_u"] = spill.u_c
                    r["drift_v"] = spill.v_c
                    r["flow_scale"] = float(getattr(spill, "flow_scale", 1.0))
                    # Offsets are recomputed inside build() when the prior is
                    # placed along the current, so read them from the config.
                    _px = float(cfg.get("prior_offset_x", 0.0))
                    _py = float(cfg.get("prior_offset_y", 0.0))
                    r["prior_offset"] = float(np.hypot(_px, _py))
                    r["prior_offset_x"] = _px
                    r["prior_offset_y"] = _py
                    rows.append(r)
                    # Persist each finished run immediately: the sandbox can be
                    # recycled mid-batch, and one CSV written at the end loses
                    # every completed seed when that happens.
                    os.makedirs(os.path.dirname(OUT), exist_ok=True)
                    pd.DataFrame([r]).to_csv(
                        OUT, mode="a", header=not os.path.exists(OUT),
                        index=False)
                    print(f"{scen} {cls.name} seed={seed} err={r['deployment_error']:.1f} "
                          f"t={r['t90']:.0f}s dist={r['total_distance']:.0f} "
                          f"({time.time()-t0:.1f}s)")
                except Exception as e:
                    print(f"{scen} {cls.name} seed={seed} ERROR {e}")
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    # Merge with rows already on disk instead of truncating the file: chunked
    # runs share one output, and a plain to_csv would delete earlier seeds.
    if os.path.exists(OUT):
        try:
            old = pd.read_csv(OUT)
            df = pd.concat([old, df], ignore_index=True).drop_duplicates(
                subset=["scenario", "method", "seed"], keep="last")
        except Exception:
            pass
    df.to_csv(OUT, index=False)
    # Provenance: hash the code, configs and masks that produced this CSV, and
    # snapshot them next to it, so the rows stay traceable after the tree moves.
    from src.utils.provenance import write_manifest
    write_manifest(os.path.dirname(OUT), os.path.basename(os.path.dirname(OUT)),
                   note=f"rows={len(df)} out={os.path.basename(OUT)}",
                   extra={"scenarios": sorted(df["scenario"].unique().tolist()),
                          "methods": sorted(df["method"].unique().tolist()),
                          "seeds": int(df["seed"].nunique())})
    # An empty table must not hide the per-seed ERROR lines above: a bad
    # configuration otherwise ends in a groupby KeyError instead of the cause.
    if len(df) == 0:
        print(f"\nno rows produced; see the ERROR lines above (out={OUT})")
    else:
        print("\n", df.groupby(["scenario", "method"])["deployment_error"]
              .agg(["mean", "std"]).round(1))


if __name__ == "__main__":
    main()
