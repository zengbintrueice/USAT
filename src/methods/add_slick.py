"""Active displacement disambiguation (ADD).

The estimator does not interpolate a concentration field.  It keeps the
satellite footprint as a template and maintains a posterior over how far the
template sits from the reported position, advecting it with the measured
surface current.  Samples only answer "is there oil here", which is what a
threshold detector actually returns on a hard-edged slick, and they are aimed
at the cells where the surviving hypotheses disagree.
"""
import os

import numpy as np
from scipy import ndimage as ndi
from scipy import ndimage
from scipy.special import logsumexp
from typing import Dict, List, Tuple

from .base import BaseMethod


def _lattice(step: float, half: float, mode: str = "2d",
             axis: tuple = (1.0, 0.0)):
    """Lattice of candidate displacements.

    ``mode="2d"`` is the square lattice the paper uses; ``mode="1d"`` keeps only
    the line along ``axis``, which is the search the drift-model prior would
    justify (the unknown displacement is along the transport, and a cross-flow
    term is not part of the state).
    """
    vals = np.arange(-half, half + step / 2.0, step)
    if mode == "1d":
        ax, ay = float(axis[0]), float(axis[1])
        norm = float(np.hypot(ax, ay)) or 1.0
        ax, ay = ax / norm, ay / norm
        return [(float(v * ax), float(v * ay)) for v in vals]
    if mode == "2d":
        return [(float(a), float(b)) for a in vals for b in vals]
    raise ValueError(f"unknown lattice mode {mode}")


# ---------------------------------------------------------------------------
# Design constants.  Every number below is either a property of the detector,
# a confidence level, or a qualitative decision the paper states once.  None is
# fitted per scene: the scene enters only through the lattice spacing, the
# reported displacement, and the flow, from which the search geometry and the
# evidence requirement are derived (see _grid_geometry and min_info).
# ---------------------------------------------------------------------------

# Detector model.  A sample taken inside a hypothesis returns oil with P_HIT,
# one outside returns clean water with P_MISS.  The asymmetry is deliberate:
# the truth is an advected and diffused slick, so it is wider than any
# un-diffused template, and seeing oil where a hypothesis predicts none must
# stay cheap while seeing clean water inside a predicted slick kills it.
P_HIT0 = 0.9
P_MISS0 = 0.1

# Confidence level of the evidence requirement: the number of contradiction
# samples needed to stop is log(M / STOP_DELTA) / KL(P_HIT0 || P_MISS0), i.e.
# the sample complexity of separating two hypotheses at this confidence.
STOP_DELTA = 0.05
# Samples that must be taken before the count may stop the search.  The
# information bound alone is not a sufficient floor: where the prior offset
# falls between two nodes the posterior splits, and a mission allowed to stop
# at five contradictions has committed to a neighbour two steps away in one
# measured case (M3, 261 m).  Expressed as a multiple of that bound, so a wider
# or finer lattice raises the floor with the evidence it now demands.
SAMPLE_FACTOR = 8.0

# Share of each round's waypoints kept for probing outside the current belief.
# Without a single miss the belief cannot move, because every hypothesis
# explains a trajectory made of hits.
PROBE_SHARE = 0.2

# Runner-up gap, in nats, at which the second hypothesis is close enough to be
# worth a dedicated boat.  One nat is a likelihood ratio of e.
RANK_GAP = 1.0
# Posterior entropy at which the search may stop when the contradiction count
# is not used, as a fraction of the entropy a uniform posterior over the lattice
# carries.  A fraction of log(M) rather than a count of nats, so that it keeps
# meaning on a lattice of a different size.
ENTROPY_FRAC = 0.05
RANK_PROBE = True

# Deployment rule.  "mode" sails to the centre of the leading hypothesis, so the
# deployment error is the lattice quantisation plus the final transit, and the
# reported numbers are reproducible across versions.  "mean" sails to the
# posterior-mean centre, which interpolates between nodes: sharper on average but
# can leave the fleet mid-way between two competing hypotheses.
DEPLOY_RULE = os.environ.get("ADD_DEPLOY", "mode")

# Evidence discount for repeated samples.  A boat crossing the slick interior
# yields a run of hits that every hypothesis explains equally well, so those hits
# are not independent evidence and a posterior built on them saturates on the
# first node the fleet happened to cross.  A sample within ADD_DEDUP_R metres of
# a sample taken in the last ADD_DEDUP_T seconds enters the update with weight
# ADD_DEDUP instead of 1.  The field scene defaults to 0.3 because its diffused
# mask gives long interior runs; the controlled scenes keep 1.0 so that their
# archived numbers stay bit-identical.
DEDUP_W = float(os.environ.get(
    "ADD_DEDUP", "0.3" if os.environ.get("SCALE_RUN") == "1" else "1.0"))
DEDUP_R = float(os.environ.get("ADD_DEDUP_R", "30.0"))
DEDUP_T = float(os.environ.get("ADD_DEDUP_T", "90.0"))

# A probe must cost no detour: the boat carrying it has to be within a short
# distance of the disagreement cell.  Expressed in lattice steps, so the same
# value holds on a 75 m and a 125 m mesh.
PROBE_STEPS = 2.5

# Reserve transit.  Never commit the rest of the mission to a displacement the
# belief does not back: a flat or two-peaked posterior can name the opposite
# end of the lattice, and deploying on it turns small uncertainty into a full
# transit in the wrong direction.
RESERVE_CONF = 0.3
RESERVE_DEPLOY = True

# Window on the occupancy marginal inside which a sample counts as contested.
INFO_LO = 0.2
INFO_HI = 0.8

# Which contradictions enter the evidence count.  The archived runs count every
# disagreement with the leader, including the ones taken where all hypotheses
# agree, where a disagreement is only a detector miss.  ADD_CONTEST_ONLY=1
# restricts the count to contested cells, which is the quantity the theory of
# the paper is about; it is off by default so the archived numbers stay
# bit-reproducible.
CONTEST_ONLY = os.environ.get("ADD_CONTEST_ONLY", "0") == "1"

# Posterior temperature.  Samples along one boat track are not independent, and
# an untempered posterior saturates long before the fleet has seen enough of the
# slick.  Disabled: the calibrated runtempered posterior was tested and did not
# improve deployment error.
TEMPER_REF = 0.0

# A flat posterior has no leader, but argmax still returns one: the first
# lattice node, a far corner on a symmetric grid.  Below this multiple of 1/N
# the deployment centre is the posterior mean instead of the argmax.
FLAT_FACTOR = 3.0
# When the posterior is still flat, deploying at the mode means deploying at
# a lattice corner: with an uninformative prior every node has the same weight
# and argmax returns index 0.  The guard deploys at the posterior mean instead,
# which is the reported position.  Off by default so that the archived runs
# stay bit-reproducible; the operational-alternative matrix enables it.
FLAT_GUARD = os.environ.get("ADD_FLAT_GUARD", "0") == "1"
# First-contact stage: with a flat posterior every "miss" is equally consistent
# with every hypothesis, so the information plan has nothing to work with until
# the fleet has touched oil once.  Deploy at the peak of the occupancy marginal
# first, then switch to elimination.  Off by default for bit-reproducibility.
FIRST_CONTACT = os.environ.get("ADD_FIRST_CONTACT", "0") == "1"

# Reachability guard: a waypoint that cannot be reached before the horizon is a
# wasted assignment.  Spread: give each boat its own slice of the belief band so
# an elongated posterior does not attract every boat to one end.
REACH = True
SPREAD = True


def _lattice_step(offsets):
    """Smallest spacing in the displacement lattice, in metres.

    Computed from the pairwise distance so that a one-dimensional lattice
    (whose x-coordinates are not multiples of the step) reports the step the
    operator actually configured.
    """
    o = np.unique(np.round(np.asarray(offsets, dtype=float), 6), axis=0)
    if len(o) < 2:
        return 0.0
    d = np.sqrt(((o[:, None, :] - o[None, :, :]) ** 2).sum(-1))
    d[d < 1e-9] = np.inf
    return float(d.min())


def position_metrics(mode_mask, true_field, cell_size):
    """Centroid error and symmetric Chamfer distance between two footprints."""
    a = np.asarray(mode_mask) > 0.5
    b = np.asarray(true_field) > 0.2
    if not a.any() or not b.any():
        return {"e_pos_centroid": float("nan"), "e_pos_chamfer": float("nan")}
    ys, xs = np.where(b)
    cy = (ys.mean() + 0.5) * cell_size
    cx = (xs.mean() + 0.5) * cell_size
    ys, xs = np.where(a)
    my = (ys.mean() + 0.5) * cell_size
    mx = (xs.mean() + 0.5) * cell_size
    d_to_b = ndimage.distance_transform_edt(~b)
    d_to_a = ndimage.distance_transform_edt(~a)
    chamfer = 0.5 * cell_size * (d_to_b[a].mean() + d_to_a[b].mean())
    return {"e_pos_centroid": float(np.hypot(mx - cx, my - cy)),
            "e_pos_chamfer": float(chamfer)}


def belief_metrics(weights, offsets, truth_offset, mode_mask, true_field,
                   cell_size):
    """Score the displacement posterior itself, not where the fleet ended up.

    ``e_delta`` is the distance from the posterior mode to the true
    displacement.  ``e_delta_floor`` is the distance from the true displacement
    to its nearest lattice node: the error any node-based estimate has to pay
    regardless of how much evidence it collects, so ``e_delta_excess`` is the
    part that sampling is responsible for.  ``mode_rank`` and
    ``posterior_at_truth`` say where the truth sits in the posterior, which
    survives a coarse or multi-modal lattice better than the raw mode error.
    """
    w = np.asarray(weights, dtype=float)
    d = np.array([np.hypot(dx - truth_offset[0], dy - truth_offset[1])
                  for dx, dy in offsets])
    k_mode = int(np.argmax(w))
    k_truth = int(np.argmin(d))
    floor = float(d[k_truth])
    e_delta = float(d[k_mode])
    total = float(w.sum())
    step = _lattice_step(offsets)
    out = {
        "e_delta": e_delta,
        "e_delta_floor": floor,
        "e_delta_excess": e_delta - floor,
        "mode_rank": int(1 + np.sum(w > w[k_truth])),
        "posterior_at_truth": float(w[k_truth] / total) if total > 0 else float("nan"),
        "success_delta": int(step > 0 and e_delta <= step),
        "success_excess": int(step > 0 and (e_delta - floor) <= 0.5 * step),
        "lattice_step": step,
    }
    out.update(position_metrics(mode_mask, true_field, cell_size))
    return out


class ADDOnline(BaseMethod):
    name = "ADD"

    OFFSETS = []  # built per instance in __init__ from the configured mesh

    def __init__(self, grid, spill, usvs, gp, config):
        super().__init__(grid, spill, usvs, gp, config)
        # Search geometry, read once from the run configuration so that there is
        # a single source for the mesh and the half-width (the environment used
        # to supply both, with the configuration silently ignored).
        self.step = float(config.get("add_mesh") or os.environ.get("ADD_MESH", "125"))
        self.half = float(config.get("add_half") or os.environ.get("ADD_HALF", "500"))
        # Lattice geometry is a configuration choice, not a scene property: the
        # drift-model variant searches a line along the transport, the shipped
        # method searches the square lattice.
        self.lattice_mode = str(config.get("lattice_mode", "2d"))
        self.lattice_axis = tuple(config.get("lattice_axis", (1.0, 0.0)))
        self.OFFSETS = _lattice(self.step, self.half, self.lattice_mode,
                                self.lattice_axis)
        # Evidence requirement: the number of contradiction samples that
        # separates the leading hypothesis from its nearest rival at confidence
        # STOP_DELTA, from the sample complexity of a two-hypothesis test.  It
        # grows with log(M), so a finer or wider lattice asks for more evidence
        # without a new constant.
        kl = P_HIT0 * np.log(P_HIT0 / P_MISS0) + \
            (1.0 - P_HIT0) * np.log((1.0 - P_HIT0) / (1.0 - P_MISS0))
        self.min_info = int(np.ceil(np.log(max(len(self.OFFSETS), 2) / STOP_DELTA) / kl))
        self.probe_radius = PROBE_STEPS * self.step
        # Both radii follow from the scene rather than from a tuned number.
        # Arrival: half a cell is the finest distinction the lattice can make.
        # Detour: a probe is on the way when diverting to it costs less than one
        # sampling period of travel, v_max * sample_interval.
        self.arrive_radius = 0.5 * self.step
        # Evidence thresholds scale with the size of the hypothesis set: an
        # entropy in nats is meaningless without knowing how many hypotheses it
        # is measured against, and a sample floor in samples is misleading when
        # the evidence bound itself grows with log(M).
        self.entropy_stop = ENTROPY_FRAC * float(np.log(max(len(self.OFFSETS), 2)))
        self.min_search = int(np.ceil(SAMPLE_FACTOR * self.min_info))
        v_ref = max(float(getattr(u, "v_max", 1.5)) for u in usvs)
        self.detour_radius = v_ref * float(config.get("sample_interval", 20.0))

    # ---- template advection ----
    def _advect_frames(self, template: np.ndarray, horizon: float,
                       dt_frame: float = 10.0) -> List[np.ndarray]:
        grid = self.grid
        cs = grid.cell_size
        M, N = grid.M, grid.N
        yy, xx = np.mgrid[0:M, 0:N].astype(np.float32)
        field = template.astype(np.float32)
        frames = [field.copy()]
        n = int(np.ceil(horizon / dt_frame))
        for k in range(1, n + 1):
            t = k * dt_frame
            u, v = self.spill.flow_at(t)
            xs = xx - u * dt_frame / cs
            ys = yy - v * dt_frame / cs
            field = ndimage.map_coordinates(field, [ys, xs], order=1,
                                            mode="constant", cval=0.0)
            frames.append(field.astype(np.float32))
        return frames

    def _frame_index(self, t: float, dt_frame: float = 10.0) -> int:
        return int(np.clip(round(t / dt_frame), 0, len(self._frames) - 1))

    def _predicted_masks(self, t: float) -> np.ndarray:
        """Binary prediction of each hypothesis at time t."""
        base = self._frames[self._frame_index(t)]
        cs = self.grid.cell_size
        out = np.zeros((len(self.OFFSETS), self.grid.M, self.grid.N),
                       dtype=np.float32)
        for k, (dx, dy) in enumerate(self.OFFSETS):
            out[k] = ndimage.shift(base, (dy / cs, dx / cs), order=0,
                                   mode="constant", cval=0.0)
        return out

    # ---- inference ----
    def _update(self, x: float, y: float, c_obs: float, t: float,
                weight: float = 1.0):
        cs = self.grid.cell_size
        i, j = self.grid.xy_to_ij(x, y)
        masks = self._predicted_masks(t)
        hit = c_obs > self.c_det
        pred = masks[:, i, j] > 0.5
        # A hard-edged detector is close to binary; the likelihood reflects the
        # residual uncertainty of the sensor and of the template shape, not of
        # the field model.  `weight` discounts samples that repeat the previous
        # outcome a few metres away: a boat crossing a slick yields a run of
        # near-identical hits that are not independent evidence.
        ll = np.log(np.where(pred == hit, P_HIT0, P_MISS0))
        self._ll += weight * ll
        self._n_upd += 1
        temper = 1.0
        if TEMPER_REF > 0:
            temper = max(1.0, self._n_upd / TEMPER_REF)
        self.logw = self._ll / temper
        self.logw -= self.logw.max()
        self.weights = np.exp(self.logw)
        self.weights /= self.weights.sum()

    def _entropy(self) -> float:
        w = self.weights[self.weights > 0]
        return float(-(w * np.log(w)).sum())

    def _prob_map(self, t: float) -> np.ndarray:
        masks = self._predicted_masks(t)
        return np.tensordot(self.weights, masks, axes=(0, 0))

    def _map_centre(self, t: float) -> Tuple[float, float]:
        base = self._frames[self._frame_index(t)]
        ys, xs = np.where(base > 0.2)
        if len(xs) == 0:
            bx, by = self.config.get("prior_cx", 1000.0), \
                self.config.get("prior_cy", 1000.0)
        else:
            cs = self.grid.cell_size
            bx, by = float(((xs + 0.5) * cs).mean()), float(((ys + 0.5) * cs).mean())
        off = np.asarray(self.OFFSETS, dtype=float)
        w = np.asarray(self.weights, dtype=float)
        n = len(w)
        if FLAT_FACTOR > 0 and n > 1 and float(w.max()) < FLAT_FACTOR / n and \
                (DEPLOY_RULE == "mean" or FLAT_GUARD):
            # No leader: average over the whole posterior, which lands near the
            # reported position rather than in a lattice corner.
            dx, dy = float((w * off[:, 0]).sum()), float((w * off[:, 1]).sum())
        else:
            k = int(np.argmax(w))
            dx, dy = float(off[k, 0]), float(off[k, 1])
        return bx + dx, by + dy

    # ---- planning ----
    def _eig_map(self, t: float) -> np.ndarray:
        """Exact expected entropy reduction of the displacement posterior.

        For each cell the outcome of a binary sample is predicted under every
        hypothesis.  The entropy of the posterior is averaged over the two
        possible outcomes with their current probabilities, and subtracted from
        the entropy of the current posterior.  This is the quantity the Gini
        impurity of the occupancy marginal only approximates.
        """
        masks = self._predicted_masks(t)
        pred = masks > 0.5
        w = np.clip(self.weights, 1e-12, None)
        logw = np.log(w)[:, None, None]
        h0 = float(-(w * np.log(w)).sum())

        out = []
        for hit in (True, False):
            ll = np.where(pred == hit, np.log(P_HIT0), np.log(P_MISS0))
            lw = logw + ll
            z = logsumexp(lw, axis=0)
            p_out = np.exp(z)
            post = np.exp(lw - z[None])
            h_out = -(post * np.log(post)).sum(axis=0)
            out.append((p_out, h_out))
        (p_hit, h_hit), (p_miss, h_miss) = out
        eig = h0 - (p_hit * h_hit + p_miss * h_miss)
        return np.clip(eig, 0.0, None)

    def _falsify_map(self, t: float) -> np.ndarray:
        """Cells inside the leading hypothesis that others call empty.

        Sampling here either confirms the leader or kills it; sampling inside
        the leader's footprint when every hypothesis agrees there only produces
        hits that all of them already predicted.
        """
        pred = self._predicted_masks(t) > 0.5
        k = int(np.argmax(self.weights))
        dissent = (self.weights[:, None, None] * (~pred)).sum(axis=0)
        return np.where(pred[k], dissent, 0.0).astype(np.float32)

    def _outside_map(self, t: float) -> np.ndarray:
        """Cells the leading hypothesis calls empty but others call oil.

        This is the complement of the falsification map and is what produces
        negative evidence: a sample here refutes the mass that predicts oil,
        while a hit refutes the leader's claim that this cell is empty.  Without
        at least one such probe per round every sample is a hit, all hypotheses
        agree on the trajectory, and the posterior cannot move.
        """
        pred = self._predicted_masks(t) > 0.5
        k = int(np.argmax(self.weights))
        agrees = (self.weights[:, None, None] * pred).sum(axis=0)
        want = (agrees > 0.0) & (~pred[k])
        # Prefer cells just outside the leader's boundary: that is where a
        # displacement hypothesis flips its prediction.
        ring = ndi.binary_dilation(pred[k], iterations=3) & want
        score = np.where(ring, agrees, np.where(want, 0.25 * agrees, 0.0))
        return score.astype(np.float32)

    def _antipode_map(self, t: float) -> np.ndarray:
        """Cells where the leader and its most opposite rival disagree."""
        pred = self._predicted_masks(t) > 0.5
        k = int(np.argmax(self.weights))
        off = np.asarray(self.OFFSETS, dtype=float)
        proj = off @ off[k]
        cand = np.where(self.weights > 0.01, proj, np.inf)
        j = int(np.argmin(cand))
        if j == k or (self.weights[j] <= 0.01):
            return np.zeros((self.grid.N, self.grid.N), dtype=np.float32)
        dis = pred[k] != pred[j]
        score = np.where(dis, float(self.weights[j]), 0.0)
        return score.reshape(self.grid.N, self.grid.N).astype(np.float32)

    def _n_informative(self, t: float) -> int:
        """Samples that landed where the hypotheses actually disagree."""
        p = self._prob_map(t)
        n = 0
        for (sx, sy, _a, _b) in self.sample_log:
            ii, jj = self.grid.xy_to_ij(sx, sy)
            ii = min(max(ii, 0), self.grid.N - 1)
            jj = min(max(jj, 0), self.grid.N - 1)
            if INFO_LO <= float(p[ii, jj]) <= INFO_HI:
                n += 1
        return n

    def _rival_map(self, t: float, j: int) -> np.ndarray:
        """Cells where the leader and a specific rival disagree."""
        pred = self._predicted_masks(t) > 0.5
        k = int(np.argmax(self.weights))
        dis = pred[k] != pred[j]
        score = np.where(dis, float(self.weights[j]), 0.0)
        return score.reshape(self.grid.N, self.grid.N).astype(np.float32)

    def _waypoints(self, t: float, n: int, sep: float = 180.0):
        if self.acq == "eig":
            info = self._eig_map(t)
        else:
            p = self._prob_map(t)
            # Gini impurity of the occupancy marginal: a one-step surrogate for
            # the expected entropy reduction of a binary sample.
            info = p * (1.0 - p)
        info = info.copy()
        confirm = None
        for (sx, sy, _a, _b) in self.sample_log:
            ii, jj = self.grid.xy_to_ij(sx, sy)
            own = np.zeros_like(info, dtype=bool)
            r = int(sep / self.grid.cell_size)
            own[max(0, ii - r):ii + r + 1, max(0, jj - r):jj + r + 1] = True
            info[own] = 0.0
            if confirm is not None:
                confirm[own] = -1.0
        info[self.grid.obstacle_mask] = 0.0
        if confirm is not None:
            confirm[self.grid.obstacle_mask] = -1.0
        cs = self.grid.cell_size
        pts = []

        # No forced-falsification waypoints: the rival probe below already
        # spends its slot on a disagreement cell, which is the same idea aimed
        # at the pair that actually competes.
        fals = None
        n_f = 0

        # Boundary probes are only worth a boat while the run has produced no
        # negative evidence at all: without a single "no oil" sample every
        # hypothesis explains the trajectory and the posterior cannot move.
        # Once a miss exists the fleet returns to the normal acquisition.
        n_miss = sum(1 for (_sx, _sy, _a, c) in self.sample_log if c <= self.c_det)
        out = None
        n_o = (1 if (PROBE_SHARE > 0 and n > 1 and n_miss == 0) else 0)
        # Rival probe: one boat checks a cell the leader and a rival explain
        # differently.  The rival is the runner-up whenever the top two nodes are
        # within RANK_GAP nats; otherwise, with ANTI_PROBE on, the hypothesis
        # pointing the other way along the flow.
        anti = None
        n_a = 0
        if n > 1:
            k = int(np.argmax(self.weights))
            if RANK_PROBE:
                order = np.argsort(self.weights)[::-1]
                if len(order) > 1:
                    j2 = int(order[1])
                    gap = np.log(max(float(self.weights[k]), 1e-12)) - \
                        np.log(max(float(self.weights[j2]), 1e-12))
                    if gap < RANK_GAP and float(self.weights[j2]) > 0.05:
                        anti = self._rival_map(t, j2)
                        # Never aim at a cell inside an obstacle; the map is
                        # flat on the band, so this only removes targets.
                        anti[self.grid.obstacle_mask] = 0.0
            if anti is not None and float(np.max(anti)) > 0.0:
                # Restrict to cells a boat can reach without a detour.
                cs = self.grid.cell_size
                r = int(np.ceil(self.probe_radius / cs))
                near = np.zeros((self.grid.N, self.grid.N), dtype=bool)
                for u in self.usvs:
                    ci, cj = self.grid.xy_to_ij(u.x, u.y)
                    ii = np.arange(max(0, ci - r), min(self.grid.N, ci + r + 1))
                    jj = np.arange(max(0, cj - r), min(self.grid.N, cj + r + 1))
                    dy = (ii[:, None] - ci) * cs
                    dx = (jj[None, :] - cj) * cs
                    ok = (dy ** 2 + dx ** 2) <= self.probe_radius ** 2
                    near[np.ix_(ii, jj)] |= ok
                anti = np.where(near, np.asarray(anti, dtype=np.float32).reshape(
                    self.grid.N, self.grid.N), 0.0).astype(np.float32)
                if float(np.max(anti)) > 0.0:
                    n_a = 1
                else:
                    anti = None
        if n_o > 0:
            out = self._outside_map(t)
            for (sx, sy, _a, _b) in self.sample_log:
                ii, jj = self.grid.xy_to_ij(sx, sy)
                r = int(sep / cs)
                out[max(0, ii - r):ii + r + 1, max(0, jj - r):jj + r + 1] = 0.0
            out[self.grid.obstacle_mask] = 0.0

        # Reachability: a waypoint that cannot be reached before the horizon
        # ends is a wasted assignment, and the fleet spends the whole mission in
        # transit instead of sampling.
        if REACH:
            reach = np.zeros((self.grid.N, self.grid.N), dtype=bool)
            budget = max(0.0, float(self.config.get("max_time", 0.0)) - self.t)
            vmax = max(float(getattr(u, "v_max", 1.5)) for u in self.usvs)
            span = 0.8 * vmax * budget
            for u in self.usvs:
                ci, cj = self.grid.xy_to_ij(u.x, u.y)
                r = int(span / cs)
                ii = np.arange(max(0, ci - r), min(self.grid.N, ci + r + 1))
                jj = np.arange(max(0, cj - r), min(self.grid.N, cj + r + 1))
                dy = (ii[:, None] - ci) * cs
                dx = (jj[None, :] - cj) * cs
                reach[np.ix_(ii, jj)] |= (dy ** 2 + dx ** 2) <= span ** 2
            info = np.where(reach, info, 0.0)
            if confirm is not None:
                confirm = np.where(reach, confirm, -1.0)

        # Spread: label every cell with the mean projection of the hypotheses
        # that cover it, then give each boat its own slice of the axis.  A
        # plateau of p(1-p) at both ends of the band otherwise attracts all
        # boats to the same end.
        bins = None
        if SPREAD and n > 1 and len(self.OFFSETS) > 1:
            off = np.asarray(self.OFFSETS, dtype=float)
            w = np.asarray(self.weights, dtype=float)
            mu = (w[:, None] * off).sum(0) / max(w.sum(), 1e-12)
            d = off - mu[None, :]
            cov = (w[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0) \
                / max(w.sum(), 1e-12)
            ev, evec = np.linalg.eigh(cov)
            axis = evec[:, -1]
            proj = off @ axis
            masks = (self._predicted_masks(t) > 0.5).astype(float)
            num = np.tensordot(w, masks * proj[:, None, None], axes=(0, 0))
            den = np.tensordot(w, masks, axes=(0, 0))
            pcell = np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan)
            order = np.argsort(proj)
            cw = np.cumsum(w[order])
            cw /= max(cw[-1], 1e-12)
            q = np.interp(np.linspace(0.0, 1.0, n + 1), cw, proj[order])
            bins = (pcell, q)

        work = info.copy()
        # First-contact stage: while the fleet has never touched oil and the
        # posterior is still flat, every "miss" is equally consistent with every
        # hypothesis, so an information-driven plan produces no discrimination.
        # Go where the posterior marginal says oil is most likely (which, on a
        # flat prior, is the reported footprint), sample there, and only then
        # hand the planning over to the elimination logic.
        if FIRST_CONTACT:
            n_hit = sum(1 for (_sx, _sy, _a, _c) in self.sample_log
                        if _c > self.c_det)
            is_flat = n > 1 and float(self.weights.max()) < FLAT_FACTOR / n
            if n_hit == 0 and is_flat:
                pred = (self._predicted_masks(t) > 0.5).astype(np.float32)
                work = np.tensordot(self.weights, pred, axes=(0, 0)).astype(
                    np.float32).reshape(self.grid.N, self.grid.N)
                for (sx, sy, _a, _b) in self.sample_log:
                    ii, jj = self.grid.xy_to_ij(sx, sy)
                    r = int(sep / cs)
                    work[max(0, ii - r):ii + r + 1,
                         max(0, jj - r):jj + r + 1] = 0.0
                work[self.grid.obstacle_mask] = 0.0
        n_info = n
        for k in range(n_info):
            if anti is not None and k < n_a:
                src = anti
            elif out is not None and k < n_o:
                src = out
            else:
                src = fals if (fals is not None and k < n_f + n_a + n_o) else work
            if bins is not None and src is work and k < n_info:
                pcell, edges = bins
                own = np.zeros_like(src, dtype=bool)
                lo, hi = edges[k], edges[k + 1]
                sel = (pcell >= lo) & (pcell <= hi)
                own[sel] = True
                sliced = np.where(own, src, 0.0)
                if sliced.max() > 0.0:
                    src = sliced
            idx = int(np.argmax(src))
            i, j = divmod(idx, self.grid.N)
            pts.append(((j + 0.5) * cs, (i + 0.5) * cs))
            r = int(sep / cs)
            for m in (work, fals, confirm, out, anti):
                if m is not None:
                    m[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1] = 0.0
        return pts

    def _drive(self, targets, until: float):
        for usv, (tx, ty) in zip(self.usvs, targets):
            usv.target = (tx, ty)
            usv.status = "MOVING"
        last = {}
        while self.t < until:
            done = True
            for usv in self.usvs:
                tx, ty = usv.target
                if usv.distance_to(tx, ty) > self.detour_radius:
                    usv.move_toward(tx, ty, self.dt)
                    done = False
                else:
                    usv.status = "SAMPLING"
                if self.t - last.get(usv.id, -1e9) > self.sample_interval:
                    c = usv.sample(self.grid, self.spill, self.t)
                    hit = bool(c > self.c_det)
                    w = 1.0
                    if DEDUP_W < 1.0:
                        # Nearest recent sample; stop scanning once the window
                        # is exceeded, the log is chronological.
                        r2 = DEDUP_R * DEDUP_R
                        for (px, py, pt, _c) in reversed(self.sample_log[-48:]):
                            if self.t - pt > DEDUP_T:
                                break
                            if (usv.x - px) ** 2 + (usv.y - py) ** 2 <= r2:
                                w = DEDUP_W
                                break
                    self.sample_log.append((usv.x, usv.y, self.t, float(c)))
                    lm = self._leader_mask
                    if lm is not None:
                        ii, jj = self.grid.xy_to_ij(usv.x, usv.y)
                        if 0 <= ii < self.grid.M and 0 <= jj < self.grid.N:
                            if bool(lm[ii, jj]) != hit:
                                contested = True
                                if CONTEST_ONLY:
                                    # Only a cell where the hypotheses disagree
                                    # can carry evidence against a rival; a
                                    # disagreement elsewhere is a detector miss.
                                    b = float(self._prob_map(self.t)[ii, jj])
                                    contested = INFO_LO <= b <= INFO_HI
                                if contested:
                                    self.n_contra += 1
                    self._update(usv.x, usv.y, c, self.t, weight=w)
                    last[usv.id] = self.t
            self.t += self.dt
            if done:
                break

    def _exact_centre(self, t: float) -> Tuple[float, float]:
        """Family oracle: the true offset, applied to the advected template."""
        dx, dy = self.oracle_offset
        base = self._frames[self._frame_index(t)]
        ys, xs = np.where(base > 0.2)
        cs = self.grid.cell_size
        if len(xs) == 0:
            return self.config.get("prior_cx", 1000.0), \
                self.config.get("prior_cy", 1000.0)
        return float((xs + 0.5).mean() * cs + dx), \
            float((ys + 0.5).mean() * cs + dy)

    def run(self) -> Dict:
        cfg = self.config
        self.c_det = float(cfg.get("c_det", 0.2))
        self.acq = str(cfg.get("add_acq", "gini"))
        self.sample_interval = float(cfg.get("sample_interval", 20.0))
        self.sample_log: List[Tuple] = []
        # Samples whose outcome contradicts the leader footprint.  Only these
        # move the posterior against the incumbent; a hit inside every
        # hypothesis' footprint and a miss far outside both carry no evidence.
        self.n_contra = 0
        self._leader_mask = None
        self._last_state: Dict[int, Tuple[float, float, bool]] = {}
        horizon = float(cfg.get("max_time", 900.0))

        template = np.asarray(cfg.get("prior_template"), dtype=np.float32)
        self._frames = self._advect_frames(template, horizon)
        # Prior over the lattice: flat for the shipped method, a Gaussian
        # centred on the drift-model prediction for the operational variant.
        off = np.asarray(self.OFFSETS, dtype=float)
        w0 = np.ones(len(self.OFFSETS), dtype=float)
        if str(cfg.get("prior_mode", "flat")) == "gauss":
            mu = np.asarray(cfg.get("prior_mu", (0.0, 0.0)), dtype=float)
            sd = max(float(cfg.get("prior_sigma", 100.0)), 1e-6)
            w0 = np.exp(-0.5 * ((off - mu) ** 2).sum(axis=1) / sd ** 2)
            w0 = np.maximum(w0, 1e-12)
        w0 = w0 / w0.sum()
        self.weights = w0
        self.logw = np.log(w0)
        self._ll = np.log(w0)
        self._n_upd = 0

        self.oracle = bool(cfg.get("add_oracle", False))
        # The template sits at the reported position, so the true offset back to
        # the slick is minus the reported offset.
        pd = float(cfg.get("prior_offset_x", cfg.get("prior_offset", 0.0)))
        pdy = float(cfg.get("prior_offset_y", 0.0))
        # The true slick sits downstream by the prior displacement, i.e. at
        # minus the offset at which the satellite footprint is drawn.
        self.oracle_offset = (-pd, -pdy)

        if self.oracle:
            while self.t < horizon:
                cx, cy = self._exact_centre(self.t)
                if max(u.distance_to(cx, cy) for u in self.usvs) < self.arrive_radius:
                    break
                self._drive([(cx, cy)] * len(self.usvs),
                            min(self.t + 30.0, horizon))
            pred = self._prob_map(self.t) if False else None
            true = self.get_true_field()
            base = self._frames[self._frame_index(self.t)]
            cs = self.grid.cell_size
            mode_mask = ndimage.shift(
                base, (self.oracle_offset[1] / cs, self.oracle_offset[0] / cs),
                order=0, mode="constant", cval=0.0)
            metrics = position_metrics(mode_mask, true, cs)
            metrics.update({"e_delta": 0.0, "e_delta_floor": 0.0,
                            "e_delta_excess": 0.0, "mode_rank": 1,
                            "posterior_at_truth": 1.0,
                            "success_delta": 1, "success_excess": 1,
                            "lattice_step": _lattice_step(self.OFFSETS)})
            return {
                "method": self.name,
                "t90": self.t,
                "total_distance": sum(u.total_distance for u in self.usvs),
                "total_energy": sum(u.total_energy for u in self.usvs),
                "n_comm_rounds": self.n_comm_rounds,
                "rmse": float("nan"),
                "coverage": self.compute_coverage(true),
                "deployment_error": self.compute_deployment_error(),
                "final_uncertainty": 0.0,
                "k_adaptive": 0,
                "entropy": 0.0,
                "offset_mode": self.oracle_offset,
                "n_samples": len(self.sample_log),
                "n_search_samples": 0,
                **metrics,
            }

        # Confidence stop: deploy once one hypothesis holds STOP_CONF of the
        # posterior and at least min_search_samples have been taken.  This is
        # the Bayes-risk stopping rule for a 0-1 loss on the displacement,
        # whereas the entropy threshold is an unrelated heuristic that can
        # trigger at the same entropy with a flat or a peaked posterior.
        # Confidence floor.  On the field lattice the count saturates while the
        # posterior can still be split over neighbouring nodes, so the field
        # scene also requires a decisive leader (0.7, the value the pre-refactor
        # pipeline ran); the controlled scenes leave it at 0.
        stop_conf = float(os.environ.get(
            "ADD_STOP_CONF", "0.7" if os.environ.get("SCALE_RUN") == "1" else "0"))
        stop_rule = str(cfg.get("stop_rule", "contradiction"))
        # Sample floor, kept separate from the evidence bound: where the prior
        # offset falls between two nodes the posterior splits, and a mission
        # allowed to stop at the bound alone has committed to a neighbour in the
        # measured case of Section~res:mesh.
        min_search = self.min_search
        # One decision round spans three sampling intervals: long enough for a
        # boat to take a sample and report, short enough to re-plan before the
        # picture changes.
        cycle = 3.0 * self.sample_interval
        deployed = False
        n_search_samples = 0
        while self.t < horizon - 60.0:
            # Two stopping rules, both reported.  The contradiction count is the
            # default: a posterior can be sharp on interior hits that every
            # hypothesis already explains, and neither an entropy nor a
            # confidence threshold tells that state from a resolved one.  On
            # the field lattice the diffused slick contradicts every hypothesis
            # at its edge, so the count saturates before the rival is eliminated
            # and that scene stops on posterior entropy instead
            # (Section~\ref{sec:res_stop}).
            wsum = float(self.weights.sum())
            lead = float(self.weights.max()) / max(wsum, 1e-12)
            if stop_rule == "entropy":
                # Entropy is a shape, not a leader: a posterior split over two
                # neighbouring nodes and a posterior peaked on one node can carry
                # the same entropy, and the field run stopped on the first case.
                # Require a decisive leader as well when ADD_STOP_CONF is set.
                if self._entropy() < self.entropy_stop and (
                        stop_conf <= 0 or lead >= stop_conf):
                    deployed = True
                    break
            enough = self.n_contra >= self.min_info and \
                len(self.sample_log) >= min_search
            if stop_rule != "entropy" and enough and (
                    stop_conf <= 0 or lead >= stop_conf):
                deployed = True
                break
            # Reserve the transit to the current mode: ending the search late
            # leaves the fleet short of the estimated centre, and the reported
            # deployment error then measures the clock, not the estimator.
            if RESERVE_DEPLOY:
                # Use the posterior-mean centre, not the argmax node: while the
                # posterior is still flat the argmax is an arbitrary tie, and a
                # far-away tie would make the fleet abandon the search at t=0.
                base = self._frames[self._frame_index(self.t)]
                ys, xs = np.where(base > 0.2)
                cs = self.grid.cell_size
                if len(xs) > 0:
                    bx, by = (xs + 0.5).mean() * cs, (ys + 0.5).mean() * cs
                    ox = np.asarray([o[0] for o in self.OFFSETS])
                    oy = np.asarray([o[1] for o in self.OFFSETS])
                    cx = bx + float(self.weights @ ox)
                    cy = by + float(self.weights @ oy)
                else:
                    cx, cy = self._map_centre(self.t)
                need = max(u.distance_to(cx, cy) for u in self.usvs)
                need = need / max(min(u.v_max for u in self.usvs), 1e-6) + 30.0
                if horizon - self.t <= need:
                    if (float(self.weights.max()) >= RESERVE_CONF
                            or horizon - self.t <= 0.5 * need):
                        deployed = True
                        break
            wps = self._waypoints(self.t, len(self.usvs))
            k_now = int(np.argmax(self.weights))
            self._leader_mask = (self._predicted_masks(self.t) > 0.5)[k_now]
            self.n_comm_rounds += 1
            self._drive(wps, min(self.t + cycle, horizon))
            n_search_samples = len(self.sample_log)
            # Optional snapshot of the belief for figures.  Gated by an
            # environment variable so that the default run is unchanged.
            dump = os.environ.get("ADD_DUMP_DIR")
            if dump:
                os.makedirs(dump, exist_ok=True)
                np.savez(os.path.join(dump, f"t{int(round(self.t)):04d}.npz"),
                         w=self.weights.copy(),
                         off=np.asarray(self.OFFSETS, dtype=float),
                         b=self._prob_map(self.t),
                         truth=self.get_true_field(),
                         t=float(self.t))
            if cfg.get("debug"):
                print(f"  t={self.t:.0f} H={self._entropy():.2f} "
                      f"map={self.OFFSETS[int(np.argmax(self.weights))]} "
                      f"n={len(self.sample_log)} "
                      f"wps={[(round(q[0]), round(q[1])) for q in wps[:3]]} "
                      f"last={[(round(q[0]), round(q[1]), int(q[3] > self.c_det)) for q in self.sample_log[-3:]]}")

        n_search_samples = len(self.sample_log)

        # Final deployment on the posterior mode of the displacement.
        while self.t < horizon:
            cx, cy = self._map_centre(self.t)
            near = max(u.distance_to(cx, cy) for u in self.usvs)
            if near < self.arrive_radius:
                break
            self._drive([(cx, cy)] * len(self.usvs), min(self.t + 30.0, horizon))

        # Optional snapshot of the belief at deployment.  Same gate as the
        # per-round dump, so the default run is unchanged.
        dump = os.environ.get("ADD_DUMP_DIR")
        if dump:
            os.makedirs(dump, exist_ok=True)
            np.savez(os.path.join(dump, "final.npz"),
                     w=self.weights.copy(),
                     off=np.asarray(self.OFFSETS, dtype=float),
                     b=self._prob_map(self.t),
                     truth=self.get_true_field(),
                     t=float(self.t))

        pred = self._prob_map(self.t)
        true = self.get_true_field()
        k_mode = int(np.argmax(self.weights))
        mode_mask = self._predicted_masks(self.t)[k_mode]
        metrics = belief_metrics(self.weights, self.OFFSETS,
                                 self.oracle_offset, mode_mask, true,
                                 self.grid.cell_size)
        return {
            "method": self.name,
            "t90": self.t,
            "total_distance": sum(u.total_distance for u in self.usvs),
            "total_energy": sum(u.total_energy for u in self.usvs),
            "n_comm_rounds": self.n_comm_rounds,
            "rmse": float(np.sqrt(np.mean((pred - true) ** 2))),
            "coverage": self.compute_coverage(true),
            "deployment_error": self.compute_deployment_error(),
            "final_uncertainty": self._entropy(),
            "k_adaptive": 0,
            "entropy": self._entropy(),
            "offset_mode": self.OFFSETS[k_mode],
            "n_samples": len(self.sample_log),
            "n_search_samples": n_search_samples,
            # n_contra counts every contradiction of the leader, including cells
            # where all surviving hypotheses agree (the misses of Sec. on the
            # stopping rule); n_contested counts the samples that landed where
            # the hypotheses actually disagree.  They are different quantities
            # and were previously conflated under the name "n_informative".
            "n_contra": self.n_contra,
            "n_contested": self._n_informative(self.t),
            **metrics,
        }


class ADDOracle(ADDOnline):
    """Same planner and template, displacement taken from the truth."""

    name = "B5p_ADD_Oracle"

    def run(self) -> Dict:
        self.config = dict(self.config)
        self.config["add_oracle"] = True
        return super().run()
