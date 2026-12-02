"""T4: drift prior + mow-the-lawn sweep, sampling on the way in.

The operational procedure the paper has to beat: the operator projects the
reported footprint with the drift product, draws a search box around the
projected point with the width of the product's own stated uncertainty, sails
to the box and sweeps it in parallel lanes, sampling on a fixed clock.  A
contact needs two consecutive positive readings, so a single noisy hit does
not count as a find.  The reported offset is the midpoint of the contact pair.

No hypothesis lattice and no posterior: the box comes from the product, the
search is exhaustive inside it, and the cost is measured in samples and time
to the first confirmed contact.
"""
import numpy as np
from typing import Dict
from .base import BaseMethod


class B7Sweep(BaseMethod):
    name = "T4_Sweep"

    def _lanes(self, cx, cy, half, spacing):
        n_lanes = max(1, int(np.ceil(2 * half / spacing)))
        ys = cy - half + (np.arange(n_lanes) + 0.5) * (2 * half / n_lanes)
        lanes = []
        for k, y in enumerate(ys):
            xs = np.arange(cx - half, cx + half + 1e-9, spacing)
            if k % 2 == 1:
                xs = xs[::-1]
            lanes.append((xs.astype(float), np.full_like(xs, y, dtype=float)))
        return lanes

    def _point(self, lane, s):
        xs, ys = lane
        if s <= 0:
            return xs[0], ys[0]
        seg = np.hypot(np.diff(xs), np.diff(ys))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        if s >= cum[-1]:
            return xs[-1], ys[-1]
        j = min(max(np.searchsorted(cum, s) - 1, 0), len(seg) - 1)
        f = (s - cum[j]) / max(seg[j], 1e-9)
        return xs[j] + f * (xs[j + 1] - xs[j]), ys[j] + f * (ys[j + 1] - ys[j])

    def _length(self, lane):
        xs, ys = lane
        return float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))

    def run(self) -> Dict:
        cfg = self.config
        pd = (float(cfg.get("prior_offset_x", 0.0)),
              float(cfg.get("prior_offset_y", 0.0)))
        rep = np.array([float(cfg.get("prior_cx", 0.0)),
                        float(cfg.get("prior_cy", 0.0))])
        mu = np.array(cfg.get("prior_mu", (0.0, 0.0)), dtype=float)
        half = float(cfg.get("sweep_half", 0.0)) or (1.2 * np.hypot(*mu) + 100.0)
        dt_sample = float(cfg.get("sample_interval", 20.0))
        spacing = 2.0 * float(cfg.get("sensor_radius", 50.0))
        lanes = self._lanes(rep[0] + mu[0], rep[1] + mu[1], half, spacing)

        lane_of = {u.id: i for i, u in enumerate(self.usvs)}
        free = len(self.usvs)
        s = {u.id: 0.0 for u in self.usvs}
        last = {u.id: 0.0 for u in self.usvs}
        hits = {u.id: [] for u in self.usvs}
        n_samples = 0
        contact = None

        while self.t < self.max_time and contact is None:
            for u in self.usvs:
                li = lane_of[u.id]
                if li >= len(lanes):
                    continue
                lane = lanes[li]
                tx, ty = self._point(lane, s[u.id])
                # Sail toward the current waypoint; the lane is entered from
                # wherever the boat happens to be, so the transit leg counts.
                dist = u.distance_to(tx, ty)
                if dist > 1e-6:
                    step = min(u.v_max * self.dt, dist)
                    u.x += (tx - u.x) / dist * step
                    u.y += (ty - u.y) / dist * step
                    u.total_distance += step
                    u.total_energy += step * u.e_prop
                else:
                    s[u.id] += u.v_max * self.dt
                    if s[u.id] >= self._length(lane):
                        lane_of[u.id] = free
                        free += 1
                        s[u.id] = 0.0
                        continue
                u.status = "MOVING"
                if self.t - last[u.id] >= dt_sample:
                    last[u.id] = self.t
                    c = u.sample(self.grid, self.spill, self.t)
                    n_samples += 1
                    if c > 0.2:
                        hits[u.id].append((u.x, u.y))
                        if len(hits[u.id]) >= 2:
                            contact = hits[u.id][-2:]
                            break
                    else:
                        hits[u.id] = []
            self.t += self.dt

        if contact is not None:
            cen = np.mean(np.array(contact), axis=0)
            est = cen - rep
        else:
            est = mu
        truth = -np.array([pd[0], pd[1]])
        e_delta = float(np.hypot(*(est - truth)))
        return {
            "method": self.name,
            "t90": self.t,
            "total_distance": sum(u.total_distance for u in self.usvs),
            "total_energy": sum(u.total_energy for u in self.usvs),
            "n_comm_rounds": 0,
            "rmse": float("nan"),
            "coverage": self.compute_coverage(self.get_true_field()),
            "deployment_error": self.compute_deployment_error(),
            "final_uncertainty": 0.0,
            "k_adaptive": 0,
            "entropy": 0.0,
            "offset_mode": est,
            "n_samples": n_samples,
            "n_search_samples": n_samples,
            "e_delta": e_delta,
            "e_delta_floor": 0.0,
            "e_delta_excess": e_delta,
            "mode_rank": 0,
            "posterior_at_truth": float("nan"),
            "success_delta": int(e_delta <= float(cfg.get("add_mesh", 125.0))),
            "success_excess": 0,
            "lattice_step": float(cfg.get("add_mesh", 125.0)),
            "sweep_half": half,
            "sweep_lanes": float(len(lanes)),
            "found": int(contact is not None),
        }
