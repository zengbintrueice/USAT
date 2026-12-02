"""T1: drift-model transit -- the operational alternative to searching.

The operator runs the business drift model on the observed satellite polygon
(the footprint point cloud is advected with the current product, and the
projection is the centroid of the advected polygon), sails the fleet to that
projected centroid and stops there.  No posterior is maintained and no sample
changes the estimate.  The projection is refreshed as time passes, so the fleet
keeps steering to the model trajectory rather than to a frozen point; what the
fleet cannot do is notice that the projection is wrong.

Advecting the polygon rather than a single particle matters: the footprint is
sheared by the flow, so its centroid follows the mask-weighted mean current,
not the current at one point.  This is the fair version of the alternative --
it is correct by construction when the current product and the image age are
right, and its error is whatever transport term the model does not contain
(wind, a biased product, a wrong age).
"""
import numpy as np
from typing import Dict
from .base import BaseMethod


class B6DriftTransit(BaseMethod):
    name = "T1_DriftTransit"

    def _advect(self, pts, w, t0: float, t1: float, step: float = 10.0):
        """Advect the footprint point cloud from t0 to t1 with the model."""
        t = t0
        pts = pts.copy()
        cs = self.grid.cell_size
        M, N = self.grid.M, self.grid.N
        while t < t1 - 1e-9:
            h = min(step, t1 - t)
            u, v = self.spill.flow_at(t + 0.5 * h)
            ii = np.clip((pts[:, 1] / cs).astype(int), 0, M - 1)
            jj = np.clip((pts[:, 0] / cs).astype(int), 0, N - 1)
            pts[:, 0] += u[ii, jj] * h
            pts[:, 1] += v[ii, jj] * h
            t += h
        return pts

    def _centroid(self, pts, w):
        return (w @ pts) / w.sum()

    def run(self) -> Dict:
        age = float(self.config.get("drift_age", 0.0))
        pd = (float(self.config.get("prior_offset_x", 0.0)),
              float(self.config.get("prior_offset_y", 0.0)))
        rep = np.array([float(self.config.get("prior_cx", 0.0)),
                        float(self.config.get("prior_cy", 0.0))])
        pts = self.config.get("drift_points")
        w = self.config.get("drift_weights")
        if pts is None or w is None or len(pts) == 0:
            pts = np.array([[rep[0], rep[1]]], dtype=float)
            w = np.array([1.0])
        # Project the reported footprint forward over the image age, then keep
        # advecting that cloud for the rest of the mission.
        c_rep = self._centroid(pts, w)
        pts = self._advect(pts, w, 0.0, age)
        pos = self._centroid(pts, w)
        mu = pos - c_rep
        if self.config.get("debug"):
            print(f"[T1] age={age:.0f} n_pts={len(pts)} rep={np.round(rep,1)}"
                  f" pos={np.round(pos,1)} mu={np.round(mu,1)} dt={self.dt}")
        arrive = 0.5 * float(self.config.get("add_mesh", 125.0))

        for usv in self.usvs:
            usv.target = (float(pos[0]), float(pos[1]))
            usv.status = "MOVING"
        while self.t < self.max_time:
            arrived = 0
            for usv in self.usvs:
                if usv.status != "MOVING":
                    arrived += 1
                    continue
                if usv.distance_to(float(pos[0]), float(pos[1])) < arrive:
                    usv.status = "SAMPLING"
                    usv.sample(self.grid, self.spill, self.t)
                    arrived += 1
                else:
                    usv.move_toward(float(pos[0]), float(pos[1]), self.dt)
            self.t += self.dt
            pts = self._advect(pts, w, self.t - self.dt, self.t)
            pos = self._centroid(pts, w)
            if self.config.get("debug") and int(self.t) % 40 == 0:
                print(f"[T1] t={self.t:.0f} pos={np.round(pos,1)}"
                      f" d={[round(float(u.distance_to(float(pos[0]), float(pos[1]))), 1) for u in self.usvs]}"
                      f" st={[u.status for u in self.usvs]}")
            if arrived == len(self.usvs):
                break

        # The estimate is the model offset itself: report its offset from the
        # reported footprint, so that e_delta is comparable with the lattice
        # variants.
        est = np.array([pd[0] + mu[0], pd[1] + mu[1]]) - np.array([pd[0], pd[1]])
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
            "n_samples": 0,
            "n_search_samples": 0,
            "e_delta": e_delta,
            "e_delta_floor": 0.0,
            "e_delta_excess": e_delta,
            "mode_rank": 0,
            "posterior_at_truth": float("nan"),
            "success_delta": int(e_delta <= float(self.config.get("add_mesh", 125.0))),
            "success_excess": int(e_delta <= 0.5 * float(self.config.get("add_mesh", 125.0))),
            "lattice_step": float(self.config.get("add_mesh", 125.0)),
        }
