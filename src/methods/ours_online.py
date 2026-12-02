"""Proposed method: multi-stage closed loop with GP field refinement,
uncertainty-adaptive negotiation budget and event-triggered re-planning."""
import numpy as np
from typing import Dict, List, Tuple
from .base import BaseMethod
from ..allocation.greedy import greedy_allocation
from ..allocation.local_swap import local_swap_round
from sklearn.gaussian_process import GaussianProcessRegressor
from ..stopping.closed_form import closed_form_k
from ..stopping.adaptive import adaptive_k
from ..reachability.connectivity import check_reachability, project_to_reachable


class OursOnline(BaseMethod):
    name = "Ours_Online"

    def run(self) -> Dict:
        cfg = self.config
        c_comm = cfg.get("c_comm", 20.0)
        alpha = cfg.get("alpha", 5.0)
        rho = cfg.get("rho", 0.7)
        u_ref = cfg.get("u_ref", float(np.sqrt(self.gp.init_variance)))
        delta0 = cfg.get("delta0", 300.0)
        dt_round = cfg.get("dt_round", 10.0)
        sample_interval = cfg.get("sample_interval", 20.0)
        prior_mask = cfg.get("prior_mask")
        max_replans = cfg.get("max_replans", 2)
        trigger_dist = cfg.get("trigger_dist", 80.0)
        min_time = cfg.get("min_remaining_time", 80.0)
        record_trace = bool(cfg.get("record_trace", False))
        support_radius = float(cfg.get("support_radius", 0.0))
        reachable_only = bool(cfg.get("reachable_only", False))
        objective = cfg.get("objective", "field")
        intercept_mode = bool(cfg.get("intercept_mode", False))
        # Diagnostic switch: replace the online drift estimate by the true
        # transport velocity (oracle).  Used only to separate the information
        # gap from the decision logic; not part of the proposed method.
        drift_oracle = bool(cfg.get("drift_oracle", False))
        # Optional early exit of the search leg: once the fleet's own samples
        # indicate a drift faster than this threshold, the remaining search
        # transit is spent on a target the slick is leaving behind.  Zero
        # keeps the original detection-only exit.
        drift_exit_thr = float(cfg.get("drift_exit_threshold", 0.0))
        # Joint estimation of the drift: the field is assumed steady in a
        # frame moving with velocity v, so v is the value that maximises the
        # GP marginal likelihood of the samples once they are expressed in
        # that frame.  This replaces the centroid differencing estimate.
        drift_mll = bool(cfg.get("drift_mll", True))
        # The maximum-likelihood drift is only accepted if it improves the
        # marginal likelihood over the zero-drift hypothesis by this margin,
        # so that a static field is not given a spurious velocity.
        drift_mll_gate = float(cfg.get("drift_mll_gate", 3.0))
        # Fraction of samples to drop from the low-concentration tail before
        # estimating the drift; 0 keeps every sample.
        drift_mll_tail = float(cfg.get("drift_mll_tail", 0.7))
        # Below this many slick samples the likelihood is too flat to identify
        # a velocity, and a small peaked tail can report a large spurious one.
        drift_mll_min_n = int(cfg.get("drift_mll_min_n", 20))
        # Sharp-mask mode: the measured masks have hard edges and a large
        # exactly-zero background.  The switches below were added for that
        # regime and are off by default, so the synthetic matrix is unchanged.
        sharp_mode = bool(cfg.get("sharp_mode", False))
        min_search_samples = int(cfg.get("min_search_samples",
                                         40 if sharp_mode else 0))

        # ---- Optional snapshots of (t, n, U, K_closed, K_online) ----
        trace: List[Dict] = []
        trace_targets = [5, 10, 20, 40, 80, 120, 160, 200]

        def snapshot(force: bool = False):
            if not record_trace:
                return
            n = len(self.gp.X_train)
            if not force:
                if not trace_targets or n < trace_targets[0]:
                    return
                while trace_targets and n >= trace_targets[0]:
                    trace_targets.pop(0)
            U = self.gp.uncertainty(region=prior_mask)
            kc = closed_form_k(delta0, rho, c_comm, alpha,
                               t_resp=max(1.0, self.max_time - self.t),
                               dt_round=dt_round)
            trace.append({"t": float(self.t), "n_samples": int(n),
                          "U": float(U), "k_closed": int(kc),
                          "k_online": int(adaptive_k(kc, U, u_ref))})

        last_sample = {u.id: 0.0 for u in self.usvs}
        gap_log: List[Tuple[float, float]] = []
        sample_log: List[Tuple[float, float, float, float]] = []
        drift = {"vx": 0.0, "vy": 0.0, "cx": None, "cy": None, "t": None}

        def posterior_centroid():
            """Intensity-weighted centroid of the posterior mean field."""
            mean_field, _ = self.gp.predict_field()
            w = np.clip(mean_field, 0.0, None)
            if w.sum() <= 1e-9:
                return None
            idx = np.indices(mean_field.shape)
            cx = float((w * idx[1]).sum() / w.sum()) * self.grid.cell_size
            cy = float((w * idx[0]).sum() / w.sum()) * self.grid.cell_size
            return cx, cy


        def masked_weight_field(shift=(0.0, 0.0), radius=0.0,
                                reach=False):
            """Posterior weight field, restricted to cells within `radius`
            of an observation (in the shifted frame)."""
            mean, _ = self.gp.predict_field(shift=shift)
            w = -mean.copy()
            cs = self.grid.cell_size
            xs = np.repeat(((np.arange(self.grid.N) + 0.5) * cs)[None, :],
                           self.grid.M, axis=0)
            ys = np.repeat(((np.arange(self.grid.M) + 0.5) * cs)[:, None],
                           self.grid.N, axis=1)
            if radius > 0.0 and len(self.gp.X_train) > 0:
                X = np.asarray(self.gp.X_train) + np.asarray(shift)
                near = np.zeros(mean.shape, dtype=bool)
                r2 = radius ** 2
                for k in range(len(X)):
                    near |= ((xs - X[k, 0]) ** 2 + (ys - X[k, 1]) ** 2) <= r2
                w[~near] = 100.0
            if reach:
                # Cells the fleet cannot reach inside the remaining window are
                # not candidates: chasing an unreachable target only wastes
                # the window that is left.
                budget = max(1.0, self.max_time - self.t)
                rmax = self.usvs[0].v_max * budget
                reachable = np.zeros(mean.shape, dtype=bool)
                for u in self.usvs:
                    reachable |= (((xs - u.x) ** 2 + (ys - u.y) ** 2)
                                  <= rmax ** 2)
                w[~reachable] = 100.0
            w[self.grid.obstacle_mask] = 100.0
            w[self.grid.boundary_mask] = 50.0
            return w

        def estimate_transport():
            """Estimate (centre_now, v_hat) from the hottest samples.

            Samples taken at time t belong to a slick that has moved by v*t,
            so the drift that best collapses them onto one blob is the drift
            of the slick.  Only the upper tail of the concentration is used:
            low-value samples lie along the transit corridor and would drag
            the estimate toward the fleet's own motion.
            """
            if len(sample_log) < 12:
                return None
            A = np.asarray(sample_log, dtype=float)
            q = np.quantile(A[:, 3], 0.85)
            S = A[A[:, 3] >= q]
            if len(S) < 6:
                S = A
            w = np.clip(S[:, 3], 1e-6, None)
            w = w / w.sum()
            best = None
            for vx in np.arange(-1.5, 1.51, 0.1):
                for vy in np.arange(-0.6, 0.61, 0.2):
                    px = S[:, 0] - vx * S[:, 2]
                    py = S[:, 1] - vy * S[:, 2]
                    mx, my = float((w * px).sum()), float((w * py).sum())
                    var = float((w * ((px - mx) ** 2 + (py - my) ** 2)).sum())
                    if best is None or var < best[0]:
                        best = (var, vx, vy, mx, my)
            var, vx, vy, mx, my = best
            t_ref = float(S[:, 2].mean())
            return (vx, vy, mx + vx * t_ref, my + vy * t_ref)

        def record_gap():
            cen = posterior_centroid()
            if cen is None:
                return
            gap = float(np.mean([np.hypot(u.x - cen[0], u.y - cen[1])
                                 for u in self.usvs]))
            gap_log.append((float(self.t), gap))
            if cfg.get("debug"):
                tc = self.spill.center(self.t)
                tq = float(np.mean([np.hypot(u.x - tc[0], u.y - tc[1])
                                    for u in self.usvs]))
                print(f"  gap t={self.t:.0f} est={gap:.0f} true={tq:.0f}")

        def estimate_drift_mll(max_n: int = 120):
            """Drift that makes the samples most likely under a steady field.

            For a candidate velocity ``v`` the samples are re-expressed in the
            co-moving frame ``x - v*t`` and a GP with the same fixed kernel is
            fitted; the candidate with the highest log marginal likelihood
            wins.  Unlike centroid differencing this uses every sample rather
            than two snapshots, and it does not require the field to be
            unimodal.
            """
            if len(sample_log) < 8:
                return None
            A = np.asarray(sample_log[-max_n:], dtype=float)
            if drift_mll_tail > 0.0:
                # Only observations that lie on the slick carry positional
                # information about it; background samples would otherwise
                # reward any velocity that compresses the swept corridor.
                # A relative quantile is not enough on a sharp-edged mask,
                # where the top 30 % of a zero-heavy sample set is still
                # background: require an absolute concentration floor too.
                q = np.quantile(A[:, 3], drift_mll_tail)
                floor = float(cfg.get("drift_mll_floor",
                                      0.2 if sharp_mode else 0.0))
                A = A[A[:, 3] >= max(q, floor)]
                if len(A) < drift_mll_min_n:
                    return 0.0, 0.0
            if len(A) < drift_mll_min_n:
                return 0.0, 0.0
            X0, T = A[:, :2], A[:, 2]
            y = A[:, 3]

            def mll(vx, vy):
                X = np.column_stack([X0[:, 0] - vx * T, X0[:, 1] - vy * T])
                g = GaussianProcessRegressor(kernel=self.gp._base_kernel,
                                             alpha=self.gp.noise_std ** 2,
                                             optimizer=None)
                g.fit(X, y)
                return float(g.log_marginal_likelihood_value_)

            vmax_est = float(self.usvs[0].v_max)
            vy_max = float(cfg.get("drift_vy_max", vmax_est if sharp_mode else 0.6))
            best = None
            for vx in np.arange(-vmax_est, vmax_est + 1e-9, 0.3):
                for vy in np.arange(-vy_max, vy_max + 1e-9, 0.3):
                    val = mll(vx, vy)
                    if best is None or val > best[0]:
                        best = (val, vx, vy)
            _, vx0, vy0 = best
            win_y = 0.2 if sharp_mode else 0.15
            for vx in np.arange(max(-vmax_est, vx0 - 0.2),
                                min(vmax_est, vx0 + 0.2) + 1e-9, 0.1):
                for vy in np.arange(max(-vy_max, vy0 - win_y),
                                    min(vy_max, vy0 + win_y) + 1e-9, 0.1):
                    val = mll(vx, vy)
                    if val > best[0]:
                        best = (val, vx, vy)
            gain = best[0] - mll(0.0, 0.0)
            if cfg.get("debug"):
                print(f"  mll drift v=({best[1]:.2f},{best[2]:.2f}) "
                      f"gain={gain:.1f} gate={drift_mll_gate:.1f} n={len(y)}")
            if gain < drift_mll_gate:
                return 0.0, 0.0
            return float(best[1]), float(best[2])

        def move_and_sample(max_t: float, tol: float, check_replan: bool = False,
                            check_every: float = 60.0) -> bool:
            """Drive to current targets, sampling on the way and on arrival.

            Returns True when a re-planning event was triggered mid-flight.
            """
            next_check = self.t + check_every
            while self.t < max_t:
                all_arrived = True
                for usv in self.usvs:
                    if usv.status != "MOVING":
                        continue
                    tx, ty = usv.target
                    if usv.distance_to(tx, ty) < tol:
                        usv.status = "SAMPLING"
                    else:
                        usv.move_toward(tx, ty, self.dt)
                        all_arrived = False
                    if self.t - last_sample[usv.id] > sample_interval:
                        c = usv.sample(self.grid, self.spill, self.t)
                        self.gp.add_observation(usv.x, usv.y, c)
                        sample_log.append((usv.x, usv.y, float(self.t),
                                           float(c)))
                        last_sample[usv.id] = self.t
                self.t += self.dt
                snapshot()

                if self.t >= next_check:
                    record_gap()
                if check_replan and self.t >= next_check:
                    next_check = self.t + check_every
                    remaining = self.max_time - self.t
                    if remaining > min_time:
                        cen = posterior_centroid()
                        if cen is not None and drift["cx"] is not None:
                            ddt = self.t - drift["t"]
                            if ddt > 1.0:
                                lim = float(self.usvs[0].v_max)
                                drift["vx"] = float(np.clip(
                                    (cen[0] - drift["cx"]) / ddt, -lim, lim))
                                drift["vy"] = float(np.clip(
                                    (cen[1] - drift["cy"]) / ddt, -lim, lim))
                                if cfg.get("debug"):
                                    print(f"  v_est=({drift['vx']:.2f},"
                                          f"{drift['vy']:.2f}) at t={self.t:.0f}")
                        if cen is not None:
                            drift["cx"], drift["cy"], drift["t"] = cen[0], cen[1], self.t
                            tgt_x = float(np.mean([u.target[0] for u in self.usvs]))
                            tgt_y = float(np.mean([u.target[1] for u in self.usvs]))
                            moved = np.hypot(cen[0] - tgt_x, cen[1] - tgt_y)
                            kc = closed_form_k(delta0, rho, c_comm, alpha,
                                               t_resp=remaining,
                                               dt_round=dt_round)
                            if cfg.get("debug"):
                                print(f"  check t={self.t:.0f} rem={remaining:.0f} "
                                      f"moved={moved:.0f} kc={kc}")
                            if moved > trigger_dist and kc > 0:
                                return True

                if all_arrived:
                    break
            return False

        def sweep_unvisited():
            """Send every vehicle to the nearest part of the box it has not seen.

            The cost field is the distance to the closest unsampled cell of the
            prior footprint, so the greedy allocation spreads the fleet over
            the unexplored area instead of re-visiting the same spot.
            """
            from scipy import ndimage as _nd
            cs = self.grid.cell_size
            M, N = self.grid.M, self.grid.N
            xs = (np.arange(N) + 0.5) * cs
            ys = (np.arange(M) + 0.5) * cs
            XX, YY = np.meshgrid(xs, ys)
            visited = np.zeros((M, N), dtype=bool)
            rad = max(2.0 * cs, 0.5 * float(getattr(self.gp, "length_scale", 200.0)))
            for (sx, sy, _st, _sc) in sample_log:
                visited |= ((XX - sx) ** 2 + (YY - sy) ** 2) <= rad ** 2
            region = prior_mask & ~visited
            if region.sum() == 0:
                region = ~visited
            w = _nd.distance_transform_edt(~region) * cs
            w = w + 0.02 * _nd.distance_transform_edt(~visited) * cs
            w[self.grid.obstacle_mask] = 100.0
            w[self.grid.boundary_mask] = 50.0
            targets = greedy_allocation(self.usvs, self.grid, w)
            for usv, (tx, ty) in zip(self.usvs, targets):
                usv.target = (tx, ty)
                usv.status = "MOVING"

        # ---------- Stage 0: short negotiation on the satellite prior ----------
        w_prior = self.make_weight_field(source="prior")
        targets = greedy_allocation(self.usvs, self.grid, w_prior)
        self.record_comm_round()
        targets, _ = local_swap_round(self.usvs, self.grid, w_prior,
                                      targets, passes=1)
        for usv, (tx, ty) in zip(self.usvs, targets):
            usv.target = (tx, ty)
            usv.status = "MOVING"

        # ---------- Stage 1: transit while sampling ----------
        # The search leg ends when oil is detected (posterior mean exceeds the
        # detection threshold) rather than when the prior target is reached:
        # once the fleet is on the slick, further travel toward a stale prior
        # point only wastes the response window.
        detect_thr = cfg.get("detect_threshold", 0.2)
        detect_radius = float(cfg.get("detect_radius", 0.0))
        detect_hits = 0
        drift_hits = 0
        while self.t < self.max_time:
            move_and_sample(min(self.max_time, self.t + 60.0), tol=10.0)
            mean_field, _ = self.gp.predict_field()
            if detect_radius > 0.0 and len(self.gp.X_train) > 0:
                # A GP with a finite kernel extrapolates a ridge with no
                # supporting observations; that ridge can exceed the detection
                # threshold and end the search leg on a phantom slick.
                cs = self.grid.cell_size
                xs = np.repeat(((np.arange(self.grid.N) + 0.5) * cs)[None, :],
                               self.grid.M, axis=0)
                ys = np.repeat(((np.arange(self.grid.M) + 0.5) * cs)[:, None],
                               self.grid.N, axis=1)
                near = np.zeros(mean_field.shape, dtype=bool)
                for xk, yk in np.asarray(self.gp.X_train):
                    near |= ((xs - xk) ** 2 + (ys - yk) ** 2) <= detect_radius ** 2
                det_max = float(mean_field[near].max()) if near.any() else 0.0
            else:
                det_max = float(mean_field.max())
            if cfg.get("debug"):
                print(f"  search t={self.t:.0f} max={det_max:.2f}")
            # A detection alone is not enough to leave the search leg: with a
            # handful of samples on a sharp-edged measured mask the posterior
            # peak is a phantom of the first contact, and deploying on it
            # sends the fleet to the wrong water.  Require a minimum number of
            # observations before the negotiated stage starts.
            if det_max > detect_thr and len(sample_log) >= min_search_samples:
                detect_hits += 1
                if detect_hits >= 2:
                    break
            else:
                detect_hits = 0
                # Nothing found yet and the fleet has run out of targets to
                # visit: keep sweeping the part of the prior footprint that
                # has not been sampled instead of standing still on a stale
                # waypoint.  On the smooth synthetic fields the posterior
                # mean crosses the threshold long before this can happen.
                if sharp_mode and all(u.distance_to(*u.target) < 15.0
                                     for u in self.usvs):
                    sweep_unvisited()
            if drift_exit_thr > 0.0:
                est = estimate_transport()
                if est is not None:
                    speed = float(np.hypot(est[0], est[1]))
                    if cfg.get("debug"):
                        print(f"  drift check t={self.t:.0f} "
                              f"v=({est[0]:.2f},{est[1]:.2f}) |v|={speed:.2f}")
                    if speed > drift_exit_thr:
                        drift_hits += 1
                        if drift_hits >= 2:
                            break
                    else:
                        drift_hits = 0
            if self.t >= self.max_time:
                break

        # ---------- Stages 2-3: field-informed negotiation and deployment ----------
        w_gp = self.make_weight_field(source="gp")
        cycles = 0
        k_last, U_last, kc_last = 0, self.gp.uncertainty(region=prior_mask), 0

        while True:
            # --- Stage 2 ---
            # Predict where the slick will be when the fleet gets there:
            # the posterior is evaluated at x - v_hat * t_arrival.
            if drift_oracle:
                vx, vy = float(self.spill.u_c), float(self.spill.v_c)
            elif drift_mll:
                est_d = estimate_drift_mll()
                vx, vy = est_d if est_d is not None else (drift["vx"], drift["vy"])
            else:
                vx, vy = drift["vx"], drift["vy"]
            cen = posterior_centroid()
            if cen is not None:
                d_mean = float(np.mean([np.hypot(u.x - cen[0], u.y - cen[1])
                                        for u in self.usvs]))
            else:
                d_mean = 0.0
            t_arr = min(max(0.0, self.max_time - self.t),
                        d_mean / max(1e-6, self.usvs[0].v_max))
            shift = (vx * t_arr, vy * t_arr)
            if cfg.get("debug"):
                print(f"  drift v=({vx:.2f},{vy:.2f}) t_arr={t_arr:.0f} "
                      f"shift=({shift[0]:.0f},{shift[1]:.0f})")
            lead = 0.0
            horizon = max(0.0, self.max_time - self.t)
            if intercept_mode:
                est = estimate_transport()
                if est is not None:
                    vx_e, vy_e, cx_e, cy_e = est
                    cs = self.grid.cell_size
                    xs = np.repeat(((np.arange(self.grid.N) + 0.5) * cs)[None, :],
                                   self.grid.M, axis=0)
                    ys = np.repeat(((np.arange(self.grid.M) + 0.5) * cs)[:, None],
                                   self.grid.N, axis=1)
                    def _rng(cx0, cy0):
                        return float(np.mean([np.hypot(u.x - cx0, u.y - cy0)
                                              for u in self.usvs]))
                    t_int = _rng(cx_e, cy_e) / max(1e-6, self.usvs[0].v_max)
                    for _ in range(4):
                        t_int = _rng(cx_e + vx_e * (lead + t_int),
                                     cy_e + vy_e * (lead + t_int)) \
                                / max(1e-6, self.usvs[0].v_max)
                    t_int = min(horizon, lead + t_int)
                    px, py = cx_e + vx_e * t_int, cy_e + vy_e * t_int
                    w_gp = np.hypot(xs - px, ys - py)
                    budget = max(1.0, self.max_time - self.t)
                    rmax = self.usvs[0].v_max * budget
                    reach = np.zeros(w_gp.shape, dtype=bool)
                    for u in self.usvs:
                        reach |= (((xs - u.x) ** 2 + (ys - u.y) ** 2)
                                  <= rmax ** 2)
                    w_gp[~reach] = 100.0
                    w_gp[self.grid.obstacle_mask] = 100.0
                    w_gp[self.grid.boundary_mask] = 50.0
                    if cfg.get("debug"):
                        print(f"  intercept v=({vx_e:+.2f},{vy_e:+.2f}) "
                              f"centre=({cx_e:.0f},{cy_e:.0f}) "
                              f"t_int={t_int:.0f} pred=({px:.0f},{py:.0f})")
                else:
                    w_gp = self.make_weight_field(source="gp", shift=shift)
            elif objective == "centroid" and cen is not None:
                # Tracker variant: head straight for the current best estimate
                # (used to test whether the field-peak objective is the
                # bottleneck in the escape regime).
                cs = self.grid.cell_size
                xs = np.repeat(((np.arange(self.grid.N) + 0.5) * cs)[None, :],
                               self.grid.M, axis=0)
                ys = np.repeat(((np.arange(self.grid.M) + 0.5) * cs)[:, None],
                               self.grid.N, axis=1)
                dd = np.hypot(xs - cen[0], ys - cen[1])
                w_gp = dd.copy()
                w_gp[self.grid.obstacle_mask] = 100.0
                w_gp[self.grid.boundary_mask] = 50.0
            elif support_radius > 0.0 or reachable_only:
                w_gp = masked_weight_field(shift=shift, radius=support_radius,
                                           reach=reachable_only)
            else:
                w_gp = self.make_weight_field(source="gp", shift=shift)
            targets = greedy_allocation(self.usvs, self.grid, w_gp)

            U_last = self.gp.uncertainty(region=prior_mask)
            kc_last = closed_form_k(delta0, rho, c_comm, alpha,
                                    t_resp=max(1.0, self.max_time - self.t),
                                    dt_round=dt_round)
            k_last = max(1, adaptive_k(kc_last, U_last, u_ref)) if kc_last > 0 else 0
            snapshot(force=True)

            for _ in range(k_last):
                targets, delta = local_swap_round(self.usvs, self.grid, w_gp,
                                                  targets, passes=1)
                self.record_comm_round()

            if not check_reachability(self.usvs, targets, self.comm_graph):
                targets = project_to_reachable(self.usvs, targets,
                                               self.comm_graph,
                                               self.usvs[0].R_c)

            # --- Stage 3 ---
            for usv, (tx, ty) in zip(self.usvs, targets):
                usv.target = (tx, ty)
                usv.status = "MOVING"
            triggered = move_and_sample(self.max_time, tol=5.0, check_replan=True)

            # --- Detection gate ---
            # On a sharp-edged measured mask most of the box is exactly zero,
            # so a fleet that has not yet crossed the slick sees a flat,
            # confidently-zero posterior and would stop on the wrong spot.
            # Ending the mission is therefore allowed only after at least one
            # sample has actually hit the slick; until then the fleet keeps
            # sweeping the cells it has not sampled yet.  In the smooth
            # synthetic fields every run detects on the way in, so this branch
            # never fires there.
            detected_now = any(s[3] > detect_thr for s in sample_log)
            if (sharp_mode and not detected_now
                    and self.t < self.max_time - min_time):
                sweep_unvisited()
                move_and_sample(self.max_time, tol=5.0, check_replan=False,
                                check_every=1e9)
                detected_now = any(s[3] > detect_thr for s in sample_log)
                if not detected_now and self.t < self.max_time - min_time:
                    continue

            # --- Event-triggered re-planning ---
            if triggered and cycles < max_replans:
                cycles += 1
                # Vehicles that already arrived must be reactivated
                for usv in self.usvs:
                    usv.status = "MOVING"
                continue
            if triggered and sharp_mode:
                # Negotiation budget exhausted: no further rounds, but the
                # fleet still executes the last plan instead of stopping in
                # open water with time left on the clock.
                move_and_sample(self.max_time, tol=5.0, check_replan=False,
                                check_every=1e9)
            break

        out = {
            "method": self.name,
            "t90": self.t,
            "total_distance": sum(u.total_distance for u in self.usvs),
            "total_energy": sum(u.total_energy for u in self.usvs),
            "n_comm_rounds": self.n_comm_rounds,
            "rmse": self.compute_rmse(),
            "coverage": self.compute_coverage(w_gp),
            "deployment_error": self.compute_deployment_error(),
            "final_uncertainty": self.gp.uncertainty(region=prior_mask),
            "k_adaptive": k_last,
            "k_closed": int(kc_last),
            "U_before": U_last,
            "n_replans": cycles,
        }
        if record_trace:
            out["trace"] = trace
        return out
