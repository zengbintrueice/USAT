"""B4: 闭式 K* 但不在线更新（消融基线）。"""
import numpy as np
from typing import Dict
from .base import BaseMethod
from ..allocation.greedy import greedy_allocation
from ..allocation.local_swap import local_swap_round
from ..stopping.closed_form import closed_form_k


class B4StaticK(BaseMethod):
    name = "B4_StaticK"

    def run(self) -> Dict:
        c_comm = self.config.get("c_comm", 20.0)
        alpha = self.config.get("alpha", 5.0)
        rho = self.config.get("rho", 0.7)

        # 用先验权值场
        w = self.make_weight_field(source="prior")

        # 初始贪心分配
        targets = greedy_allocation(self.usvs, self.grid, w)

        # 闭式 K*（基于先验参数，全程不变）
        delta0 = 500.0  # 初始分配差距估计
        k_star = closed_form_k(delta0, rho, c_comm, alpha,
                               t_resp=self.max_time,
                               dt_round=10.0)
        k_star = max(1, k_star)

        # 原地协商 K* 轮
        for k in range(k_star):
            targets, delta = local_swap_round(self.usvs, self.grid, w, targets)
            self.record_comm_round()

        # 出发
        for usv, (tx, ty) in zip(self.usvs, targets):
            usv.target = (tx, ty)
            usv.status = "MOVING"

        while self.t < self.max_time:
            all_arrived = True
            for usv in self.usvs:
                if usv.status != "MOVING":
                    continue
                tx, ty = usv.target
                if usv.distance_to(tx, ty) < 5.0:
                    usv.status = "SAMPLING"
                    c = usv.sample(self.grid, self.spill, self.t)
                    self.gp.add_observation(usv.x, usv.y, c)
                else:
                    usv.move_toward(tx, ty, self.dt)
                    all_arrived = False
            self.t += self.dt
            if all_arrived:
                break

        return {
            "method": self.name,
            "t90": self.t,
            "total_distance": sum(u.total_distance for u in self.usvs),
            "total_energy": sum(u.total_energy for u in self.usvs),
            "n_comm_rounds": self.n_comm_rounds,
            "rmse": self.compute_rmse(),
            "coverage": self.compute_coverage(w),
            "deployment_error": self.compute_deployment_error(),
        }
