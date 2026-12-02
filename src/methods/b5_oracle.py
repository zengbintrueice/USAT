"""B5: Oracle，假设油膜真值已知（性能上界）。"""
import numpy as np
from typing import Dict
from .base import BaseMethod
from ..allocation.hungarian import hungarian_allocation
from ..stopping.closed_form import closed_form_k


class B5Oracle(BaseMethod):
    name = "B5_Oracle"

    def run(self) -> Dict:
        c_comm = self.config.get("c_comm", 20.0)
        alpha = self.config.get("alpha", 5.0)
        rho = self.config.get("rho", 0.7)

        # 用真实场（上帝视角）
        w = self.make_weight_field(source="true")

        # 匈牙利分配（已知最优目标）
        targets = hungarian_allocation(self.usvs, self.grid, w)

        # 闭式 K*（用真实参数算，理论最优）
        delta0 = 300.0
        k_star = closed_form_k(delta0, rho, c_comm, alpha,
                               t_resp=self.max_time, dt_round=10.0)
        # Oracle 只算一轮就走（因为已经知道最优分配）
        self.n_comm_rounds = max(1, k_star)

        # 直接出发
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
            "rmse": 0.0,
            "coverage": 1.0,
            "deployment_error": self.compute_deployment_error(),
        }
