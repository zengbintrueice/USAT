"""B2: 匈牙利算法在卫星先验上跑到底，不采样不更新目标。"""
import numpy as np
from typing import Dict
from .base import BaseMethod
from ..allocation.hungarian import hungarian_allocation
from ..allocation.local_swap import local_swap_round


class B2Converge(BaseMethod):
    name = "B2_Converge"

    def run(self) -> Dict:
        # 用先验权值场做匈牙利分配
        w = self.make_weight_field(source="prior")
        targets = hungarian_allocation(self.usvs, self.grid, w)

        # 跑多轮局部交换直到收敛（在原地，不移动）
        for k in range(50):
            targets, delta = local_swap_round(self.usvs, self.grid, w, targets)
            self.record_comm_round()
            if delta < 1e-3:
                break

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
