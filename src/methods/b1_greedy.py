"""B1: 贪心立即出动，不协商不采样。"""
import numpy as np
from typing import Dict, List, Tuple
from .base import BaseMethod
from ..allocation.greedy import greedy_allocation


class B1Greedy(BaseMethod):
    name = "B1_Greedy"

    def run(self) -> Dict:
        # 用先验权值场做一次贪心分配
        w = self.make_weight_field(source="prior")
        targets = greedy_allocation(self.usvs, self.grid, w)

        # 直接出发
        for usv, (tx, ty) in zip(self.usvs, targets):
            usv.target = (tx, ty)
            usv.status = "MOVING"

        # 移动直到到达
        while self.t < self.max_time:
            all_arrived = True
            for usv in self.usvs:
                if usv.status != "MOVING":
                    continue
                tx, ty = usv.target
                dist = usv.distance_to(tx, ty)
                if dist < 5.0:
                    usv.status = "SAMPLING"
                    # 采样一次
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
            "n_comm_rounds": 0,
            "rmse": self.compute_rmse(),
            "coverage": self.compute_coverage(w),
            "deployment_error": self.compute_deployment_error(),
        }
