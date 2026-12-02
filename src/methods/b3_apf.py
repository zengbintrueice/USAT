"""B3: 传统人工势场法，边动边重算目标。"""
import numpy as np
from typing import Dict
from .base import BaseMethod
from ..allocation.apf import apf_step


class B3APF(BaseMethod):
    name = "B3_APF"

    def run(self) -> Dict:
        # 初始权值场（先验）
        w = self.make_weight_field(source="prior")

        for usv in self.usvs:
            usv.status = "MOVING"

        sample_interval = self.config.get("sample_interval", 50.0)
        last_sample = {u.id: 0.0 for u in self.usvs}

        while self.t < self.max_time:
            # 每 100 秒重算一次权值场（模拟边动边算）
            if int(self.t) % 100 == 0:
                w = self.make_weight_field(source="gp")

            for usv in self.usvs:
                if usv.status != "MOVING":
                    continue
                dx, dy = apf_step(usv, self.grid, w, self.usvs)
                # 走一步
                new_x = usv.x + dx * usv.v_max * self.dt
                new_y = usv.y + dy * usv.v_max * self.dt
                usv.x = np.clip(new_x, 0, self.grid.width)
                usv.y = np.clip(new_y, 0, self.grid.height)
                usv.total_distance += usv.v_max * self.dt
                usv.total_energy += usv.v_max * self.dt * usv.e_prop

                # 采样
                if self.t - last_sample[usv.id] > sample_interval:
                    c = usv.sample(self.grid, self.spill, self.t)
                    self.gp.add_observation(usv.x, usv.y, c)
                    last_sample[usv.id] = self.t

            self.t += self.dt

            # 覆盖率达标就停
            if self.compute_coverage(w) >= 0.9:
                break

        return {
            "method": self.name,
            "t90": self.t,
            "total_distance": sum(u.total_distance for u in self.usvs),
            "total_energy": sum(u.total_energy for u in self.usvs),
            "n_comm_rounds": 0,  # APF 不需要协商
            "rmse": self.compute_rmse(),
            "coverage": self.compute_coverage(w),
            "deployment_error": self.compute_deployment_error(),
        }
