"""USV 二维质点模型。"""
import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Optional


@dataclass
class USV:
    id: int
    x: float
    y: float
    v_max: float = 1.5
    R_c: float = 1500.0
    e_prop: float = 100.0
    status: str = "IDLE"  # IDLE / MOVING / SAMPLING
    target: Optional[Tuple[float, float]] = None
    # 累计能耗
    total_energy: float = 0.0
    # 累计航行距离
    total_distance: float = 0.0
    # 已采样点
    samples: list = field(default_factory=list)

    def move_toward(self, tx: float, ty: float, dt: float) -> float:
        """朝目标移动一步，返回实际移动距离。"""
        dx = tx - self.x
        dy = ty - self.y
        dist = np.sqrt(dx ** 2 + dy ** 2)
        if dist < 1e-6:
            return 0.0
        step = min(self.v_max * dt, dist)
        self.x += dx / dist * step
        self.y += dy / dist * step
        self.total_distance += step
        self.total_energy += step * self.e_prop
        return step

    def distance_to(self, x: float, y: float) -> float:
        return np.sqrt((self.x - x) ** 2 + (self.y - y) ** 2)

    def sample(self, grid, spill, t: float, noise_std: float = 0.02):
        """在当前位置采样油膜浓度。"""
        c = spill.concentration(self.x, self.y, t)
        c_obs = c + np.random.normal(0, noise_std)
        c_obs = max(0.0, c_obs)
        self.samples.append((self.x, self.y, c_obs, t))
        return c_obs
