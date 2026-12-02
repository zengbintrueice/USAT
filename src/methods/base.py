"""方法基类：统一接口和公共工具。"""
import numpy as np
from typing import Dict, List, Tuple
from ..env.grid import EnvironmentGrid
from ..env.spill import OilSpill
from ..env.usv import USV
from ..env.comm import CommunicationGraph
from ..gp.gp_field import GPField


class BaseMethod:
    """所有方法的基类。"""

    name: str = "base"

    def __init__(self, grid: EnvironmentGrid, spill: OilSpill,
                 usvs: List[USV], gp: GPField, config: dict):
        self.grid = grid
        self.spill = spill
        self.usvs = usvs
        self.gp = gp
        self.config = config
        self.comm_graph = CommunicationGraph(usvs)

        # 指标记录
        self.n_comm_rounds: int = 0
        self.t: float = 0.0
        self.max_time: float = config.get("max_time", 3600.0)
        self.dt: float = config.get("dt", 1.0)

        # 真实浓度场参考（用于 RMSE）
        self._true_field = None

    def run(self) -> Dict:
        """运行仿真，返回指标字典。子类必须实现。"""
        raise NotImplementedError

    # ---- 公共工具 ----

    def get_true_field(self, t: float = None) -> np.ndarray:
        """获取真实油膜浓度场。"""
        if t is None:
            t = self.t
        return self.spill.concentration_field(self.grid, t)

    def compute_coverage(self, weight_field: np.ndarray,
                         threshold: float = 0.1) -> float:
        """计算高浓度区覆盖率（USV 位置覆盖了多少比例的高浓度格）。"""
        true_field = self.get_true_field()
        high_mask = true_field > threshold
        if high_mask.sum() == 0:
            return 1.0

        # USV 采样过的格
        sampled = set()
        for usv in self.usvs:
            for (x, y, c, t) in usv.samples:
                i, j = self.grid.xy_to_ij(x, y)
                sampled.add((i, j))

        covered = 0
        for (i, j) in zip(*np.where(high_mask)):
            if (i, j) in sampled:
                covered += 1
        return covered / high_mask.sum()

    def compute_deployment_error(self) -> float:
        """计算 USV 最终位置到真实油膜中心的平均距离（米）。"""
        cx, cy = self.spill.center(self.t)
        errors = [np.sqrt((u.x - cx)**2 + (u.y - cy)**2) for u in self.usvs]
        return float(np.mean(errors))

    def compute_rmse(self) -> float:
        """GP 后验 vs 真实场的 RMSE。"""
        mean, _ = self.gp.predict_field()
        true = self.get_true_field()
        return float(np.sqrt(np.mean((mean - true) ** 2)))

    def record_comm_round(self):
        """记录一轮协商。"""
        self.n_comm_rounds += 1

    def make_weight_field(self, source: str = "gp",
                          shift: Tuple[float, float] = (0.0, 0.0)
                          ) -> np.ndarray:
        """
        构建权值场。
        source: "gp" 用 GP 后验均值, "true" 用真实场（Oracle）, "prior" 用先验
        """
        prior_dx = self.config.get("prior_offset_x",
                                   self.config.get("prior_offset", 0.0))
        prior_dy = self.config.get("prior_offset_y", 0.0)

        if source == "true":
            target_field = self.get_true_field()
        elif source == "prior":
            # 先验矩形，可故意偏移 prior_offset 米来模拟卫星先验不准
            target_field = np.zeros((self.grid.M, self.grid.N))
            # Prior rectangle centre; scenarios with a measured footprint set
            # it explicitly through prior_cx / prior_cy.
            cx_prior = self.config.get("prior_cx", 700.0) + prior_dx
            cy_prior = self.config.get("prior_cy", 1000.0) + prior_dy
            half_w = 150.0  # 矩形半宽（收紧，逼 USV 穿过真实油膜）
            half_h = 150.0
            j_min = max(0, int((cx_prior - half_w) / self.grid.cell_size))
            j_max = min(self.grid.N, int((cx_prior + half_w) / self.grid.cell_size))
            i_min = max(0, int((cy_prior - half_h) / self.grid.cell_size))
            i_max = min(self.grid.M, int((cy_prior + half_h) / self.grid.cell_size))
            target_field[i_min:i_max, j_min:j_max] = 0.8
        else:  # gp
            mean, _ = self.gp.predict_field(shift=shift)
            target_field = mean

        # 权值 = -浓度 + 排斥 + 障碍
        w = -target_field.copy()
        # 障碍高排斥
        w[self.grid.obstacle_mask] = 100.0
        w[self.grid.boundary_mask] = 50.0
        return w

    def reset_usvs(self, init_positions: List[Tuple[float, float]]):
        """重置 USV 到初始位置。"""
        for i, usv in enumerate(self.usvs):
            usv.x, usv.y = init_positions[i]
            usv.status = "IDLE"
            usv.target = None
            usv.total_energy = 0.0
            usv.total_distance = 0.0
            usv.samples = []
        self.gp.reset()
        self.n_comm_rounds = 0
        self.t = 0.0
