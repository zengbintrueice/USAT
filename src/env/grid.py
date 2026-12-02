"""栅格环境：二维矩阵、障碍物、权值场。"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class EnvironmentGrid:
    M: int = 100
    N: int = 100
    cell_size: float = 20.0  # 米

    def __post_init__(self):
        self.width = self.M * self.cell_size
        self.height = self.N * self.cell_size
        # 障碍物掩膜
        self.obstacle_mask = np.zeros((self.M, self.N), dtype=bool)
        # 边界掩膜
        self.boundary_mask = np.zeros((self.M, self.N), dtype=bool)
        # 权值场（负=高优先级，正=排斥）
        self.weight_field = np.zeros((self.M, self.N))

    def add_obstacle_rect(self, x_min: float, x_max: float,
                          y_min: float, y_max: float):
        """以米为单位添加矩形障碍物。"""
        i_min = int(y_min / self.cell_size)
        i_max = int(y_max / self.cell_size)
        j_min = int(x_min / self.cell_size)
        j_max = int(x_max / self.cell_size)
        i_min, i_max = max(0, i_min), min(self.M, i_max)
        j_min, j_max = max(0, j_min), min(self.N, j_max)
        self.obstacle_mask[i_min:i_max, j_min:j_max] = True

    def set_boundary(self, margin: int = 2):
        """设置边界禁入区。"""
        self.boundary_mask[:margin, :] = True
        self.boundary_mask[-margin:, :] = True
        self.boundary_mask[:, :margin] = True
        self.boundary_mask[:, -margin:] = True

    def is_free(self, i: int, j: int) -> bool:
        if i < 0 or i >= self.M or j < 0 or j >= self.N:
            return False
        return not self.obstacle_mask[i, j] and not self.boundary_mask[i, j]

    def xy_to_ij(self, x: float, y: float) -> Tuple[int, int]:
        j = int(x / self.cell_size)
        i = int(y / self.cell_size)
        return max(0, min(self.M - 1, i)), max(0, min(self.N - 1, j))

    def ij_to_xy(self, i: int, j: int) -> Tuple[float, float]:
        x = (j + 0.5) * self.cell_size
        y = (i + 0.5) * self.cell_size
        return x, y

    def free_cells(self) -> List[Tuple[int, int]]:
        """返回所有自由格坐标 (i, j)。"""
        ii, jj = np.where(~self.obstacle_mask & ~self.boundary_mask)
        return list(zip(ii.tolist(), jj.tolist()))
