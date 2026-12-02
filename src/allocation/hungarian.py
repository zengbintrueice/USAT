"""匈牙利算法分配（scipy linear_sum_assignment）。"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Tuple
from ..env.usv import USV
from ..env.grid import EnvironmentGrid


def hungarian_allocation(usvs: List[USV], grid: EnvironmentGrid,
                         weight_field: np.ndarray) -> List[Tuple[float, float]]:
    """
    先筛选高优先级格（权值最低的 top-K），再用匈牙利算法最小化总距离。
    """
    n = len(usvs)
    free_cells = grid.free_cells()

    # 选权值最小的前 n*4 个候选格（高优先级区域）
    candidates = []
    for (i, j) in free_cells:
        w = weight_field[i, j]
        if w > 10.0:  # 跳过障碍高排斥格
            continue
        candidates.append((i, j, w))
    candidates.sort(key=lambda x: x[2])
    candidates = candidates[:n * 4]

    if len(candidates) < n:
        from .greedy import greedy_allocation
        return greedy_allocation(usvs, grid, weight_field)

    # 构建代价矩阵：只用距离（候选格已在高优先级区域内）
    cost = np.zeros((n, len(candidates)))
    for i, usv in enumerate(usvs):
        for k, (ci, cj, w) in enumerate(candidates):
            cx, cy = grid.ij_to_xy(ci, cj)
            cost[i, k] = usv.distance_to(cx, cy)

    row_ind, col_ind = linear_sum_assignment(cost)

    targets = []
    for i in range(n):
        k = col_ind[i]
        ci, cj, _ = candidates[k]
        tx, ty = grid.ij_to_xy(ci, cj)
        targets.append((tx, ty))
    return targets
