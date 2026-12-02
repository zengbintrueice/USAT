"""贪心分配：每艘 USV 选最近的高优先级格。"""
import numpy as np
from typing import List, Tuple
from ..env.usv import USV
from ..env.grid import EnvironmentGrid


def greedy_allocation(usvs: List[USV], grid: EnvironmentGrid,
                      weight_field: np.ndarray) -> List[Tuple[float, float]]:
    """
    贪心分配：先筛选高优先级格（权值最低的 top-K），
    再在候选格里按距离贪心分配。
    """
    free_cells = grid.free_cells()
    # 按权值排序（权值小=优先级高）
    cell_costs = []
    for (i, j) in free_cells:
        w = weight_field[i, j]
        # 跳过障碍高排斥格
        if w > 10.0:
            continue
        cell_costs.append((i, j, w))
    cell_costs.sort(key=lambda x: x[2])

    # 取前 N*3 个高优先级格作为候选
    n = len(usvs)
    candidates = cell_costs[:n * 3]
    if not candidates:
        # 退化：全部自由格
        candidates = [(i, j, weight_field[i, j]) for (i, j) in free_cells]

    targets = []
    used = set()
    for usv in usvs:
        best = None
        best_cost = np.inf
        for (i, j, w) in candidates:
            if (i, j) in used:
                continue
            x, y = grid.ij_to_xy(i, j)
            d = usv.distance_to(x, y)
            # 代价 = 距离（在高优先级区域内选最近的）
            if d < best_cost:
                best_cost = d
                best = (i, j, x, y)
        if best is not None:
            used.add((best[0], best[1]))
            targets.append((best[2], best[3]))
        else:
            targets.append((usv.x, usv.y))
    return targets
