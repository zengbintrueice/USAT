"""人工势场法（APF）：边动边算的 baseline。"""
import numpy as np
from typing import List, Tuple
from ..env.usv import USV
from ..env.grid import EnvironmentGrid


def apf_step(usv: USV, grid: EnvironmentGrid,
             weight_field: np.ndarray,
             other_usvs: List[USV]) -> Tuple[float, float]:
    """
    计算 USV 在势场下的下一步方向。
    返回 (dx, dy) 单位方向向量。
    """
    # 吸引力：指向权值最小的区域
    i, j = grid.xy_to_ij(usv.x, usv.y)

    # 在邻域内找权值最低的格作为目标方向
    r = 5
    best_w = np.inf
    best_dir = np.array([0.0, 0.0])
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            ni, nj = i + di, j + dj
            if not grid.is_free(ni, nj):
                continue
            w = weight_field[ni, nj]
            if w < best_w:
                best_w = w
                nx, ny = grid.ij_to_xy(ni, nj)
                dx = nx - usv.x
                dy = ny - usv.y
                dist = np.sqrt(dx ** 2 + dy ** 2)
                if dist > 1e-6:
                    best_dir = np.array([dx / dist, dy / dist])

    # 排斥力：远离其他 USV
    rep = np.array([0.0, 0.0])
    for other in other_usvs:
        if other.id == usv.id:
            continue
        dx = usv.x - other.x
        dy = usv.y - other.y
        d = np.sqrt(dx ** 2 + dy ** 2)
        if d < 200.0 and d > 1e-6:
            rep += np.array([dx, dy]) / (d ** 2)

    # 合成
    direction = best_dir * 1.0 + rep * 500.0
    norm = np.linalg.norm(direction)
    if norm > 1e-6:
        direction = direction / norm
    return float(direction[0]), float(direction[1])
