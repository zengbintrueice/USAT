"""可达域约束：检查目标格是否保持网络连通。"""
import numpy as np
from typing import List, Tuple
from ..env.usv import USV
from ..env.comm import CommunicationGraph


def check_reachability(usvs: List[USV], targets: List[Tuple[float, float]],
                       comm_graph: CommunicationGraph) -> bool:
    """
    检查所有 USV 移动到各自目标后，网络是否仍连通。
    """
    n = len(usvs)
    # 保存旧位置
    old_positions = [(u.x, u.y) for u in usvs]

    # 模拟移动到目标
    for i in range(n):
        usvs[i].x, usvs[i].y = targets[i]

    comm_graph.build_adjacency()
    connected = comm_graph.is_connected()

    # 恢复旧位置
    for i in range(n):
        usvs[i].x, usvs[i].y = old_positions[i]
    comm_graph.build_adjacency()

    return connected


def project_to_reachable(usvs: List[USV],
                         targets: List[Tuple[float, float]],
                         comm_graph: CommunicationGraph,
                         R_c: float) -> List[Tuple[float, float]]:
    """
    如果直达目标会断网，把目标沿原方向投影到最近的连通位置
    （即离当前位置不超过 R_c 的点）。
    """
    projected = []
    for i, usv in enumerate(usvs):
        tx, ty = targets[i]
        dx = tx - usv.x
        dy = ty - usv.y
        dist = np.sqrt(dx ** 2 + dy ** 2)
        if dist <= R_c:
            projected.append((tx, ty))
        else:
            # 截断到 R_c 距离
            scale = R_c / dist
            new_x = usv.x + dx * scale
            new_y = usv.y + dy * scale
            projected.append((new_x, new_y))
    return projected
