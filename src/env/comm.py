"""通信图：邻接矩阵 + BFS 连通判定。"""
import numpy as np
from collections import deque
from typing import List
from .usv import USV


class CommunicationGraph:
    def __init__(self, usvs: List[USV]):
        self.usvs = usvs
        self.n = len(usvs)
        self.adj = np.zeros((self.n, self.n), dtype=bool)

    def build_adjacency(self):
        """根据当前位置和通信半径构建邻接矩阵。"""
        self.adj.fill(False)
        R_c = self.usvs[0].R_c if self.usvs else 0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                d = self.usvs[i].distance_to(self.usvs[j].x, self.usvs[j].y)
                if d <= R_c:
                    self.adj[i, j] = True
                    self.adj[j, i] = True

    def is_connected(self) -> bool:
        """BFS 判定图是否连通。"""
        if self.n == 0:
            return True
        visited = set()
        q = deque([0])
        visited.add(0)
        while q:
            u = q.popleft()
            for v in range(self.n):
                if self.adj[u, v] and v not in visited:
                    visited.add(v)
                    q.append(v)
        return len(visited) == self.n

    def connected_components(self) -> List[List[int]]:
        """返回连通分量列表。"""
        visited = set()
        components = []
        for start in range(self.n):
            if start in visited:
                continue
            comp = []
            q = deque([start])
            visited.add(start)
            while q:
                u = q.popleft()
                comp.append(u)
                for v in range(self.n):
                    if self.adj[u, v] and v not in visited:
                        visited.add(v)
                        q.append(v)
            components.append(comp)
        return components

    def will_break_connectivity(self, usv_idx: int, new_x: float,
                                 new_y: float) -> bool:
        """模拟某艇移动到新位置后，图是否还连通。"""
        # 保存旧位置
        old_x, old_y = self.usvs[usv_idx].x, self.usvs[usv_idx].y
        self.usvs[usv_idx].x = new_x
        self.usvs[usv_idx].y = new_y
        self.build_adjacency()
        connected = self.is_connected()
        # 恢复旧位置
        self.usvs[usv_idx].x = old_x
        self.usvs[usv_idx].y = old_y
        self.build_adjacency()
        return not connected
