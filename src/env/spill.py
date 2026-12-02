"""真实油膜模型（仿真上帝视角）。"""
import numpy as np
from dataclasses import dataclass


@dataclass
class OilSpill:
    x0: float = 1200.0
    y0: float = 1000.0
    M: float = 1.0
    sigma0: float = 150.0
    D_x: float = 0.05
    D_y: float = 0.03
    u_c: float = 0.3
    v_c: float = 0.0
    shape: str = "bimodal"
    # Real-geometry mode: list of rotated anisotropic Gaussian blobs, each
    #   {"dx": m, "dy": m, "a": sigma along major axis (m),
    #    "b": sigma along minor axis (m), "theta": deg, "amp": float}
    blobs: tuple = ()
    bimodal_offset_x: float = 200.0
    bimodal_offset_y: float = -100.0
    bimodal_weight: float = 0.6

    def center(self, t: float) -> tuple:
        """t 时刻油膜中心位置。"""
        return self.x0 + self.u_c * t, self.y0 + self.v_c * t

    def sigma(self, t: float) -> tuple:
        """t 时刻油膜标准差。"""
        return self.sigma0 + self.D_x * np.sqrt(t), self.sigma0 + self.D_y * np.sqrt(t)

    def concentration(self, x: float, y: float, t: float) -> float:
        """计算 (x, y) 在 t 时刻的油膜浓度。"""
        cx, cy = self.center(t)
        sx, sy = self.sigma(t)

        # 主高斯
        c1 = self._gaussian(x, y, cx, cy, sx, sy, self.M)

        if self.shape == "gaussian":
            return c1
        elif self.shape == "bimodal":
            # 第二个高斯峰
            cx2 = cx + self.bimodal_offset_x
            cy2 = cy + self.bimodal_offset_y
            c2 = self._gaussian(x, y, cx2, cy2, sx * 0.7, sy * 0.7,
                                self.M * self.bimodal_weight)
            return c1 + c2
        elif self.shape == "real":
            # Blob decomposition of a real slick footprint. Aspect ratios and
            # axis lengths are taken from the PANGAEA 980773 annotation table.
            c = 0.0
            for bl in self.blobs:
                cx_b = cx + bl["dx"] + self.u_c * 0.0
                cy_b = cy + bl["dy"]
                th = np.deg2rad(bl.get("theta", 0.0))
                ddx = x - cx_b
                ddy = y - cy_b
                xr = ddx * np.cos(th) + ddy * np.sin(th)
                yr = -ddx * np.sin(th) + ddy * np.cos(th)
                c += bl["amp"] * np.exp(-(xr ** 2 / (2 * bl["a"] ** 2)
                                          + yr ** 2 / (2 * bl["b"] ** 2)))
            return c
        elif self.shape == "curved":
            # 弯曲条带：沿圆弧分布的多个高斯
            c = 0.0
            angles = np.linspace(-0.5, 0.5, 5)
            for a in angles:
                rx = 300.0
                px = cx + rx * np.sin(a)
                py = cy + rx * (1 - np.cos(a))
                c += self._gaussian(x, y, px, py, sx * 0.5, sy * 0.5,
                                    self.M / 5)
            return c
        else:
            return c1

    def concentration_field(self, grid, t: float) -> np.ndarray:
        """在整个栅格上计算浓度场。"""
        field = np.zeros((grid.M, grid.N))
        for i in range(grid.M):
            for j in range(grid.N):
                x, y = grid.ij_to_xy(i, j)
                field[i, j] = self.concentration(x, y, t)
        return field

    @staticmethod
    def _gaussian(x, y, cx, cy, sx, sy, amp):
        return amp * np.exp(-((x - cx) ** 2 / (2 * sx ** 2)
                              + (y - cy) ** 2 / (2 * sy ** 2)))
