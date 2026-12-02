"""P1: 闭式最优协商轮次 K*。"""
import numpy as np


def closed_form_k(delta0: float, rho: float, c: float, alpha: float,
                  t_resp: float = 3600.0, dt_round: float = 10.0,
                  v_spill: float = 0.3, cell_size: float = 20.0) -> int:
    """
    计算闭式最优协商轮次。

    J(K) = (c + alpha) * K + C* + delta0 * rho^K

    最优 K* = ln(delta0 * ln(1/rho) / (c + alpha)) / ln(1/rho)

    Parameters
    ----------
    delta0 : float
        初始分配与最优分配的代价差。
    rho : float
        收敛率 (0 < rho < 1)，每轮代价下降比例。
    c : float
        每轮通信代价 (J/轮)。
    alpha : float
        每轮停机漂航代价 (J/轮)。
    t_resp : float
        响应时间窗 (秒)。
    dt_round : float
        每轮协商耗时 (秒)。
    v_spill : float
        油膜漂移速度 (m/s)。
    cell_size : float
        栅格尺寸 (米)。

    Returns
    -------
    K_star : int
        最优协商轮次。
    """
    if delta0 <= 0 or rho <= 0 or rho >= 1:
        return 0

    total_cost_per_round = c + alpha
    if total_cost_per_round <= 0:
        return 0

    # 闭式解
    ratio = delta0 * (-np.log(rho)) / total_cost_per_round
    if ratio <= 1.0:
        return 0

    k_star = np.log(ratio) / np.log(1.0 / rho)
    k_star = max(0.0, k_star)

    # 时间窗截断
    k_time = t_resp / dt_round
    # 油膜漂移截断
    k_spill = cell_size / (v_spill * dt_round + 1e-6)

    k_star = min(k_star, k_time, k_spill)
    return int(round(k_star))
