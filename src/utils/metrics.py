"""指标计算工具。"""
import numpy as np
from typing import List, Dict


def compute_t90(coverage_history: List[float], times: List[float]) -> float:
    """计算达到 90% 覆盖所需时间。"""
    for cov, t in zip(coverage_history, times):
        if cov >= 0.9:
            return t
    return times[-1] if times else 0.0


def compute_rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    """计算 RMSE。"""
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def summarize_results(results: List[Dict]) -> Dict:
    """汇总多次实验结果，返回均值和标准差。"""
    if not results:
        return {}
    keys = ["t90", "total_distance", "total_energy", "n_comm_rounds", "rmse"]
    summary = {}
    for k in keys:
        vals = [r[k] for r in results if k in r]
        if vals:
            summary[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
            }
    return summary
