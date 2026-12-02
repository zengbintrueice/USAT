"""Local target-exchange negotiation (anytime variant).

Each call performs at most ``passes`` complete pairwise sweeps, so that a single
negotiation round yields only a partial improvement. This mirrors the
exponential-convergence model used in the analysis, where the residual
assignment cost decays geometrically with the number of rounds.
"""
import numpy as np
from typing import List, Tuple
from ..env.usv import USV
from ..env.grid import EnvironmentGrid


def local_swap_round(usvs: List[USV],
                     grid: EnvironmentGrid,
                     weight_field: np.ndarray,
                     current_targets: List[Tuple[float, float]],
                     passes: int = 1
                     ) -> Tuple[List[Tuple[float, float]], float]:
    """Run up to ``passes`` pairwise exchange sweeps on the assignment.

    Parameters
    ----------
    usvs : list of USV
        Agents taking part in the negotiation.
    grid : EnvironmentGrid
        Discretised environment.
    weight_field : ndarray
        Current field (kept for API compatibility, not used by the swap rule).
    current_targets : list of (float, float)
        Current assignment, one target per agent.
    passes : int
        Number of complete pairwise sweeps performed in this round.

    Returns
    -------
    targets : list of (float, float)
        Updated assignment.
    delta : float
        Total cost reduction achieved in this round (metres).
    """
    n = len(usvs)
    targets = list(current_targets)

    def pair_cost(i: int, j: int) -> float:
        tx, ty = targets[j]
        return usvs[i].distance_to(tx, ty)

    old_total = sum(pair_cost(i, i) for i in range(n))

    for _ in range(max(1, passes)):
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                c_old = pair_cost(i, i) + pair_cost(j, j)
                c_new = pair_cost(i, j) + pair_cost(j, i)
                if c_new < c_old - 1e-6:
                    targets[i], targets[j] = targets[j], targets[i]
                    improved = True
        if not improved:
            break

    new_total = sum(pair_cost(i, i) for i in range(n))
    return targets, float(old_total - new_total)
