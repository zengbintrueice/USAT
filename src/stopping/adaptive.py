"""Uncertainty-adaptive negotiation budget (Proposition 3).

The closed-form round count is attenuated by a monotone decreasing gain of the
field uncertainty U(t):

    K_online(t) = K_closed * g(U(t)),   g(U) = exp(-ln2 * U / U_ref)

with g(0) = 1 (fully informed, keep negotiating) and g(U_ref) = 0.5 (prior
quality only, cut the negotiation short and go sampling). ``U_ref`` is the
posterior standard deviation of the un-informed prior, so the gain is
scale-free and does not depend on the absolute units of concentration.
"""
import numpy as np

LN2 = float(np.log(2.0))


def adaptive_k(k_closed: int, uncertainty: float, u_ref: float) -> int:
    """Attenuate the closed-form round budget by the field uncertainty.

    Parameters
    ----------
    k_closed : int
        Round count from the closed-form optimal-stopping solution.
    uncertainty : float
        Mean posterior standard deviation over the grid, U(t).
    u_ref : float
        Reference uncertainty (posterior std of the un-informed prior).

    Returns
    -------
    k_online : int
        Adaptive round count, always within [0, k_closed].
    """
    if k_closed <= 0:
        return 0
    if u_ref <= 0:
        return int(k_closed)
    gain = float(np.exp(-LN2 * max(0.0, uncertainty) / u_ref))
    return int(max(0, round(k_closed * gain)))
