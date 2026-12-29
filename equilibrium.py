"""Exact minimax equilibrium computed using linear programming."""

import numpy as np
from scipy.optimize import linprog

Equilibrium = tuple[np.ndarray, np.ndarray, float]


def compute_equilibrium(A : np.ndarray) -> Equilibrium:
    """Compute exact minimax equilibrium via LP."""
    
    A = np.asarray(A, dtype=float)
    m, n = A.shape

    # --- row player ---
    row = linprog( # vars: x = [p1_1, ..., p1_m, v1]
        # obj: min -v1
        c = np.r_[np.zeros(m), -1.0],
        # - A.T @ p1 + v1 <= 0
        A_ub = np.column_stack((-A.T, np.ones(n))),
        b_ub = np.zeros(n),
        # sum(p1) = 1
        A_eq = [np.r_[np.ones(m), 0.0]],
        b_eq=[1.0],
        # p1 >= 0, v1 real val
        bounds = [(0, None)] * m + [(None, None)], method="highs",
    )

    # --- column player ---
    col = linprog( # vars: x = [p2_1, ..., p2_n, v2]
        # obj: min v2
        c = np.r_[np.zeros(n), 1.0],
        # A @ p2 - v2 <= 0
        A_ub = np.column_stack((A, -np.ones(m))),
        b_ub = np.zeros(m),
        # sum(p2) = 1
        A_eq = [np.r_[np.ones(n), 0.0]],
        b_eq = [1.0],
        # p2 >= 0, v2 real val
        bounds = [(0, None)] * n + [(None, None)], method="highs",
    )

    if not row.success or not col.success:
        raise RuntimeError(f"LP failed: {row.message}; {col.message}")

    p1, p2 = row.x[:-1], col.x[:-1] # eq prob distrs
    v1, v2 = row.x[-1], col.x[-1]   # game values
    gap = (A @ p2).max() - (p1 @ A).min()
    
    if (abs(v1 - v2) > 1e-8 
        or not np.isclose(p1.sum(), 1) or not np.isclose(p2.sum(), 1) 
        or p1.min() < -1e-9 or p2.min() < -1e-9
        or gap > 1e-8):
        raise AssertionError("Invalid minimax LP solution")

    return p1, p2, float((v1 + v2) / 2)
