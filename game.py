"""Three-finger Morra and Matching pennies game payoff matrices."""

import numpy as np
from itertools import product

ACTIONS = tuple(product(range(1, 4), repeat=2))
LABELS = tuple(f"{i}-{j}" for i, j in ACTIONS)


def morra_matrix() -> np.ndarray:
    """Three-finger Morra row player's payoff matrix A."""

    A = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=np.int64)

    for i, (f1, g1) in enumerate(ACTIONS):
        for j, (f2, g2) in enumerate(ACTIONS):
            A[i, j] = (f1 + f2) * (int(g1 == f2) - int(g2 == f1))
    return A


def matching_pennies_matrix() -> np.ndarray:
    """Matching pennies row player's payoff matrix A."""

    return np.array([[1, -1], [-1, 1]], dtype=np.int64)
