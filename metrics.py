import numpy as np


def empirical(actions: np.ndarray, n : int) -> np.ndarray:
    """Compute empirical action distributions after each round."""

    t = np.arange(1, len(actions) + 1)
    counts = np.cumsum(np.eye(n)[actions], axis=0)
    return counts / t[:, None]


def saddle_point_gap(A: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray | np.float64:
    """Compute saddle-point gap."""

    upper = (p2 @ A.T).max(axis=1)
    lower = (p1 @ A).min(axis=1)
    return np.maximum(upper - lower, 0)


def compute_metrics(A : np.ndarray, actions1: np.ndarray, actions2: np.ndarray) -> dict:

    p1 = empirical(actions1, A.shape[0])
    p2 = empirical(actions2, A.shape[1])
    gap = saddle_point_gap(A, p1, p2)

    # TODO remaining metrics

    return {
        "p1": p1,
        "p2": p2,
        "gap": gap
    }
