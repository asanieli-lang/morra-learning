import numpy as np
from time import perf_counter
from dataclasses import dataclass

from fictitious_play import FictitiousPlay, TieBreakingRule
from regret_matching import RegretMatching
from metrics import compute_metrics


@dataclass
class SimulationResult:
    actions1: np.ndarray
    actions2: np.ndarray
    metrics: dict
    time_elapsed: float


def _simulate(A : np.ndarray,
              player1 : FictitiousPlay | RegretMatching,
              player2 : FictitiousPlay | RegretMatching,
              rounds : int,
              ) -> SimulationResult:
    """Simulate the repeated interaction in two-player zero-sum matrix game."""

    if rounds < 1:
        raise ValueError("Number of rounds must be positive.")
    start = perf_counter()
    
    actions1 = np.empty(rounds, dtype=np.int16)
    actions2 = np.empty(rounds, dtype=np.int16)
    
    for r in range(rounds):
        i = player1.choose_action()
        j = player2.choose_action()
        actions1[r], actions2[r] = i, j
       
        player1.observe(j)
        player2.observe(i)

    metrics = compute_metrics(A, actions1, actions2)
    return SimulationResult(actions1, actions2, metrics, perf_counter() - start)


def run_fp(A : np.ndarray,
           rounds : int,
           initial : tuple[int, int] = (0, 0), 
           tie_break : TieBreakingRule = "first",
           seeds : tuple[int, int] = (0, 1),
           ) -> SimulationResult:
    """Run the Fictitiou Play simulation."""

    return _simulate(A, FictitiousPlay(A, initial[0], tie_break, seeds[0]),
                    FictitiousPlay(-A.T, initial[1], tie_break, seeds[1]), rounds)
