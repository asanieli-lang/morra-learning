"""Regret Matching agent"""

import numpy as np


class RegretMatching:

    def __init__(self, utility : np.ndarray, ):
        ...

    def choose_action(self) -> int:
        ...


    def observe(self, opponent_action : int) -> None:
        ...