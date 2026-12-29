"""Fictitious Play agent implementation."""

import numpy as np
from typing import Literal, get_args

TieBreakingRule = Literal["first", "random"]


class FictitiousPlay:

    def __init__(self, utility : np.ndarray, initial_action : int,
                  tie_break: TieBreakingRule = "first", seed : int = 0):
        
        self.utility = utility # rows = own actions, columns = opponent actions
        
        if tie_break not in get_args(TieBreakingRule):
            raise ValueError(f"Invalid tie-breaking rule: {tie_break}")

        if not 0 <= initial_action < utility.shape[0]:
            raise ValueError(f"Invalid initial action: {initial_action}")
    
        self.initial_action = initial_action
        self.tie_break = tie_break
        self.rng = np.random.default_rng(seed)
        self.op_action_counts = np.zeros(self.utility.shape[1], dtype=np.int64)
        self.scores = np.zeros(self.utility.shape[0], dtype=self.utility.dtype) # utility @ op_action_counts
        self.rounds = 0


    def choose_action(self) -> int:
        """Returns the best response action to the opponent's emp. action distr."""

        if self.rounds == 0:
            return self.initial_action

        if self.tie_break == "first":
            return int(np.argmax(self.scores))

        ties = np.flatnonzero(self.scores == self.scores.max())
        return int(self.rng.choice(ties))


    def observe(self, opponent_action : int) -> None:
        """Observe opponent's played action and update action counts."""

        self.op_action_counts[opponent_action] += 1
        self.scores += self.utility[:, opponent_action]
        self.rounds += 1
