import numpy as np
from environments.base import MDP


class GridWorldMDP(MDP):
    """
    Finite GridWorld Markov Decision Process.

    Mathematical definition:
    - State space:      S = {0, 1, ..., size^2 - 1}
    - Action space:     A = {Up, Down, Left, Right}
    - Transition model: p(s', r | s, a)
    - Reward function:  r(s, a, s')

    This class defines ONLY the environment dynamics.
    No learning, no planning, no value functions.
    """

    def __init__(self, size=4):
        self.size = size
        self.n_s = size * size
        self.n_a = 4

        # Action effects: Up, Down, Left, Right
        self.actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        # Terminal states
        self.terminals = {0, self.n_s - 1}

    def initial_state(self):
        return np.random.choice([i for i in range(self.n_s) if i not in self.terminals])

    def transition_probability(self, s, a, s_prime):
        """
        Transition probability p(s' | s, a)

        Deterministic dynamics:
        - Exactly one next state has probability 1
        - All others have probability 0
        """

        if s in self.terminals:
            return 0.0

        r, c = divmod(s, self.size)
        dr, dc = self.actions[a]

        nr = min(max(r + dr, 0), self.size - 1)
        nc = min(max(c + dc, 0), self.size - 1)

        target_state = nr * self.size + nc
        return 1.0 if s_prime == target_state else 0.0

    def reward(self, s, a, s_prime):
        """
        Reward function r(s, a, s')

        Definition:
        - 0 for terminal transitions
        - -1 for every non-terminal step
        """

        if s in self.terminals:
            return 0.0
        return 0.0 if s_prime in self.terminals else -1.0

    def step(self, s, a):
        """
        Sample-based interaction function.

        Returns:
        - next state s'
        - reward r

        This is consistent with p(s', r | s, a)
        but exposes a generative interface for TD methods.
        """

        if s in self.terminals:
            return s, 0.0

        r, c = divmod(s, self.size)
        dr, dc = self.actions[a]

        nr = min(max(r + dr, 0), self.size - 1)
        nc = min(max(c + dc, 0), self.size - 1)

        s_prime = nr * self.size + nc
        reward = 0.0 if s_prime in self.terminals else -1.0

        return s_prime, reward
