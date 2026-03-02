import numpy as np
from environments.base import MDP


class MarsRoverMDP(MDP):
    """
    Mars Rover Markov Decision Process based on Figure 2.3.
    Matches the interface of GridWorldMDP.
    """

    def __init__(self):
        # State mapping for clarity
        self.START = 0
        self.SITE_A = 1
        self.SITE_B = 2
        self.IMMOBILE = 3   # Terminal
        self.DESTROYED = 4  # Terminal
        self.BASE = 5       # Terminal

        self.n_s = 6
        self.n_a = 2        # 0: Left, 1: Right
        self.terminals = {self.IMMOBILE, self.DESTROYED, self.BASE}

    def initial_state(self):
        return self.START

    def transition_probability(self, s, a, s_prime):
        """
        Transition probability p(s' | s, a)
        Reflects the 'p' values from the MDP diagram.
        """
        if s in self.terminals:
            return 0.0

        # Logic for START (State 0)
        if s == self.START:
            if a == 0: # Left
                if s_prime == self.SITE_A: return 0.9
                if s_prime == self.IMMOBILE: return 0.1
            elif a == 1: # Right
                if s_prime == self.BASE: return 0.5
                if s_prime == self.DESTROYED: return 0.5

        # Logic for SITE A (State 1)
        elif s == self.SITE_A:
            if a == 0: # Left
                if s_prime == self.START: return 1.0
            elif a == 1: # Right
                if s_prime == self.SITE_B: return 0.8
                if s_prime == self.IMMOBILE: return 0.2

        # Logic for SITE B (State 2)
        elif s == self.SITE_B:
            if a == 0: # Left
                if s_prime == self.SITE_A: return 1.0
            elif a == 1: # Right
                if s_prime == self.BASE: return 1.0

        return 0.0

    def reward(self, s, a, s_prime):
        """
        Reward function r(s, a, s')
        Reflects the 'r' values from the MDP diagram.
        """
        if s in self.terminals:
            return 0.0

        # Rewards are determined by the outcome state s_prime
        if s_prime == self.BASE:
            return 10.0
        elif s_prime == self.DESTROYED:
            return -10.0
        elif s_prime == self.IMMOBILE:
            return -3.0

        # Standard movement between non-terminal states (white circles)
        return -1.0

    def step(self, s, a):
        """
        Sample-based interaction function.
        Used for Sarsa and Q-learning updates.
        """
        if s in self.terminals:
            return s, 0.0

        # Get all possible next states
        possible_next_states = np.arange(self.n_s)

        # Get probabilities for this (s, a) pair
        probs = [self.transition_probability(s, a, sp) for sp in possible_next_states]

        # Sample the next state based on the probability distribution
        s_prime = np.random.choice(possible_next_states, p=probs)

        # Get the reward for this specific transition
        r = self.reward(s, a, s_prime)

        return s_prime, r
