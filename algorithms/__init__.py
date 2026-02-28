"""
Reinforcement learning algorithms.

Available algorithms
--------------------
BellmanEquationsDP  --  Exact Policy Iteration via Bellman equations
QLearningAgent      --  Off-policy TD control (Q-Learning)
SarsaAgent          --  On-policy TD control (SARSA)
"""

from .dynamic_programming import BellmanEquationsDP
from .q_learning import QLearningAgent
from .sarsa import SarsaAgent

__all__ = ["BellmanEquationsDP", "QLearningAgent", "SarsaAgent"]
