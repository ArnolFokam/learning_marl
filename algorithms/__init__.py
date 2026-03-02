"""
Reinforcement learning algorithms.

Available algorithms
--------------------
PolicyIteration  --  Exact DP via Bellman equations (model-based)
QLearningAgent   --  Off-policy TD control  (model-free)
SarsaAgent       --  On-policy TD control   (model-free)
"""

from .dynamic_programming import PolicyIteration
from .q_learning import QLearningAgent
from .sarsa import SarsaAgent

__all__ = ["PolicyIteration", "QLearningAgent", "SarsaAgent"]
