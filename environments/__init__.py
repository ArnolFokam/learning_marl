"""
Reusable MDP environments.

Base class
----------
MDP            --  Abstract base class for all environments

Available environments
----------------------
GridWorldMDP   --  Deterministic 4×4 grid navigation (Chapter 2)
MarsRoverMDP   --  Stochastic 6-state rover problem   (Chapter 2)
"""

from .base import MDP
from .grid_world import GridWorldMDP
from .mars_rover import MarsRoverMDP

__all__ = ["MDP", "GridWorldMDP", "MarsRoverMDP"]
