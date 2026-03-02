"""
Multi-agent game environments.

Base classes
------------
NormalFormGame  --  Abstract base for single-shot simultaneous-move games
MultiAgentEnv   --  Abstract base for multi-agent sequential environments

Available games
---------------
RockPaperScissorsNFG  --  N-player normal-form game          (Chapter 4)
LevelBasedForaging    --  Cooperative grid-world environment  (Chapter 5)
"""

from .base import NormalFormGame, MultiAgentEnv
from .rock_paper_scissors import RockPaperScissorsNFG
from .level_based_foraging import LevelBasedForaging

__all__ = ["NormalFormGame", "MultiAgentEnv", "RockPaperScissorsNFG", "LevelBasedForaging"]
