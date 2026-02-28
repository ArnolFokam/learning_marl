"""
Multi-agent game environments.

Available games
---------------
RockPaperScissorsNFG  --  N-player normal-form game          (Chapter 4)
LevelBasedForaging    --  Cooperative grid-world environment  (Chapter 5)
"""

from .rock_paper_scissors import RockPaperScissorsNFG
from .level_based_foraging import LevelBasedForaging

__all__ = ["RockPaperScissorsNFG", "LevelBasedForaging"]
