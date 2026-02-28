"""
Mathematical optimization solvers.

Available solvers
-----------------
solve_minimax  --  Compute Nash equilibrium mixed strategy via Linear Programming
"""

from .minimax import solve_minimax

__all__ = ["solve_minimax"]
