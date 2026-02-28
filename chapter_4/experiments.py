"""
Chapter 4 experiments: Game Theory & Minimax Strategies.

Demonstrates:
  - Rock-Paper-Scissors as a normal-form game
  - Minimax theorem: computing Nash equilibrium via Linear Programming
  - The unique Nash equilibrium p* = (1/3, 1/3, 1/3) with game value v* = 0

Run from the project root:
    python -m chapter_4.experiments
"""

from games.rock_paper_scissors import RockPaperScissorsNFG
from solvers.minimax import solve_minimax


def show_payoff_matrices():
    """Print payoff matrices for the 2-player RPS game."""
    print("\n" + "="*60)
    print("ROCK-PAPER-SCISSORS: PAYOFF MATRICES")
    print("="*60)
    game = RockPaperScissorsNFG(n_players=2)
    game.print_payoff_matrices()


if __name__ == "__main__":
    show_payoff_matrices()
    print()
    solve_minimax()
