"""
Minimax Strategy via Linear Programming
Solves for the Nash equilibrium in Rock-Paper-Scissors using LP.
"""

import numpy as np
from scipy.optimize import linprog
from games.rock_paper_scissors import RockPaperScissorsNFG


def solve_minimax():
    """Solve for minimax strategy using Linear Programming."""

    # Build payoff matrix
    game = RockPaperScissorsNFG(n_players=2)
    U = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            U[i, j] = game.reward(0, [i, j], 0, player_id=0)

    print("=" * 70)
    print("MINIMAX STRATEGY VIA LINEAR PROGRAMMING")
    print("=" * 70)

    print("\nPayoff Matrix U (rows: my actions, cols: opponent actions):")
    print("         Rock  Paper  Scissors")
    print(f"Rock     {U[0,0]:4.0f}   {U[0,1]:4.0f}    {U[0,2]:4.0f}")
    print(f"Paper    {U[1,0]:4.0f}   {U[1,1]:4.0f}    {U[1,2]:4.0f}")
    print(f"Scissors {U[2,0]:4.0f}   {U[2,1]:4.0f}    {U[2,2]:4.0f}")

    print("\n" + "-" * 70)
    print("Linear Program Formulation:")
    print("-" * 70)
    print("\nMaximin problem:")
    print("  maximize v")
    print("  subject to:")
    print("    sum_i U[i,j] * p[i] >= v  for all j  (worst-case constraint)")
    print("    sum_i p[i] = 1                        (probability constraint)")
    print("    p[i] >= 0                             (non-negativity)")

    print("\nStandard form for linprog (minimization):")
    print("  minimize: -v")
    print("  variables: [p_rock, p_paper, p_scissors, v]")

    # LP formulation
    # Variables: [p_0, p_1, p_2, v]
    # Objective: minimize -v
    c = np.array([0, 0, 0, -1])

    # Inequality: -U^T p + v * 1 <= 0  (i.e., U^T p >= v * 1)
    A_ub = np.hstack([-U.T, np.ones((3, 1))])
    b_ub = np.zeros(3)

    # Equality: sum(p) = 1
    A_eq = np.array([[1, 1, 1, 0]])
    b_eq = np.array([1])

    # Bounds: p >= 0, v unbounded
    bounds = [(0, None), (0, None), (0, None), (None, None)]

    print("\nConstraint matrices:")
    print(f"  A_ub (inequality):\n{A_ub}")
    print(f"  b_ub: {b_ub}")
    print(f"  A_eq (equality): {A_eq}")
    print(f"  b_eq: {b_eq}")

    print("\n" + "-" * 70)
    print("Solving...")
    print("-" * 70)

    # Solve
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                    bounds=bounds, method='highs')

    if result.success:
        print(f"\nSolver status: {result.message}")
        print(f"Iterations: {result.nit}")

        p = result.x[:3]
        v = result.x[3]

        print("\n" + "=" * 70)
        print("SOLUTION")
        print("=" * 70)
        print("\nOptimal Strategy (p*):")
        print(f"  p[Rock]     = {p[0]:.6f}")
        print(f"  p[Paper]    = {p[1]:.6f}")
        print(f"  p[Scissors] = {p[2]:.6f}")
        print(f"\nGame Value (v*): {v:.6f}")
        print("\nInterpretation:")
        print("  - This is the Nash equilibrium strategy")
        print("  - Guarantees expected payoff >= v against any opponent")
        print("  - No opponent can force payoff below v")
        print("=" * 70)
    else:
        print(f"Solver failed: {result.message}")


if __name__ == "__main__":
    solve_minimax()
