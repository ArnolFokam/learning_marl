import numpy as np
from games.base import NormalFormGame


class RockPaperScissorsNFG(NormalFormGame):
    """
    Rock-Paper-Scissors N-Player Normal-Form Game.

    This is a simultaneous-move game where n players each choose
    Rock (0), Paper (1), or Scissors (2).

    Game mechanics:
    - Rock beats Scissors
    - Scissors beats Paper
    - Paper beats Rock

    Scoring (for n players):
    - Each player gets +1 for each opponent they beat
    - Each player gets -1 for each opponent they lose to
    - 0 for ties with any opponent

    State space: Single state (the game itself)
    Action space: {0: Rock, 1: Paper, 2: Scissors} per player
    """

    def __init__(self, n_players=2):
        """
        Initialize the n-player rock-paper-scissors game.

        Args:
            n_players: Number of players in the game (default: 2)
        """
        self.n_players = n_players
        self.n_s = 1  # Single state (the game)
        self.n_a = 3  # Rock, Paper, Scissors

        # Action names for readability
        self.ROCK = 0
        self.PAPER = 1
        self.SCISSORS = 2
        self.action_names = {0: "Rock", 1: "Paper", 2: "Scissors"}

        # Normal-form games are single-shot, so no true "terminal" state
        # The game ends after one action, but state 0 is the playing state
        self.terminals = set()  # Empty - game logic handles termination

    def initial_state(self):
        """
        Return the initial state.
        In a normal-form game, there's only one state.
        """
        return 0

    def beats(self, action1, action2):
        """
        Check if action1 beats action2.

        Returns:
            1 if action1 beats action2
            -1 if action2 beats action1
            0 if tie
        """
        if action1 == action2:
            return 0

        # Rock beats Scissors
        if action1 == self.ROCK and action2 == self.SCISSORS:
            return 1
        # Scissors beats Paper
        if action1 == self.SCISSORS and action2 == self.PAPER:
            return 1
        # Paper beats Rock
        if action1 == self.PAPER and action2 == self.ROCK:
            return 1

        # Otherwise action2 beats action1
        return -1

    def transition_probability(self, s, joint_action, s_prime):
        """
        Transition probability p(s' | s, joint_action)

        In a single-shot normal-form game:
        - Game starts at state 0
        - After any joint action, transitions to terminal state with probability 1

        Args:
            s: Current state (always 0)
            joint_action: Tuple of actions for all players
            s_prime: Next state (always 0, terminal)

        Returns:
            1.0 if valid transition, 0.0 otherwise
        """
        if s == 0 and s_prime == 0:
            return 1.0
        return 0.0

    def reward(self, s, joint_action, s_prime, player_id):
        """
        Reward function r(s, joint_action, s') for a specific player.

        Args:
            s: Current state
            joint_action: Tuple/list of actions for all players
            s_prime: Next state
            player_id: Which player's reward to compute (0 to n_players-1)

        Returns:
            Reward for the specified player
        """
        if s in self.terminals:
            return 0.0

        # Get this player's action
        my_action = joint_action[player_id]

        # Compute reward: sum of outcomes against all other players
        total_reward = 0.0
        for i, opponent_action in enumerate(joint_action):
            if i != player_id:
                total_reward += self.beats(my_action, opponent_action)

        return total_reward

    def rewards(self, s, joint_action, s_prime):
        """
        Compute rewards for all players.

        Args:
            s: Current state
            joint_action: Tuple/list of actions for all players
            s_prime: Next state

        Returns:
            Array of rewards, one per player
        """
        return np.array([
            self.reward(s, joint_action, s_prime, player_id)
            for player_id in range(self.n_players)
        ])

    def step(self, s, joint_action):
        """
        Sample-based interaction function.

        Args:
            s: Current state
            joint_action: Tuple/list of actions for all players

        Returns:
            s_prime: Next state (terminal)
            rewards: Array of rewards for all players
        """
        if s in self.terminals:
            return s, np.zeros(self.n_players)

        # In this game, always transition to terminal state after one round
        s_prime = 0

        # Compute rewards for all players
        rewards = self.rewards(s, joint_action, s_prime)

        return s_prime, rewards

    def get_payoff_matrix(self, player_id, other_player_id):
        """
        Get the 2-player payoff matrix between two specific players.
        Assumes all other players' actions are fixed or marginalized.

        This is useful for analyzing pairwise interactions in n-player games.

        Args:
            player_id: First player
            other_player_id: Second player

        Returns:
            3x3 numpy array where entry [i,j] is the reward for player_id
            when player_id plays action i and other_player_id plays action j
        """
        if self.n_players != 2:
            raise NotImplementedError(
                "Payoff matrix visualization only implemented for 2-player games. "
                "For n>2 players, use step() or reward() directly."
            )

        payoff = np.zeros((self.n_a, self.n_a))
        for a1 in range(self.n_a):
            for a2 in range(self.n_a):
                joint_action = [a1, a2]
                payoff[a1, a2] = self.reward(0, joint_action, 0, player_id)

        return payoff

    def print_payoff_matrices(self):
        """
        Print the payoff matrices for all players (2-player game only).
        """
        if self.n_players != 2:
            print("Payoff matrix printing only supported for 2-player games.")
            return

        actions = ["Rock", "Paper", "Scissors"]

        for player_id in range(self.n_players):
            print(f"\nPlayer {player_id} Payoff Matrix:")
            print("              " + "  ".join(f"P{1-player_id}:{a:8s}" for a in actions))

            matrix = self.get_payoff_matrix(player_id, 1 - player_id)
            for i, action in enumerate(actions):
                print(f"P{player_id}:{action:8s}", end="  ")
                print("  ".join(f"{matrix[i, j]:9.1f}" for j in range(self.n_a)))

    def is_terminal(self, s):
        """
        Check if a state is terminal.

        Args:
            s: State to check

        Returns:
            True if terminal, False otherwise
        """
        # In single-shot normal-form game, state 0 is the only state
        # Game terminates after one round of actions
        return False  # State 0 is the active playing state
