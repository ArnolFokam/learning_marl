from abc import ABC, abstractmethod
import numpy as np


class NormalFormGame(ABC):
    """
    Abstract base class for N-player normal-form games.

    A normal-form game is a single-shot simultaneous-move game.
    All players choose an action at the same time and receive a reward.

    Subclasses must define:
        n_players : int – number of players
        n_s       : int – number of states (typically 1 for stateless games)
        n_a       : int – number of actions per player
        terminals : set – terminal states
    """

    @abstractmethod
    def initial_state(self) -> int:
        """Return the initial game state."""

    @abstractmethod
    def step(self, s: int, joint_action) -> tuple[int, np.ndarray]:
        """
        Execute a joint action and return (next_state, rewards).

        Parameters
        ----------
        joint_action : sequence of length n_players
        """

    @abstractmethod
    def reward(self, s: int, joint_action, s_prime: int, player_id: int) -> float:
        """Return the reward for player `player_id` given a joint action."""

    @abstractmethod
    def rewards(self, s: int, joint_action, s_prime: int) -> np.ndarray:
        """Return rewards for all players as an array of shape (n_players,)."""


class MultiAgentEnv(ABC):
    """
    Abstract base class for multi-agent environments (gymnasium-style).

    Subclasses must define:
        n_agents : int – number of agents
        obs_size : int – observation vector size per agent
    """

    @abstractmethod
    def reset(self) -> list[np.ndarray]:
        """Reset the environment and return initial observations."""

    @abstractmethod
    def step(self, actions) -> tuple[list[np.ndarray], list[float], bool, dict]:
        """
        Advance by one step.

        Returns
        -------
        observations : list of per-agent observation arrays
        rewards      : list of per-agent floats
        done         : bool
        info         : dict
        """

    @abstractmethod
    def render(self) -> None:
        """Render the current environment state."""
