from abc import ABC, abstractmethod


class MDP(ABC):
    """
    Abstract base class for Markov Decision Processes.

    Subclasses must define the following instance attributes:
        n_s       : int  – number of states  |S|
        n_a       : int  – number of actions |A|
        terminals : set  – terminal states   ⊆ S

    and implement the four interface methods below.
    """

    @abstractmethod
    def initial_state(self) -> int:
        """Sample an initial (non-terminal) state."""

    @abstractmethod
    def transition_probability(self, s: int, a: int, s_prime: int) -> float:
        """Return p(s' | s, a)."""

    @abstractmethod
    def reward(self, s: int, a: int, s_prime: int) -> float:
        """Return r(s, a, s')."""

    @abstractmethod
    def step(self, s: int, a: int) -> tuple[int, float]:
        """Sample (s', r) from p(s', r | s, a)."""
