import numpy as np


class QLearningAgent:
    """
    Q-Learning — Off-policy TD Control  (Algorithm 2.3, Albrecht et al.)

    Update rule:
        Q(s, a) ← Q(s, a) + α · [r + γ · max_{a'} Q(s', a') − Q(s, a)]

    Off-policy: the target uses max_{a'} (greedy), regardless of the
    exploratory action actually taken.  This lets the agent learn Q*
    while still exploring.
    """

    def __init__(self, n_states: int, n_actions: int,
                 gamma: float = 0.95,
                 alpha: float | None = 0.1,
                 epsilon: float = 1.0):
        """
        Parameters
        ----------
        n_states  : |S|
        n_actions : |A|
        gamma     : discount factor γ
        alpha     : learning rate α; pass None for adaptive α = 1/N(s,a)
        epsilon   : initial exploration probability ε
        """
        self.n_states  = n_states
        self.n_actions = n_actions
        self.gamma     = gamma
        self.alpha     = alpha
        self.epsilon   = epsilon

        self.Q = np.zeros((n_states, n_actions))            # Q(s, a)
        self.N = np.zeros((n_states, n_actions), dtype=int) # N(s, a) visit counts

    # ------------------------------------------------------------------
    # Core interface  (matches book pseudocode)
    # ------------------------------------------------------------------

    def act(self, state: int, eval_mode: bool = False) -> int:
        """
        ε-greedy action selection.

        Parameters
        ----------
        state     : current state s
        eval_mode : if True, act greedily (ε = 0)
        """
        if not eval_mode and np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.Q[state]))

    def learn(self, state: int, action: int,
              reward: float, next_state: int, done: bool) -> None:
        """
        Single-step Q-Learning update.

        Q(s, a) ← Q(s, a) + α · [r + γ · max_{a'} Q(s', a') − Q(s, a)]

        Parameters
        ----------
        state      : s
        action     : a
        reward     : r
        next_state : s'
        done       : True if s' is terminal
        """
        self.N[state, action] += 1
        alpha  = self.alpha if self.alpha is not None else 1.0 / self.N[state, action]
        target = reward if done else reward + self.gamma * np.max(self.Q[next_state])
        self.Q[state, action] += alpha * (target - self.Q[state, action])

    def schedule_hyperparameters(self, timestep: int, max_timesteps: int) -> None:
        """
        Linear ε decay:  ε(t) = max(1 − t / T, 0)

        Call once per environment step before act().
        """
        self.epsilon = max(1.0 - timestep / max_timesteps, 0.0)
