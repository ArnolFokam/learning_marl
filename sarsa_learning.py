import numpy as np
from grid_world import GridWorldMDP


class SarsaAgent:
    """
    Educational implementation of SARSA (State-Action-Reward-State-Action).

    Formula:
    Q(s, a) <- Q(s, a) + alpha * [ r + gamma * Q(s', a') - Q(s, a) ]

    Key differences from DP:
    1. Model-free: No knowledge of p(s'|s,a) is required.
    2. Online: Learns from experience (episodes).
    3. On-policy: Uses the action (a') actually taken by the current policy.
    """

    def __init__(self, env: GridWorldMDP, gamma=0.9, epsilon=0.1):
        """
        Initializes a SARSA agent for a given MDP.

        Parameters:
        - env: GridWorldMDP instance defining S, A, p, r
        - gamma: discount factor γ ∈ [0,1)
        - epsilon: exploration probability for ε-greedy behavior policy
        """

        self.env = env
        self.n_s = env.n_s
        self.n_a = env.n_a
        self.terminals = env.terminals

        self.gamma = gamma
        self.epsilon = epsilon

        # Q-table
        self.Q = np.zeros((self.n_s, self.n_a))

        # Visit counts N(s, a) for adaptive alpha
        self.N = np.zeros((self.n_s, self.n_a))

    def select_action(self, s):
        """
        Epsilon-Greedy Action Selection:
        - With probability ε: explore (random action)
        - Otherwise: exploit (greedy w.r.t Q(s, ·))
        """
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_a)
        return np.argmax(self.Q[s])

    def run_episode(self, start_state=None):
        """
        Executes one episode of SARSA updates.

        Steps:
        1. Observe state s
        2. Select action a using behavior policy
        3. Take action, observe reward r and next state s'
        4. Select next action a' from s' (on-policy)
        5. Update Q(s,a) using: Q(s,a) += α [r + γ Q(s',a') - Q(s,a)]
        6. Transition s <- s', a <- a'
        7. Repeat until terminal state
        """
        if start_state is None:
            s = np.random.choice([i for i in range(self.n_s) if i not in self.terminals])
        else:
            s = start_state

        a = self.select_action(s)

        episode_updates = []

        while s not in self.terminals:
            s_prime, r = self.env.step(s, a)          # Environment interaction
            a_prime = self.select_action(s_prime)     # Next action (on-policy)

            self.N[s, a] += 1
            alpha = 1.0 / self.N[s, a]                # Adaptive learning rate

            target = r + self.gamma * self.Q[s_prime, a_prime]
            error = target - self.Q[s, a]
            update = alpha * error

            self.Q[s, a] += update
            episode_updates.append(update)

            s, a = s_prime, a_prime                   # Transition

            if len(episode_updates) > 1000:           # Safety guard
                break
    
    def learn(self, num_episodes=500):
        """
        Runs multiple episodes to learn Q(s,a) using on-policy SARSA.
        """

        for _ in range(num_episodes):
            self.run_episode()


if __name__ == "__main__":
    np.random.seed(42)

    env = GridWorldMDP(size=4)
    agent = SarsaAgent(env)

    agent.learn(2000)
