import numpy as np
from grid_world import GridWorldMDP
from mars_rover import MarsRoverMDP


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

    def __init__(self, env: GridWorldMDP | MarsRoverMDP, gamma=0.9, epsilon=0.1):
        """
        Initializes a SARSA agent for a given MDP.

        Parameters:
        - env: GridWorldMDP or MarsRoverMDP instance defining S, A, p, r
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

    def select_action(self, s, eval_mode=False):
        """
        Epsilon-Greedy Action Selection:
        - With probability ε: explore (random action)
        - Otherwise: exploit (greedy w.r.t Q(s, ·))
        """
        if np.random.rand() < self.epsilon and not eval_mode:
            return np.random.randint(self.n_a)
        return np.argmax(self.Q[s])

    def run_episode(self, max_steps_per_episode, eval_mode=False):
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

        s = self.env.initial_state()

        a = self.select_action(s, eval_mode)

        episode_return = 0.0
        timestep = 0

        while s not in self.terminals and timestep < max_steps_per_episode:
            s_prime, r = self.env.step(s, a)          # Environment interaction
            a_prime = self.select_action(s_prime, eval_mode)     # Next action (on-policy)

            episode_return += r  # Undiscounted return
            
            if not eval_mode:
                self.N[s, a] += 1
                alpha = 1.0 / self.N[s, a]                # Adaptive learning rate

                target = r + self.gamma * self.Q[s_prime, a_prime]
                error = target - self.Q[s, a]
                update = alpha * error

                self.Q[s, a] += update

            s, a = s_prime, a_prime                   # Transition

            timestep += 1
        
        return episode_return, timestep
    
    def learn(
        self,
        num_episodes,
        max_steps_per_episode,
        eval_every_n_steps,
        num_evals_per_steps,
    ):
        """
        Runs multiple episodes of SARSA.
        """

        # episode_returns is a dictionary of episode returns
        episode_returns = {}

        # total_timesteps is the number of timesteps since the start of training
        total_timesteps = 0

        for _ in range(num_episodes):
            
            _, timesteps = self.run_episode(max_steps_per_episode=max_steps_per_episode, eval_mode=False)
            total_timesteps += timesteps

            if total_timesteps % eval_every_n_steps == 0:
                returns = []
                
                for _ in range(num_evals_per_steps):
                    expected_return, _ = self.run_episode(max_steps_per_episode=max_steps_per_episode, eval_mode=True)
                    returns.append(expected_return)

                episode_returns[total_timesteps] = np.mean(returns)
        
        return episode_returns


if __name__ == "__main__":
    from matplotlib import pyplot as plt
    np.random.seed(42)

    # env = GridWorldMDP(size=4)
    env = MarsRoverMDP()
    agent = SarsaAgent(env)

    episode_returns = agent.learn(
        num_episodes=2000,
        max_steps_per_episode=100,
        eval_every_n_steps=100,
        num_evals_per_steps=10,
    )

    if len(episode_returns) > 0:
        plt.figure(figsize=(8,5))
        plt.plot(list(episode_returns.keys()), list(episode_returns.values()), marker="o")
        plt.xlabel("Evaluation Step")
        plt.ylabel("Episode Return")
        plt.title("SARSA Episode Returns")
        plt.grid(True)
        plt.show()
