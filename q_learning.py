import numpy as np
from matplotlib import pyplot as plt

from grid_world import GridWorldMDP
from mars_rover import MarsRoverMDP


class QLearningAgent:
    """
    Educational implementation of Q-Learning (Off-policy TD Control).
    
    Formula:
    Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') - Q(s, a) ]
    
    Key differences from SARSA:
    1. Off-policy: Learns the value of the optimal policy independently of the 
       agent's actions (it uses 'max' regardless of the next action taken).
    2. Exploitative Update: The update target is always based on the best 
       possible future action, even if the agent explores (takes a random step).
    """

    def __init__(self, env: GridWorldMDP, gamma=0.9, epsilon=0.1):
        """
        Initializes a Q-Learning agent operating on a given MDP.

        Parameters:
        - env: GridWorldMDP instance defining S, A, p, r
        - gamma: discount factor γ ∈ [0,1)
        - epsilon: exploration probability for ε-greedy behavior policy
        """

        self.env = env                                # External MDP definition

        self.n_s = env.n_s                            # |S|
        self.n_a = env.n_a                            # |A|
        self.terminals = env.terminals                # Terminal states ⊂ S

        # Hyperparameters
        self.gamma = gamma                            # Discount factor γ
        self.epsilon = epsilon                        # Exploration rate ε

        # State-action value function Q(s, a)
        self.Q = np.zeros((self.n_s, self.n_a))

        # State-action visit counts N(s, a) used for learning rate scheduling
        self.N = np.zeros((self.n_s, self.n_a))

    def select_action(self, s, eval_mode=False):
        """
        Epsilon-greedy action selection for the behavior policy.

        With probability ε:
            select a random action
        Otherwise:
            select argmax_a Q(s, a)
        """

        if np.random.rand() < self.epsilon and not eval_mode:
            return np.random.randint(self.n_a)

        return np.argmax(self.Q[s])

    def run_episode(self, max_steps_per_episode, eval_mode=False):
        """
        Executes a single episode of interaction with the environment.

        Loop:
        1. Observe current state s
        2. Select action a ~ ε-greedy(Q)
        3. Observe reward r and next state s'
        4. Apply Q-Learning update:
           Q(s, a) ← Q(s, a) + α [ r + γ max_a' Q(s', a') − Q(s, a) ]
        5. Transition to s'
        until a terminal state is reached
        """

        # Start at a random non-terminal state
        s = np.random.choice([i for i in range(self.n_s) if i not in self.terminals])

        timestep = 0
        episode_return = 0

        while s not in self.terminals and timestep < max_steps_per_episode:

            # 1. Select action using behavior policy
            a = self.select_action(s, eval_mode)

            # 2. Interact with environment
            s_prime, r = self.env.step(s, a)
            episode_return += self.gamma ** timestep * r

            if not eval_mode:
                print(self.Q)
                # 3. Q-Learning Update (Off-policy TD control)
                self.N[s, a] += 1
                alpha = 1.0 / self.N[s, a]

                # Target = r + γ max_a' Q(s', a')
                target = r + self.gamma * np.max(self.Q[s_prime])

                # Temporal Difference error
                error = target - self.Q[s, a]

                # Incremental update
                update = alpha * error
                self.Q[s, a] += update

            # Transition to next state
            s = s_prime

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
        Runs multiple episodes of Q-Learning.

        Repeatedly samples trajectories from the environment and updates Q(s, a)
        using the off-policy Bellman optimality target.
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
    np.random.seed(42)

    # env = GridWorldMDP(size=4)
    env = MarsRoverMDP()
    agent = QLearningAgent(env)

    episode_returns = agent.learn(
        num_episodes=5000,
        max_steps_per_episode=100,
        eval_every_n_steps=100,
        num_evals_per_steps=100,
    )

    if len(episode_returns) > 0:

        plt.figure(figsize=(8,5))
        plt.plot(list(episode_returns.keys()), list(episode_returns.values()), marker="o")
        plt.xlabel("Evaluation Step")
        plt.ylabel("Episode Return")
        plt.title("Q-Learning Episode Returns")
        plt.grid(True)
        plt.show()
