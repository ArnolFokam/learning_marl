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

    def run_episode(self, max_steps_per_episode=500):
        """
        Executes a single episode of interaction with the environment.
        """

        # Start at a random non-terminal state
        s = self.env.initial_state()

        timestep = 0
        episode_return = 0

        while s not in self.terminals and timestep < max_steps_per_episode:

            # 1. Select action using behavior policy (Always greedy for evaluation)
            a = self.select_action(s, eval_mode=True)

            # 2. Interact with environment
            s_prime, r = self.env.step(s, a)
            episode_return += (self.gamma ** timestep) * r
            
            # Transition to next state
            s = s_prime

            timestep += 1

        return episode_return


    def learn(
        self,
        num_timesteps,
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

        # Initial state
        s = self.env.initial_state()
        timestep_in_episode = 0
        
        for t in range(1, num_timesteps + 1):
            
            # 1. Select action using behavior policy
            a = self.select_action(s, eval_mode=False)

            # 2. Interact with environment
            s_prime, r = self.env.step(s, a)

            # 3. Q-Learning Update (Off-policy TD control)
            self.N[s, a] += 1
            alpha = 1.0 / self.N[s, a]

            # Terminal states have no future value
            if s_prime in self.terminals:
                target = r
            else:
                target = r + self.gamma * np.max(self.Q[s_prime])
            
            error = target - self.Q[s, a]
            self.Q[s, a] += alpha * error

            # Transition to next state
            s = s_prime
            timestep_in_episode += 1
            
            # Check termination
            if s in self.terminals or timestep_in_episode >= max_steps_per_episode:
                s = self.env.initial_state()
                timestep_in_episode = 0
            
            # Evaluation
            if t % eval_every_n_steps == 0:
                returns = []
                for _ in range(num_evals_per_steps):
                    expected_return = self.run_episode(max_steps_per_episode=max_steps_per_episode)
                    returns.append(expected_return)

                episode_returns[t] = np.mean(returns)
        
        return episode_returns

if __name__ == "__main__":
    np.random.seed(42)

    # env = GridWorldMDP(size=4)
    env = MarsRoverMDP()
    agent = QLearningAgent(env)

    episode_returns = agent.learn(
        num_timesteps=500,
        max_steps_per_episode=500,
        eval_every_n_steps=20,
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
