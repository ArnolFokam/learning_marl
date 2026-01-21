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

    def __init__(self, env: GridWorldMDP, gamma=0.95, epsilon=0.1, epsilon_decay=True, 
                 epsilon_schedule='linear', epsilon_decay_steps=500, alpha=None):
        """
        Initializes a Q-Learning agent operating on a given MDP.

        Parameters:
        - env: GridWorldMDP instance defining S, A, p, r
        - gamma: discount factor γ ∈ [0,1) (default 0.95 as per Figure 2.4)
        - epsilon: initial exploration probability for ε-greedy behavior policy
        - epsilon_decay: whether to decay epsilon
        - epsilon_schedule: 'linear' (1 to 0), 'linear_250' (1-k/250 to 0), or 'constant'
        - epsilon_decay_steps: number of steps for epsilon decay (default 500)
        - alpha: constant learning rate (if None, uses adaptive α_k(s,a) = 1/k)
        """

        self.env = env                                # External MDP definition

        self.n_s = env.n_s                            # |S|
        self.n_a = env.n_a                            # |A|
        self.terminals = env.terminals                # Terminal states ⊂ S

        # Hyperparameters
        self.gamma = gamma                            # Discount factor γ
        self.epsilon_initial = epsilon                # Initial exploration rate ε
        self.epsilon = epsilon                        # Current exploration rate ε
        self.epsilon_decay = epsilon_decay            # Whether to decay epsilon
        self.epsilon_schedule = epsilon_schedule      # Epsilon decay schedule type
        self.epsilon_decay_steps = epsilon_decay_steps # Steps for epsilon decay
        self.alpha_constant = alpha                   # Constant learning rate (None = adaptive)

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

    def run_episode(self, max_steps_per_episode=500, return_length=False):
        """
        Executes a single episode of interaction with the environment.
        
        Parameters:
        - max_steps_per_episode: Maximum steps allowed per episode
        - return_length: If True, returns (episode_return, episode_length)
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

        if return_length:
            return episode_return, timestep
        return episode_return


    def learn(
        self,
        num_timesteps,
        max_steps_per_episode,
        eval_every_n_steps,
        num_evals_per_steps,
        track_episode_length=False,
    ):
        """
        Runs multiple episodes of Q-Learning.

        Repeatedly samples trajectories from the environment and updates Q(s, a)
        using the off-policy Bellman optimality target.
        
        Implements epsilon decay based on epsilon_schedule:
        - 'linear': ϵ_t = 1 - t/epsilon_decay_steps (linearly from 1 to 0)
        - 'linear_250': ϵ_t = max(1 - t/250, 0)
        - 'constant': ϵ stays at initial value
        
        Parameters:
        - track_episode_length: If True, also returns episode lengths
        
        Returns:
        - episode_returns: dict mapping timestep -> average return
        - episode_lengths: dict mapping timestep -> average length (if track_episode_length=True)
        """

        # episode_returns and lengths are dictionaries
        episode_returns = {}
        episode_lengths = {} if track_episode_length else None

        # Initial state
        s = self.env.initial_state()
        timestep_in_episode = 0
        
        # Initialize epsilon for t=0 (textbook: ε^t = 1 − t/500, so ε^0 = 1)
        if self.epsilon_decay:
            if self.epsilon_schedule == 'linear':
                self.epsilon = 1.0
            elif self.epsilon_schedule == 'linear_250':
                self.epsilon = 1.0
        
        for t in range(1, num_timesteps + 1):
            
            # 1. Select action using behavior policy (with current epsilon)
            a = self.select_action(s, eval_mode=False)

            # 2. Interact with environment
            s_prime, r = self.env.step(s, a)

            # Update epsilon AFTER action selection for this step
            # This ensures epsilon is updated before the NEXT action selection
            # (textbook: ε^t = 1 − t/500)
            if self.epsilon_decay:
                if self.epsilon_schedule == 'linear':
                    self.epsilon = max(1.0 - t / self.epsilon_decay_steps, 0.0)
                elif self.epsilon_schedule == 'linear_250':
                    self.epsilon = max(1.0 - t / 250, 0.0)
                # For 'constant', epsilon stays at initial value

            # 3. Q-Learning Update (Off-policy TD control)
            self.N[s, a] += 1
            
            # Choose learning rate: constant or adaptive
            if self.alpha_constant is not None:
                alpha = self.alpha_constant
            else:
                alpha = 1.0 / self.N[s, a]

            # Terminal states have no future value
            if s_prime in self.terminals:
                target = r
            else:
                target = r + self.gamma * np.max(self.Q[s_prime])
            
            td_error = target - self.Q[s, a]
            self.Q[s, a] += alpha * td_error

            # Transition to next state
            timestep_in_episode += 1
            
            # Check termination and reset if needed
            if s_prime in self.terminals or timestep_in_episode >= max_steps_per_episode:
                s = self.env.initial_state()
                timestep_in_episode = 0
            else:
                s = s_prime
            
            # Evaluation: Run num_evals_per_steps episodes with greedy policy
            if t % eval_every_n_steps == 0:
                returns = []
                lengths = [] if track_episode_length else None
                
                for _ in range(num_evals_per_steps):
                    if track_episode_length:
                        ret, length = self.run_episode(
                            max_steps_per_episode=max_steps_per_episode, 
                            return_length=True
                        )
                        returns.append(ret)
                        lengths.append(length)
                    else:
                        ret = self.run_episode(max_steps_per_episode=max_steps_per_episode)
                        returns.append(ret)

                episode_returns[t] = np.mean(returns)
                if track_episode_length:
                    episode_lengths[t] = np.mean(lengths)
        
        if track_episode_length:
            return episode_returns, episode_lengths
        return episode_returns

if __name__ == "__main__":
    np.random.seed(42)

    # env = GridWorldMDP(size=4)
    env = MarsRoverMDP()
    # Using gamma=0.95 and epsilon decay as per Figure 2.4
    agent = QLearningAgent(
        env, 
        gamma=0.95, 
        epsilon=1.0, 
        epsilon_decay=True,
        epsilon_schedule='linear',
        epsilon_decay_steps=500,
        alpha=None  # Use adaptive learning rate
    )

    episode_returns = agent.learn(
        num_timesteps=500,
        max_steps_per_episode=500,
        eval_every_n_steps=20,
        num_evals_per_steps=100,
    )

    if len(episode_returns) > 0:

        plt.figure(figsize=(8,5))
        plt.plot(list(episode_returns.keys()), list(episode_returns.values()), marker="o")
        plt.xlabel("Environment time steps")
        plt.ylabel("Evaluation returns")
        plt.title("Q-Learning Episode Returns")
        plt.grid(True)
        plt.show()
