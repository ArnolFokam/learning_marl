import numpy as np


class SarsaAgent:
    """
    SARSA (On-policy TD Control).
    
    Q(s, a) <- Q(s, a) + alpha * [ r + gamma * Q(s', a') - Q(s, a) ]
    """

    def __init__(self, env, gamma=0.95, epsilon=1.0, epsilon_decay=True,
                 epsilon_schedule='linear', epsilon_decay_steps=500, alpha=None):
        self.env = env
        self.n_s = env.n_s
        self.n_a = env.n_a
        self.terminals = env.terminals
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_schedule = epsilon_schedule
        self.epsilon_decay_steps = epsilon_decay_steps
        self.alpha_constant = alpha
        self.Q = np.zeros((self.n_s, self.n_a))
        self.N = np.zeros((self.n_s, self.n_a))

    def select_action(self, s, eval_mode=False):
        if np.random.rand() < self.epsilon and not eval_mode:
            return np.random.randint(self.n_a)
        return np.argmax(self.Q[s])

    def run_episode(self, max_steps=500):
        """Run one evaluation episode with greedy policy. Returns (return, length)."""
        s = self.env.initial_state()
        episode_return = 0.0
        timestep = 0

        while s not in self.terminals and timestep < max_steps:
            a = self.select_action(s, eval_mode=True)
            s_prime, r = self.env.step(s, a)
            episode_return += (self.gamma ** timestep) * r
            s = s_prime
            timestep += 1

        return episode_return, timestep

    def learn(self, num_timesteps=500, max_steps=500, eval_every=20, num_evals=100):
        """Train and return dicts of {timestep: avg_return} and {timestep: avg_length}."""
        returns = {}
        lengths = {}
        
        s = self.env.initial_state()
        
        # Initialize epsilon
        if self.epsilon_decay:
            self.epsilon = 1.0
        
        a = self.select_action(s, eval_mode=False)
        steps_in_ep = 0
        
        for t in range(1, num_timesteps + 1):
            s_prime, r = self.env.step(s, a)
            
            # Update epsilon
            if self.epsilon_decay:
                if self.epsilon_schedule == 'linear':
                    self.epsilon = max(1.0 - t / self.epsilon_decay_steps, 0.0)
                elif self.epsilon_schedule == 'linear_250':
                    self.epsilon = max(1.0 - t / 250, 0.0)
            
            # Select a' for non-terminal states
            a_prime = self.select_action(s_prime, eval_mode=False) if s_prime not in self.terminals else 0

            # SARSA update
            self.N[s, a] += 1
            alpha = self.alpha_constant if self.alpha_constant else 1.0 / self.N[s, a]
            target = r if s_prime in self.terminals else r + self.gamma * self.Q[s_prime, a_prime]
            self.Q[s, a] += alpha * (target - self.Q[s, a])

            steps_in_ep += 1
            if s_prime in self.terminals or steps_in_ep >= max_steps:
                s = self.env.initial_state()
                a = self.select_action(s, eval_mode=False)
                steps_in_ep = 0
            else:
                s, a = s_prime, a_prime
            
            # Evaluation
            if t % eval_every == 0:
                rets, lens = zip(*[self.run_episode(max_steps) for _ in range(num_evals)])
                returns[t] = np.mean(rets)
                lengths[t] = np.mean(lens)
        
        return returns, lengths
