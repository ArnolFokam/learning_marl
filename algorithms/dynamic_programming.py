import numpy as np
from environments.base import MDP


class PolicyIteration:
    """
    Policy Iteration — exact Dynamic Programming  (Algorithm 2.1/2.2, Albrecht et al.)

    Solves a finite MDP by alternating between:
      1. Policy Evaluation  — compute V_π for the current policy π
      2. Policy Improvement — update π to be greedy w.r.t. V_π

    Requires the full model (transition_probability, reward) to be known.

    Mathematical objects:
        s ∈ S          state
        a ∈ A          action
        p(s'|s,a)      transition model
        r(s,a,s')      reward function
        π(a|s)         policy  (stochastic)
        V(s)           state-value function
    """

    def __init__(self, env: MDP, gamma: float = 0.9):
        """
        Parameters
        ----------
        env   : any MDP instance exposing (n_s, n_a, terminals,
                transition_probability, reward)
        gamma : discount factor γ ∈ [0, 1)
        """

        self.env = env                               # External MDP definition
        self.gamma = gamma                           # Discount factor γ

        self.n_s = env.n_s                           # |S|
        self.n_a = env.n_a                           # |A|
        self.terminals = env.terminals               # Terminal states ⊂ S

        self.V = np.zeros(self.n_s)                  # Value function V(s)

        # Initial policy: π(a|s) = 1 / |A|  (uniform random)
        self.pi = np.ones((self.n_s, self.n_a)) / self.n_a

    def expected_return(self, s, a):
        """
        Computes the Bellman expectation inner sum:

        Σ_{s', r} p(s', r | s, a) [ r + γ V(s') ]

        This is the fundamental Bellman backup operator.
        """

        total = 0.0

        for s_prime in range(self.n_s):
            p = self.env.transition_probability(s, a, s_prime)  # p(s' | s, a)

            if p > 0:
                r = self.env.reward(s, a, s_prime)              # r(s, a, s')
                total += p * (r + self.gamma * self.V[s_prime])

        return total

    def policy_evaluation(self, theta=1e-4):
        """
        Iterative Policy Evaluation

        Computes V_π(s) by repeatedly applying:

        V(s) ← Σ_a π(a|s) Σ_{s', r} p(s', r | s, a) [ r + γ V(s') ]

        until convergence:
        max_s |V_new(s) − V_old(s)| < θ
        """

        while True:
            delta = 0.0
            new_V = np.zeros(self.n_s)

            for s in range(self.n_s):
                if s in self.terminals:
                    continue

                v_s = 0.0

                # Outer summation over actions
                for a in range(self.n_a):
                    v_s += self.pi[s, a] * self.expected_return(s, a)

                new_V[s] = v_s
                delta = max(delta, abs(self.V[s] - v_s))

            self.V = new_V

            if delta < theta:
                break

    def policy_improvement(self):
        """
        Policy Improvement step

        Updates the policy using the Bellman optimality equation:

        π'(s) = argmax_a Σ_{s', r} p(s', r | s, a) [ r + γ V(s') ]

        Returns:
        - True if the policy is stable (optimal)
        - False otherwise
        """

        stable = True

        for s in range(self.n_s):
            if s in self.terminals:
                continue

            q_values = np.zeros(self.n_a)

            # Compute Q(s,a) via Bellman expectation
            for a in range(self.n_a):
                q_values[a] = self.expected_return(s, a)

            best_a = np.argmax(q_values)

            new_pi = np.zeros(self.n_a)
            new_pi[best_a] = 1.0

            if not np.array_equal(self.pi[s], new_pi):
                stable = False

            self.pi[s] = new_pi

        return stable

    def run(self, max_iterations=20):
        """
        Full Policy Iteration algorithm:

        repeat:
            1. Policy Evaluation
            2. Policy Improvement
        until policy is stable
        """

        for _ in range(max_iterations):
            self.policy_evaluation()
            if self.policy_improvement():
                break


if __name__ == "__main__":
    from environments.grid_world import GridWorldMDP
    env = GridWorldMDP(size=4)
    planner = PolicyIteration(env)
    planner.run()
