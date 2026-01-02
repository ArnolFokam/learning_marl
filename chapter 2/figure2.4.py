import numpy as np
from collections import defaultdict
from matplotlib import pyplot as plt
from grid_world import GridWorldMDP
from q_learning import QLearningAgent
from sarsa_learning import SarsaAgent

def stack_np_dicts(dicts):
    """
    Takes a list of dictionaries (where each dict maps step -> return)
    and converts it into a dict mapping step -> array of returns (one per seed).
    """
    return {k: np.array([d[k] for d in dicts]) for k in dicts[0]}

if __name__ == "__main__":
    seeds = range(10) # Reduced from 100 for faster execution while dev testing, user can increase back

    sarsa_returns = defaultdict(list)
    q_learning_returns = defaultdict(list)

    for seed in seeds:
        np.random.seed(seed)

        # Create environment
        env = GridWorldMDP(size=10)

        # Create agents
        q_learning_agent = QLearningAgent(env)
        sarsa_agent = SarsaAgent(env)

        # Train Q-Learning
        q_returns = q_learning_agent.learn(
            num_timesteps=500,
            max_steps_per_episode=500,
            eval_every_n_steps=20,
            num_evals_per_steps=100,
        )
        for step, mean_return in q_returns.items():
            q_learning_returns[step].append(mean_return)

        # Train SARSA
        s_returns = sarsa_agent.learn(
            num_timesteps=500,
            max_steps_per_episode=500,
            eval_every_n_steps=20,
            num_evals_per_steps=100,
        )
        for step, mean_return in sarsa_returns.items():
            sarsa_returns[step].append(mean_return)
    
    # Extract x-axis (evaluation steps)
    steps = sorted(list(q_learning_returns.keys()))

    print(q_learning_returns)
    
    # Compute mean and std
    q_means = np.array([np.mean(q_learning_returns[step]) for step in steps])
    q_stds = np.array([np.std(q_learning_returns[step]) for step in steps])
    sarsa_means = np.array([np.mean(sarsa_returns[step]) for step in steps])
    sarsa_stds = np.array([np.std(sarsa_returns[step]) for step in steps])

    # Plotting
    plt.figure(figsize=(10, 6))
    
    # Q-Learning Plot
    plt.plot(steps, q_means, label="Q-Learning", color="blue", marker="o")
    plt.fill_between(steps, q_means - q_stds, q_means + q_stds, color="blue", alpha=0.2)
    
    # SARSA Plot
    plt.plot(steps, sarsa_means, label="SARSA", color="orange", marker="s")
    plt.fill_between(steps, sarsa_means - sarsa_stds, sarsa_means + sarsa_stds, color="orange", alpha=0.2)
    
    plt.xlabel("Evaluation Step")
    plt.ylabel("Episode Return")
    plt.title("Q-Learning vs. SARSA Performance (Mean ± Std Dev)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    output_file = "chapter 2/figure2.4 (a).png"
    plt.savefig(output_file)
