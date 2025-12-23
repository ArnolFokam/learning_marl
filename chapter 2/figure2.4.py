import numpy as np
from grid_world import GridWorldMDP
from q_learning import QLearningAgent
from sarsa_learning import SarsaAgent

if __name__ == "__main__":
    seeds = range(100)

    sarsa_episode_returns = []
    q_learning_episode_returns = []

    for seed in seeds:
        np.random.seed(seed)

        # Create environment
        env = GridWorldMDP(size=10)

        # Create agents
        q_learning_agent = QLearningAgent(env)
        sarsa_agent = SarsaAgent(env)

        episode_returns = q_learning_agent.learn(
            num_episodes=5000,
            max_steps_per_episode=100,
            eval_every_n_steps=100,
            num_evals_per_steps=100,
        )
        q_learning_episode_returns.append(episode_returns)

        episode_returns = sarsa_agent.learn(
            num_episodes=5000,
            max_steps_per_episode=100,
            eval_every_n_steps=100,
            num_evals_per_steps=100,
        )
        sarsa_episode_returns.append(episode_returns)

        
    plt.figure(figsize=(8,5))
    plt.plot(list(episode_returns.keys()), list(episode_returns.values()), marker="o")
    plt.plot(list(episode_returns_sarsa.keys()), list(episode_returns_sarsa.values()), marker="o")
    plt.legend(["Q-Learning", "Sarsa"])
    plt.xlabel("Evaluation Step")
    plt.ylabel("Episode Return")
    plt.title("Q-Learning vs. Sarsa Episode Returns")
    plt.grid(True)
    plt.savefig(f"figure2.4 (a).png")

