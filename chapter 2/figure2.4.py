import numpy as np
from pathlib import Path
from collections import defaultdict
from matplotlib import pyplot as plt
from mars_rover import MarsRoverMDP
from q_learning import QLearningAgent
from sarsa_learning import SarsaAgent

OUTPUT_DIR = Path(__file__).parent / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_experiments_figure_a_b(seeds=range(100)):
    """
    Figure 2.4(a): Average evaluation returns for Sarsa and Q-learning
    Figure 2.4(b): Average episode length for Sarsa and Q-learning
    
    Both use: γ=0.95, α_k(s,a)=1/k, ϵ linearly decayed from 1 to 0
    """
    print("\n" + "="*60)
    print("FIGURE 2.4(a) and (b): Sarsa vs Q-Learning")
    print("="*60)
    
    sarsa_returns = defaultdict(list)
    sarsa_lengths = defaultdict(list)
    q_learning_returns = defaultdict(list)
    q_learning_lengths = defaultdict(list)
    
    print(f"Running {len(seeds)} independent training runs...")

    for seed in seeds:
        if (seed + 1) % 10 == 0:
            print(f"  Completed {seed + 1}/{len(seeds)} runs")
        
        np.random.seed(seed)
        env = MarsRoverMDP()

        # Q-Learning agent
        q_learning_agent = QLearningAgent(
            env, 
            gamma=0.95, 
            epsilon=1.0, 
            epsilon_decay=True,
            epsilon_schedule='linear',
            epsilon_decay_steps=500,
            alpha=None  # Adaptive: α_k(s,a) = 1/k
        )
        
        # SARSA agent
        sarsa_agent = SarsaAgent(
            env, 
            gamma=0.95, 
            epsilon=1.0, 
            epsilon_decay=True,
            epsilon_schedule='linear',
            epsilon_decay_steps=500,
            alpha=None  # Adaptive: α_k(s,a) = 1/k
        )

        # Train Q-Learning
        q_returns, q_lengths = q_learning_agent.learn(
            num_timesteps=500,
            max_steps_per_episode=500,
            eval_every_n_steps=20,
            num_evals_per_steps=100,
            track_episode_length=True,
        )
        for step, mean_return in q_returns.items():
            q_learning_returns[step].append(mean_return)
        for step, mean_length in q_lengths.items():
            q_learning_lengths[step].append(mean_length)

        # Train SARSA
        s_returns, s_lengths = sarsa_agent.learn(
            num_timesteps=500,
            max_steps_per_episode=500,
            eval_every_n_steps=20,
            num_evals_per_steps=100,
            track_episode_length=True,
        )
        for step, mean_return in s_returns.items():
            sarsa_returns[step].append(mean_return)
        for step, mean_length in s_lengths.items():
            sarsa_lengths[step].append(mean_length)
    
    return (sarsa_returns, sarsa_lengths, q_learning_returns, q_learning_lengths)


def run_experiments_figure_c(seeds=range(100)):
    """
    Figure 2.4(c): Q-learning with different learning rates α
    All with ϵ linearly decayed from 1 to 0
    
    Tests:
    - α = 0.01
    - α = 0.03
    - α = 0.05
    - α = 0.1
    - α_k(s,a) = 1/k (adaptive)
    """
    print("\n" + "="*60)
    print("FIGURE 2.4(c): Q-Learning with Different Learning Rates")
    print("="*60)
    
    alphas = [0.01, 0.03, 0.05, 0.1, None]  # None = adaptive
    alpha_labels = ["α = 0.01", "α = 0.03", "α = 0.05", "α = 0.1", "α_k(s,a) = 1/k"]
    results = {label: defaultdict(list) for label in alpha_labels}
    
    print(f"Running {len(seeds)} independent training runs for each learning rate...")

    for alpha, label in zip(alphas, alpha_labels):
        print(f"\n  Testing {label}...")
        
        for seed in seeds:
            if (seed + 1) % 20 == 0:
                print(f"    Completed {seed + 1}/{len(seeds)} runs")
            
            np.random.seed(seed)
            env = MarsRoverMDP()

            agent = QLearningAgent(
                env, 
                gamma=0.95, 
                epsilon=1.0, 
                epsilon_decay=True,
                epsilon_schedule='linear',
                epsilon_decay_steps=500,
                alpha=alpha
            )

            returns = agent.learn(
                num_timesteps=500,
                max_steps_per_episode=500,
                eval_every_n_steps=20,
                num_evals_per_steps=100,
            )
            
            for step, mean_return in returns.items():
                results[label][step].append(mean_return)
    
    return results, alpha_labels


def run_experiments_figure_d(seeds=range(100)):
    """
    Figure 2.4(d): Q-learning with different exploration rates ϵ
    All with α = 0.1 (constant)
    
    Tests:
    - ϵ_k = max(1 - k/250, 0)
    - ϵ_k = 1 - k/500
    - ϵ = 1.0 (always explore)
    - ϵ = 0.5 (fixed)
    - ϵ = 0.0 (no exploration)
    """
    print("\n" + "="*60)
    print("FIGURE 2.4(d): Q-Learning with Different Exploration Rates")
    print("="*60)
    
    epsilon_configs = [
        (1.0, True, 'linear_250', 250, "ϵ_k = max(1-k/250, 0)"),
        (1.0, True, 'linear', 500, "ϵ_k = 1-k/500"),
        (1.0, False, 'constant', 500, "ϵ = 1.0"),
        (0.5, False, 'constant', 500, "ϵ = 0.5"),
        (0.0, False, 'constant', 500, "ϵ = 0.0"),
    ]
    
    results = {label: defaultdict(list) for _, _, _, _, label in epsilon_configs}
    
    print(f"Running {len(seeds)} independent training runs for each exploration rate...")

    for eps_init, eps_decay, eps_schedule, eps_steps, label in epsilon_configs:
        print(f"\n  Testing {label}...")
        
        for seed in seeds:
            if (seed + 1) % 20 == 0:
                print(f"    Completed {seed + 1}/{len(seeds)} runs")
            
            np.random.seed(seed)
            env = MarsRoverMDP()

            agent = QLearningAgent(
                env, 
                gamma=0.95, 
                epsilon=eps_init, 
                epsilon_decay=eps_decay,
                epsilon_schedule=eps_schedule,
                epsilon_decay_steps=eps_steps,
                alpha=0.1  # Constant learning rate
            )

            returns = agent.learn(
                num_timesteps=500,
                max_steps_per_episode=500,
                eval_every_n_steps=20,
                num_evals_per_steps=100,
            )
            
            for step, mean_return in returns.items():
                results[label][step].append(mean_return)
    
    labels = [label for _, _, _, _, label in epsilon_configs]
    return results, labels


def plot_figure_a(sarsa_returns, q_learning_returns, optimal_value=4.1):
    """Plot Figure 2.4(a): Average evaluation returns"""
    steps = sorted(list(q_learning_returns.keys()))
    
    # Compute mean and std
    q_means = np.array([np.mean(q_learning_returns[step]) for step in steps])
    q_stds = np.array([np.std(q_learning_returns[step]) for step in steps])
    sarsa_means = np.array([np.mean(sarsa_returns[step]) for step in steps])
    sarsa_stds = np.array([np.std(sarsa_returns[step]) for step in steps])

    plt.figure(figsize=(6, 5))
    
    # Optimal policy line
    plt.axhline(y=optimal_value, color='black', linestyle='--', linewidth=1.5, 
                label=f'Optimal policy (V* (s₀) = {optimal_value})')
    
    # SARSA Plot
    plt.plot(steps, sarsa_means, label="Sarsa", color="orange", linewidth=2)
    plt.fill_between(steps, sarsa_means - sarsa_stds, sarsa_means + sarsa_stds, 
                     color="orange", alpha=0.2)
    
    # Q-Learning Plot
    plt.plot(steps, q_means, label="Q-Learning", color="blue", linewidth=2)
    plt.fill_between(steps, q_means - q_stds, q_means + q_stds, 
                     color="blue", alpha=0.2)
    
    plt.xlabel("Environment time steps", fontsize=11)
    plt.ylabel("Evaluation returns", fontsize=11)
    plt.title("(a) Average evaluation returns for Sarsa\nand Q-learning", fontsize=12)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 500)
    plt.ylim(-2, 6)
    plt.tight_layout()
    
    output_file = OUTPUT_DIR / "figure2.4 (a).png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {output_file}")
    plt.close()


def plot_figure_b(sarsa_lengths, q_learning_lengths):
    """Plot Figure 2.4(b): Average episode length"""
    steps = sorted(list(q_learning_lengths.keys()))
    
    # Compute mean and std
    q_means = np.array([np.mean(q_learning_lengths[step]) for step in steps])
    q_stds = np.array([np.std(q_learning_lengths[step]) for step in steps])
    sarsa_means = np.array([np.mean(sarsa_lengths[step]) for step in steps])
    sarsa_stds = np.array([np.std(sarsa_lengths[step]) for step in steps])

    plt.figure(figsize=(6, 5))
    
    # SARSA Plot
    plt.plot(steps, sarsa_means, label="Sarsa", color="orange", linewidth=2)
    plt.fill_between(steps, sarsa_means - sarsa_stds, sarsa_means + sarsa_stds, 
                     color="orange", alpha=0.2)
    
    # Q-Learning Plot
    plt.plot(steps, q_means, label="Q-Learning", color="blue", linewidth=2)
    plt.fill_between(steps, q_means - q_stds, q_means + q_stds, 
                     color="blue", alpha=0.2)
    
    plt.xlabel("Environment time steps", fontsize=11)
    plt.ylabel("Evaluation episode length", fontsize=11)
    plt.title("(b) Average episode length for Sarsa and\nQ-learning", fontsize=12)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 500)
    plt.ylim(1, 5)
    plt.tight_layout()
    
    output_file = OUTPUT_DIR / "figure2.4 (b).png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def plot_figure_c(results, labels, optimal_value=4.1):
    """Plot Figure 2.4(c): Q-learning with different learning rates"""
    plt.figure(figsize=(6, 5))
    
    # Optimal policy line
    plt.axhline(y=optimal_value, color='black', linestyle='--', linewidth=1.5, 
                label=f'Optimal policy (V* (s₀) = {optimal_value})')
    
    colors = ['red', 'green', 'purple', 'brown', 'blue']
    
    for label, color in zip(labels, colors):
        steps = sorted(list(results[label].keys()))
        means = np.array([np.mean(results[label][step]) for step in steps])
        stds = np.array([np.std(results[label][step]) for step in steps])
        
        plt.plot(steps, means, label=label, color=color, linewidth=2)
        plt.fill_between(steps, means - stds, means + stds, color=color, alpha=0.15)
    
    plt.xlabel("Environment time steps", fontsize=11)
    plt.ylabel("Evaluation returns", fontsize=11)
    plt.title("(c) Q-learning with different learning rates α\n(ϵ linearly decayed from 1 to 0)", fontsize=12)
    plt.legend(fontsize=8, loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 500)
    plt.ylim(-4, 6)
    plt.tight_layout()
    
    output_file = OUTPUT_DIR / "figure2.4 (c).png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def plot_figure_d(results, labels, optimal_value=4.1):
    """Plot Figure 2.4(d): Q-learning with different exploration rates"""
    plt.figure(figsize=(6, 5))
    
    # Optimal policy line
    plt.axhline(y=optimal_value, color='black', linestyle='--', linewidth=1.5, 
                label=f'Optimal policy (V* (s₀) = {optimal_value})')
    
    colors = ['red', 'green', 'purple', 'brown', 'blue']
    
    for label, color in zip(labels, colors):
        steps = sorted(list(results[label].keys()))
        means = np.array([np.mean(results[label][step]) for step in steps])
        stds = np.array([np.std(results[label][step]) for step in steps])
        
        plt.plot(steps, means, label=label, color=color, linewidth=2)
        plt.fill_between(steps, means - stds, means + stds, color=color, alpha=0.15)
    
    plt.xlabel("Environment time steps", fontsize=11)
    plt.ylabel("Evaluation returns", fontsize=11)
    plt.title("(d) Q-learning with different exploration rates ϵ\n(α = 0.1)", fontsize=12)
    plt.legend(fontsize=8, loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 500)
    plt.ylim(-4, 6)
    plt.tight_layout()
    
    output_file = OUTPUT_DIR / "figure2.4 (d).png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


if __name__ == "__main__":
    # Use 100 seeds for proper statistical averaging as described in Section 2.7
    # For faster testing during development, you can reduce this (e.g., range(10))
    num_seeds = 100
    seeds = range(num_seeds)
    
    print("\n" + "="*60)
    print("GENERATING FIGURE 2.4 - Mars Rover Learning Curves")
    print("="*60)
    print(f"Using {num_seeds} independent training runs per experiment")
    print("This may take several minutes...\n")
    
    # Generate data for figures (a) and (b), then plot immediately
    sarsa_returns, sarsa_lengths, q_returns, q_lengths = run_experiments_figure_a_b(seeds)
    print("\nGenerating and saving Figure 2.4(a)...")
    plot_figure_a(sarsa_returns, q_returns)
    print("Generating and saving Figure 2.4(b)...")
    plot_figure_b(sarsa_lengths, q_lengths)
    
    # Generate data for figure (c), then plot immediately
    results_c, labels_c = run_experiments_figure_c(seeds)
    print("\nGenerating and saving Figure 2.4(c)...")
    plot_figure_c(results_c, labels_c)
    
    # Generate data for figure (d), then plot immediately
    results_d, labels_d = run_experiments_figure_d(seeds)
    print("\nGenerating and saving Figure 2.4(d)...")
    plot_figure_d(results_d, labels_d)
    
    print("\n" + "="*60)
    print("ALL FIGURES GENERATED SUCCESSFULLY!")
    print("="*60)
    print("Generated files:")
    print(f"  - {OUTPUT_DIR / 'figure2.4 (a).png'}")
    print(f"  - {OUTPUT_DIR / 'figure2.4 (b).png'}")
    print(f"  - {OUTPUT_DIR / 'figure2.4 (c).png'}")
    print(f"  - {OUTPUT_DIR / 'figure2.4 (d).png'}")
    print("="*60 + "\n")
