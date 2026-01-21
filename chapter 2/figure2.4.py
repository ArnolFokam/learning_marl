import numpy as np
from pathlib import Path
from collections import defaultdict
from matplotlib import pyplot as plt
from mars_rover import MarsRoverMDP
from q_learning import QLearningAgent
from sarsa_learning import SarsaAgent

OUTPUT_DIR = Path(__file__).parent / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_experiments_ab(seeds):
    """Run experiments for Figure 2.4(a) and (b)."""
    print("\n" + "="*60)
    print("FIGURE 2.4(a) and (b): Sarsa vs Q-Learning")
    print("="*60)
    
    data = {k: defaultdict(list) for k in ['sarsa_ret', 'sarsa_len', 'q_ret', 'q_len']}
    
    for seed in seeds:
        if (seed + 1) % 10 == 0:
            print(f"  Completed {seed + 1}/{len(seeds)} runs")
        
        np.random.seed(seed)
        env = MarsRoverMDP()
        
        for agent, prefix in [(QLearningAgent(env), 'q'), (SarsaAgent(env), 'sarsa')]:
            rets, lens = agent.learn()
            for step, val in rets.items():
                data[f'{prefix}_ret'][step].append(val)
            for step, val in lens.items():
                data[f'{prefix}_len'][step].append(val)
    
    return data


def run_experiments_c(seeds):
    """Run experiments for Figure 2.4(c) - different learning rates."""
    print("\n" + "="*60)
    print("FIGURE 2.4(c): Q-Learning with Different Learning Rates")
    print("="*60)
    
    configs = [(0.01, "α = 0.01"), (0.03, "α = 0.03"), (0.05, "α = 0.05"), 
               (0.1, "α = 0.1"), (None, "α_k(s,a) = 1/k")]
    results = {label: defaultdict(list) for _, label in configs}
    
    for alpha, label in configs:
        print(f"\n  Testing {label}...")
        for seed in seeds:
            np.random.seed(seed)
            agent = QLearningAgent(MarsRoverMDP(), alpha=alpha)
            rets, _ = agent.learn()
            for step, val in rets.items():
                results[label][step].append(val)
    
    return results, [label for _, label in configs]


def run_experiments_d(seeds):
    """Run experiments for Figure 2.4(d) - different exploration rates."""
    print("\n" + "="*60)
    print("FIGURE 2.4(d): Q-Learning with Different Exploration Rates")
    print("="*60)
    
    configs = [
        (1.0, True, 'linear_250', "ϵ_k = max(1-k/250, 0)"),
        (1.0, True, 'linear', "ϵ_k = 1-k/500"),
        (1.0, False, 'constant', "ϵ = 1.0"),
        (0.5, False, 'constant', "ϵ = 0.5"),
        (0.0, False, 'constant', "ϵ = 0.0"),
    ]
    results = {label: defaultdict(list) for _, _, _, label in configs}
    
    for eps, decay, schedule, label in configs:
        print(f"\n  Testing {label}...")
        for seed in seeds:
            np.random.seed(seed)
            agent = QLearningAgent(MarsRoverMDP(), epsilon=eps, epsilon_decay=decay, 
                                   epsilon_schedule=schedule, alpha=0.1)
            rets, _ = agent.learn()
            for step, val in rets.items():
                results[label][step].append(val)
    
    return results, [label for _, _, _, label in configs]


def run_experiments_e(seeds):
    """Run experiments for SARSA with different constant epsilon values."""
    print("\n" + "="*60)
    print("FIGURE 2.4(e): SARSA with Different Constant Exploration Rates")
    print("="*60)
    
    # Select key epsilon values for readability
    epsilon_values = [0.0, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]
    results = {f"SARSA ϵ={eps:.2f}": defaultdict(list) for eps in epsilon_values}
    
    for eps in epsilon_values:
        print(f"\n  Testing ϵ = {eps:.2f}...")
        for seed in seeds:
            np.random.seed(seed)
            agent = SarsaAgent(MarsRoverMDP(), epsilon=eps, epsilon_decay=False)
            rets, _ = agent.learn()
            for step, val in rets.items():
                results[f"SARSA ϵ={eps:.2f}"][step].append(val)
    
    # Add Q-Learning baseline for comparison
    print(f"\n  Adding Q-Learning baseline (ϵ: 1→0)...")
    q_results = defaultdict(list)
    for seed in seeds:
        np.random.seed(seed)
        agent = QLearningAgent(MarsRoverMDP())
        rets, _ = agent.learn()
        for step, val in rets.items():
            q_results[step].append(val)
    results["Q-Learning (ϵ: 1→0)"] = q_results
    
    return results
    """Run experiments for Figure 2.4(d) - different exploration rates."""
    print("\n" + "="*60)
    print("FIGURE 2.4(d): Q-Learning with Different Exploration Rates")
    print("="*60)
    
    configs = [
        (1.0, True, 'linear_250', "ϵ_k = max(1-k/250, 0)"),
        (1.0, True, 'linear', "ϵ_k = 1-k/500"),
        (1.0, False, 'constant', "ϵ = 1.0"),
        (0.5, False, 'constant', "ϵ = 0.5"),
        (0.0, False, 'constant', "ϵ = 0.0"),
    ]
    results = {label: defaultdict(list) for _, _, _, label in configs}
    
    for eps, decay, schedule, label in configs:
        print(f"\n  Testing {label}...")
        for seed in seeds:
            np.random.seed(seed)
            agent = QLearningAgent(MarsRoverMDP(), epsilon=eps, epsilon_decay=decay, 
                                   epsilon_schedule=schedule, alpha=0.1)
            rets, _ = agent.learn()
            for step, val in rets.items():
                results[label][step].append(val)
    
    return results, [label for _, _, _, label in configs]


def plot_curves(data, ylabel, title, filename, optimal_line=None, ylim=None):
    """Generic plotting function."""
    plt.figure(figsize=(8, 6))
    
    if optimal_line:
        plt.axhline(y=optimal_line, color='black', linestyle='--', linewidth=1.5,
                    label=f'Optimal (V*={optimal_line})')
    
    colors = ['red', 'green', 'cyan', 'blue', 'purple', 'orange', 'brown', 'pink', 'gray', 'olive', 'magenta', 'navy']
    
    for i, (label, values) in enumerate(data.items()):
        steps = sorted(values.keys())
        means = np.array([np.mean(values[s]) for s in steps])
        stds = np.array([np.std(values[s]) for s in steps])
        
        # Highlight SARSA ϵ=0.2 and Q-Learning baseline
        if 'ϵ=0.20' in label or 'Q-Learning' in label:
            linewidth = 3
            alpha_fill = 0.25
        else:
            linewidth = 1.5
            alpha_fill = 0.15
        
        plt.plot(steps, means, label=label, color=colors[i % len(colors)], linewidth=linewidth)
        plt.fill_between(steps, means - stds, means + stds, color=colors[i % len(colors)], alpha=alpha_fill)
    
    plt.xlabel("Environment time steps", fontsize=11)
    plt.ylabel(ylabel, fontsize=11)
    plt.title(title, fontsize=12)
    plt.legend(fontsize=8, loc='lower right' if optimal_line else 'best', ncol=2 if len(data) > 6 else 1)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 500)
    if ylim:
        plt.ylim(*ylim)
    plt.tight_layout()
    
    output = OUTPUT_DIR / filename
    plt.savefig(output, dpi=150, bbox_inches='tight')
    print(f"Saved: {output}")
    plt.close()


if __name__ == "__main__":
    num_seeds = 100
    seeds = range(num_seeds)
    
    print("\n" + "="*60)
    print("GENERATING FIGURE 2.4 - Mars Rover Learning Curves")
    print("="*60)
    print(f"Using {num_seeds} independent training runs per experiment\n")
    
    # Figure 2.4(a) and (b)
    data_ab = run_experiments_ab(seeds)
    plot_curves(
        {'Sarsa': data_ab['sarsa_ret'], 'Q-Learning': data_ab['q_ret']},
        "Evaluation returns", "(a) Average evaluation returns for Sarsa\nand Q-learning",
        "figure2.4 (a).png", optimal_line=4.1, ylim=(-2, 6)
    )
    plot_curves(
        {'Sarsa': data_ab['sarsa_len'], 'Q-Learning': data_ab['q_len']},
        "Evaluation episode length", "(b) Average episode length for Sarsa and\nQ-learning",
        "figure2.4 (b).png", ylim=(1, 5)
    )
    
    # Figure 2.4(c)
    results_c, labels_c = run_experiments_c(seeds)
    plot_curves(results_c, "Evaluation returns",
                "(c) Q-learning with different learning rates α\n(ϵ linearly decayed from 1 to 0)",
                "figure2.4 (c).png", optimal_line=4.1, ylim=(-4, 6))
    
    # Figure 2.4(d)
    results_d, labels_d = run_experiments_d(seeds)
    plot_curves(results_d, "Evaluation returns",
                "(d) Q-learning with different exploration rates ϵ\n(α = 0.1)",
                "figure2.4 (d).png", optimal_line=4.1, ylim=(-4, 6))
    
    # Figure 2.4(e) - SARSA with different constant epsilons
    results_e = run_experiments_e(seeds)
    plot_curves(results_e, "Evaluation returns",
                "(e) SARSA with different constant exploration rates\nvs Q-Learning (ϵ: 1→0)",
                "figure2.4 (e).png", optimal_line=4.1, ylim=(-2, 6))
    
    print("\n" + "="*60)
    print("ALL FIGURES GENERATED SUCCESSFULLY!")
    print("="*60)
