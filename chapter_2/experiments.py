"""
Figure 2.4 – Mars Rover learning curves.

Compares SARSA and Q-Learning across five experiments:
  (a) Average evaluation returns
  (b) Average episode lengths
  (c) Q-Learning with different learning rates α
  (d) Q-Learning with different exploration schedules ε
  (e) SARSA with different constant ε values vs Q-Learning baseline

Run from the project root:
    python -m chapter_2.experiments
"""

import numpy as np
from pathlib import Path
from collections import defaultdict
from matplotlib import pyplot as plt

from environments.mars_rover import MarsRoverMDP
from algorithms.q_learning import QLearningAgent
from algorithms.sarsa import SarsaAgent

OUTPUT_DIR = Path(__file__).parent / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Training helpers  (match book pseudocode structure)
# ------------------------------------------------------------------

def _run_episode(env, agent, max_steps=500):
    """Evaluate the greedy policy for one episode. Returns (return, length)."""
    s = env.initial_state()
    episode_return = 0.0

    for t in range(max_steps):
        a = agent.act(s, eval_mode=True)
        s_prime, r = env.step(s, a)
        episode_return += (agent.gamma ** t) * r
        if s_prime in env.terminals:
            return episode_return, t + 1
        s = s_prime

    return episode_return, max_steps


def _train_qlearning(env, agent, num_timesteps=500, eval_every=20,
                     num_evals=100, schedule=None):
    """
    Q-Learning training loop (book pseudocode structure).

    Parameters
    ----------
    schedule : callable(t, T) -> float, optional
        Custom ε schedule.  If None, uses agent.schedule_hyperparameters
        (linear decay 1 → 0 over T steps).
    """
    returns, lengths = {}, {}
    s = env.initial_state()
    steps_in_ep = 0

    for t in range(1, num_timesteps + 1):
        if schedule is not None:
            agent.epsilon = schedule(t - 1, num_timesteps)
        else:
            agent.schedule_hyperparameters(t - 1, num_timesteps)

        a = agent.act(s)
        s_prime, r = env.step(s, a)
        done = s_prime in env.terminals

        agent.learn(s, a, r, s_prime, done)

        steps_in_ep += 1
        if done or steps_in_ep >= 500:
            s = env.initial_state()
            steps_in_ep = 0
        else:
            s = s_prime

        if t % eval_every == 0:
            rets, lens = zip(*[_run_episode(env, agent) for _ in range(num_evals)])
            returns[t] = np.mean(rets)
            lengths[t] = np.mean(lens)

    return returns, lengths


def _train_sarsa(env, agent, num_timesteps=500, eval_every=20,
                 num_evals=100, schedule=None):
    """
    SARSA training loop (book pseudocode structure).

    SARSA selects a' on-policy before the update and carries it forward
    as the action for the next step — mirroring the (s, a, r, s', a')
    quintuple in Algorithm 2.4.
    """
    returns, lengths = {}, {}
    s = env.initial_state()
    a = agent.act(s)           # choose first action before the loop
    steps_in_ep = 0

    for t in range(1, num_timesteps + 1):
        if schedule is not None:
            agent.epsilon = schedule(t - 1, num_timesteps)
        else:
            agent.schedule_hyperparameters(t - 1, num_timesteps)

        s_prime, r = env.step(s, a)
        done = s_prime in env.terminals

        # On-policy: select a' from s' before updating Q
        a_prime = agent.act(s_prime) if not done else 0
        agent.learn(s, a, r, s_prime, a_prime, done)

        steps_in_ep += 1
        if done or steps_in_ep >= 500:
            s = env.initial_state()
            a = agent.act(s)
            steps_in_ep = 0
        else:
            s, a = s_prime, a_prime

        if t % eval_every == 0:
            rets, lens = zip(*[_run_episode(env, agent) for _ in range(num_evals)])
            returns[t] = np.mean(rets)
            lengths[t] = np.mean(lens)

    return returns, lengths


# ------------------------------------------------------------------
# Experiment runners
# ------------------------------------------------------------------

def run_experiments_ab(seeds):
    """Figure 2.4(a) and (b): SARSA vs Q-Learning, default settings."""
    print("\n" + "="*60)
    print("FIGURE 2.4(a) and (b): Sarsa vs Q-Learning")
    print("="*60)

    data = {k: defaultdict(list) for k in ['sarsa_ret', 'sarsa_len', 'q_ret', 'q_len']}

    for seed in seeds:
        if (seed + 1) % 10 == 0:
            print(f"  Completed {seed + 1}/{len(seeds)} runs")

        np.random.seed(seed)
        env = MarsRoverMDP()
        agent = QLearningAgent(env.n_s, env.n_a, alpha=None)
        rets, lens = _train_qlearning(env, agent)
        for step, val in rets.items():
            data['q_ret'][step].append(val)
        for step, val in lens.items():
            data['q_len'][step].append(val)

        np.random.seed(seed)
        env = MarsRoverMDP()
        agent = SarsaAgent(env.n_s, env.n_a, alpha=None)
        rets, lens = _train_sarsa(env, agent)
        for step, val in rets.items():
            data['sarsa_ret'][step].append(val)
        for step, val in lens.items():
            data['sarsa_len'][step].append(val)

    return data


def run_experiments_c(seeds):
    """Figure 2.4(c): Q-Learning with different learning rates α."""
    print("\n" + "="*60)
    print("FIGURE 2.4(c): Q-Learning with Different Learning Rates")
    print("="*60)

    configs = [
        (0.01, "α = 0.01"),
        (0.03, "α = 0.03"),
        (0.05, "α = 0.05"),
        (0.1,  "α = 0.1"),
        (None, "α_k(s,a) = 1/k"),
    ]
    results = {label: defaultdict(list) for _, label in configs}

    for alpha, label in configs:
        print(f"\n  Testing {label}...")
        for seed in seeds:
            np.random.seed(seed)
            env = MarsRoverMDP()
            agent = QLearningAgent(env.n_s, env.n_a, alpha=alpha)
            rets, _ = _train_qlearning(env, agent)
            for step, val in rets.items():
                results[label][step].append(val)

    return results, [label for _, label in configs]


def run_experiments_d(seeds):
    """Figure 2.4(d): Q-Learning with different exploration schedules ε."""
    print("\n" + "="*60)
    print("FIGURE 2.4(d): Q-Learning with Different Exploration Rates")
    print("="*60)

    schedules = {
        "ϵ_k = max(1-k/250, 0)": lambda t, T: max(1.0 - t / 250, 0.0),
        "ϵ_k = 1-k/500":         lambda t, T: max(1.0 - t / T,   0.0),
        "ϵ = 1.0":               lambda t, T: 1.0,
        "ϵ = 0.5":               lambda t, T: 0.5,
        "ϵ = 0.0":               lambda t, T: 0.0,
    }
    results = {label: defaultdict(list) for label in schedules}

    for label, sched in schedules.items():
        print(f"\n  Testing {label}...")
        for seed in seeds:
            np.random.seed(seed)
            env = MarsRoverMDP()
            agent = QLearningAgent(env.n_s, env.n_a, alpha=0.1)
            rets, _ = _train_qlearning(env, agent, schedule=sched)
            for step, val in rets.items():
                results[label][step].append(val)

    return results, list(schedules.keys())


def run_experiments_e(seeds):
    """Figure 2.4(e): SARSA with different constant ε vs Q-Learning baseline."""
    print("\n" + "="*60)
    print("FIGURE 2.4(e): SARSA with Different Constant Exploration Rates")
    print("="*60)

    epsilon_values = [0.0, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]
    results = {f"SARSA ϵ={eps:.2f}": defaultdict(list) for eps in epsilon_values}

    for eps in epsilon_values:
        sched = lambda t, T, e=eps: e   # constant ε schedule
        print(f"\n  Testing ϵ = {eps:.2f}...")
        for seed in seeds:
            np.random.seed(seed)
            env = MarsRoverMDP()
            agent = SarsaAgent(env.n_s, env.n_a, alpha=None, epsilon=eps)
            rets, _ = _train_sarsa(env, agent, schedule=sched)
            for step, val in rets.items():
                results[f"SARSA ϵ={eps:.2f}"][step].append(val)

    print(f"\n  Adding Q-Learning baseline (ϵ: 1→0)...")
    q_results = defaultdict(list)
    for seed in seeds:
        np.random.seed(seed)
        env = MarsRoverMDP()
        agent = QLearningAgent(env.n_s, env.n_a, alpha=None)
        rets, _ = _train_qlearning(env, agent)
        for step, val in rets.items():
            q_results[step].append(val)
    results["Q-Learning (ϵ: 1→0)"] = q_results

    return results


# ------------------------------------------------------------------
# Plotting
# ------------------------------------------------------------------

def plot_curves(data, ylabel, title, filename, optimal_line=None, ylim=None):
    """Plot mean ± std learning curves and save to OUTPUT_DIR."""
    plt.figure(figsize=(8, 6))

    if optimal_line:
        plt.axhline(y=optimal_line, color='black', linestyle='--', linewidth=1.5,
                    label=f'Optimal (V*={optimal_line})')

    colors = ['red', 'green', 'cyan', 'blue', 'purple', 'orange',
              'brown', 'pink', 'gray', 'olive', 'magenta', 'navy']

    for i, (label, values) in enumerate(data.items()):
        steps = sorted(values.keys())
        means = np.array([np.mean(values[s]) for s in steps])
        stds  = np.array([np.std(values[s])  for s in steps])

        linewidth  = 3    if ('ϵ=0.20' in label or 'Q-Learning' in label) else 1.5
        alpha_fill = 0.25 if ('ϵ=0.20' in label or 'Q-Learning' in label) else 0.15

        plt.plot(steps, means, label=label,
                 color=colors[i % len(colors)], linewidth=linewidth)
        plt.fill_between(steps, means - stds, means + stds,
                         color=colors[i % len(colors)], alpha=alpha_fill)

    plt.xlabel("Environment time steps", fontsize=11)
    plt.ylabel(ylabel, fontsize=11)
    plt.title(title, fontsize=12)
    plt.legend(fontsize=8,
               loc='lower right' if optimal_line else 'best',
               ncol=2 if len(data) > 6 else 1)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 500)
    if ylim:
        plt.ylim(*ylim)
    plt.tight_layout()

    output = OUTPUT_DIR / filename
    plt.savefig(output, dpi=150, bbox_inches='tight')
    print(f"Saved: {output}")
    plt.close()


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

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
        "Evaluation returns",
        "(a) Average evaluation returns for Sarsa\nand Q-learning",
        "figure2.4 (a).png", optimal_line=4.1, ylim=(-2, 6)
    )
    plot_curves(
        {'Sarsa': data_ab['sarsa_len'], 'Q-Learning': data_ab['q_len']},
        "Evaluation episode length",
        "(b) Average episode length for Sarsa and\nQ-learning",
        "figure2.4 (b).png", ylim=(1, 5)
    )

    # Figure 2.4(c)
    results_c, _ = run_experiments_c(seeds)
    plot_curves(results_c, "Evaluation returns",
                "(c) Q-learning with different learning rates α\n(ϵ linearly decayed from 1 to 0)",
                "figure2.4 (c).png", optimal_line=4.1, ylim=(-4, 6))

    # Figure 2.4(d)
    results_d, _ = run_experiments_d(seeds)
    plot_curves(results_d, "Evaluation returns",
                "(d) Q-learning with different exploration rates ϵ\n(α = 0.1)",
                "figure2.4 (d).png", optimal_line=4.1, ylim=(-4, 6))

    # Figure 2.4(e)
    results_e = run_experiments_e(seeds)
    plot_curves(results_e, "Evaluation returns",
                "(e) SARSA with different constant exploration rates\nvs Q-Learning (ϵ: 1→0)",
                "figure2.4 (e).png", optimal_line=4.1, ylim=(-2, 6))

    print("\n" + "="*60)
    print("ALL FIGURES GENERATED SUCCESSFULLY!")
    print("="*60)
