"""Run with python -m experiments.epsilon_sweep from the repository root."""

import csv
import random
from statistics import mean, stdev

from matplotlib.ticker import PercentFormatter

from agents import EpsilonGreedyAgent
from bandit import MultiArmedBandit
from simulation import METRICS, PROBABILITIES, RESULTS, RUNS, SEED, train
from visualization import chart, save, style

EPSILONS = (0, .01, .05, .10, .20, .30, .50, 1)
CHECKPOINTS = (100, 1000, 10000)


def trial(epsilon, run):
    seed = f"{SEED}-sweep-{epsilon:.2f}-{run}"
    random.seed(seed)
    env = MultiArmedBandit(PROBABILITIES)
    agent = EpsilonGreedyAgent(env.num_arms, epsilon)
    history = train(agent, env, PROBABILITIES, CHECKPOINTS[-1])
    for step, snapshot in enumerate(history, 1):
        if step in CHECKPOINTS:
            yield dict(epsilon=epsilon, run=run, seed=seed, pulls=step,
                       **dict(zip(METRICS, snapshot)))


def summarize(rows):
    for pulls in CHECKPOINTS:
        for epsilon in EPSILONS:
            group = [r for r in rows if r["epsilon"] == epsilon and r["pulls"] == pulls]
            averages = {key: mean(r[key] for r in group) for key in METRICS}
            se = stdev(r["average_reward"] for r in group) / len(group)**0.5
            yield dict(epsilon=epsilon, pulls=pulls, runs=len(group),
                       win_rate_se=se, **averages)


def plot(summary):
    fig = chart("Which exploration rate earns the most wins?",
                "Mean win rate over 100 runs per setting. Error bars show one standard error.")
    ax = fig.subplots()
    style(ax)
    for step, color, offset in zip(CHECKPOINTS, ["#5368ba", "#c65419", "#00796b"], [-.19, 0, .19]):
        group = [r for r in summary if r["pulls"] == step]
        ax.errorbar([i + offset for i in range(len(group))],
                    [r["average_reward"] for r in group],
                    yerr=[r["win_rate_se"] for r in group],
                    fmt="o", capsize=3, color=color, label=f"{step:,} pulls")
    ax.set_xticks(range(len(EPSILONS)), [f"{e:.2f}" for e in EPSILONS])
    ax.set_xlabel("Exploration probability (ε)")
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False)
    save(fig, "epsilon_sweep")


def export(name, rows):
    with (RESULTS / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    rows = [row for e in EPSILONS for run in range(1, RUNS + 1) for row in trial(e, run)]
    summary = list(summarize(rows))
    export("epsilon_runs.csv", rows)
    export("epsilon_summary.csv", summary)
    plot(summary)
    for row in summary:
        print("{pulls:5}  {epsilon:.2f}  {average_reward:.3%}  SE {win_rate_se:.3%}  regret {cumulative_regret:.2f}".format(**row))
