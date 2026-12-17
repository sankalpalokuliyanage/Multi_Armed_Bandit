"""Compare when to explore with the same expected number of exploration pulls."""

import random
from statistics import mean, stdev

import numpy as np
from matplotlib.ticker import PercentFormatter

from agents import EpsilonGreedyAgent
from bandit import MultiArmedBandit
from experiments.epsilon_sweep import export
from simulation import METRICS, PROBABILITIES, PULLS, RESULTS, RUNS, SEED, train
from visualization import COLORS, chart, save, style

CHECKPOINTS = (100, 1000, PULLS)


def schedules(pulls):
    """Normalize each decay curve to mean epsilon 0.05 and final epsilon 0.01."""
    t = np.linspace(0, 1, pulls)
    linear = 1 - t
    exponential = np.exp(-5 * t) - np.exp(-5)
    return {
        "Fixed": np.full(pulls, 0.05),
        "Linear": 0.01 + 0.04 * linear / linear.mean(),
        "Exponential": 0.01 + 0.04 * exponential / exponential.mean(),
    }


def trial(name, schedule, run):
    seed = f"{SEED}-decay-{name}-{run}"
    random.seed(seed)
    env = MultiArmedBandit(PROBABILITIES)
    agent = EpsilonGreedyAgent(env.num_arms)
    history = train(agent, env, PROBABILITIES, len(schedule))
    for step, epsilon in enumerate(schedule, 1):
        # train advances exactly one pull when next() is called.
        agent.epsilon = float(epsilon)
        snapshot = next(history)
        if step in CHECKPOINTS:
            yield dict(schedule=name, run=run, seed=seed, pulls=step,
                       epsilon=epsilon, **dict(zip(METRICS, snapshot)))


def summarize(rows, curves):
    for name, schedule in curves.items():
        for step in CHECKPOINTS:
            group = [r for r in rows if r["schedule"] == name and r["pulls"] == step]
            averages = {key: mean(r[key] for r in group) for key in METRICS}
            se = stdev(r["average_reward"] for r in group) / len(group)**0.5
            yield dict(schedule=name, pulls=step, runs=len(group),
                       epsilon=schedule[step - 1], expected_exploration=schedule[:step].sum(),
                       win_rate_se=se, **averages)


def plot(curves, summary):
    fig = chart("Does exploring early improve the win rate?",
                "Each schedule averages 500 expected exploration pulls per 10,000. Bars show ±1 standard error.")
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(wspace=.26, top=.66)
    for ax in (left, right):
        style(ax)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xlabel("Pulls")
    left.set_title("Exploration probability", fontsize=11)
    right.set_title("Mean win rate across 100 runs", fontsize=11)
    for i, ((name, schedule), color) in enumerate(zip(curves.items(), COLORS)):
        left.plot(range(1, len(schedule) + 1), schedule, color=color, label=name, lw=2)
        group = [r for r in summary if r["schedule"] == name]
        right.errorbar(np.arange(3) + (i - 1) * .18, [r["average_reward"] for r in group],
                       yerr=[r["win_rate_se"] for r in group], fmt="o", capsize=4, color=color)
    left.set_ylim(bottom=0)
    left.set_xticks([1, 2500, 5000, 7500, 10000], ["1", "2,500", "5,000", "7,500", "10,000"])
    right.set_xticks(range(3), ["100", "1,000", "10,000"])
    right.set_xlim(-.5, 2.5)
    fig.legend(loc="center", bbox_to_anchor=(.5, .78), ncol=3, frameon=False)
    save(fig, "epsilon_decay")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    curves = schedules(PULLS)
    rows = [row for name, curve in curves.items() for run in range(1, RUNS + 1)
            for row in trial(name, curve, run)]
    summary = list(summarize(rows, curves))
    export("decay_runs.csv", rows)
    export("decay_summary.csv", summary)
    plot(curves, summary)
    for row in summary:
        print("{schedule} {pulls} {average_reward:.3%} SE {win_rate_se:.3%} regret {cumulative_regret:.2f}".format(**row))
