"""Create six performance charts from the CSV files written by simulation.py."""

import csv

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from simulation import PROBABILITIES, RESULTS

AGENTS = ("random", "greedy", "epsilon-greedy")
LABELS = ("Random", "Greedy", "Epsilon-greedy (ε = 0.1)")
COLORS = ("#5368ba", "#c65419", "#00796b")
INK = "#172c42"


def read_data(path):
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    return {key: [row for row in rows if row["agent"] == key] for key in AGENTS}


def values(rows, key):
    return np.array([float(row[key]) for row in rows])


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=INK, length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4ec")


def chart(title, subtitle, height=4.8):
    fig = Figure(figsize=(10, height))
    fig.text(.085, .925, title, weight="bold", fontsize=17, color=INK)
    fig.text(.085, .86, subtitle, fontsize=11, color="#435970")
    fig.subplots_adjust(left=.09, right=.96, bottom=.16, top=.74)
    return fig


def save(fig, name):
    fig.savefig(RESULTS / f"{name}.png", dpi=150, facecolor="white")
    fig.clear()


def curves(data, key, title, subtitle, percent=False, log=False):
    fig = chart(title, subtitle)
    ax = fig.subplots()
    style(ax)
    for agent, label, color in zip(AGENTS, LABELS, COLORS):
        rows = data[agent]
        y = values(rows, key)
        if key == "average_reward":
            y *= 100
        end = f"{y[-1]:.2f}%" if percent else f"{y[-1]:,.0f}"
        ax.plot(values(rows, "pull"), y, color=color, lw=2.2, label=f"{label}   {end}")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False)
    if log:
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000, 10000])
        ax.set_xlabel("Pulls per run (log scale)")
    else:
        ax.set_xlabel("Pulls per run")
        ax.set_ylim(bottom=0)
    ax.set_xlim(1 if log else 0, len(data[AGENTS[0]]))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(PercentFormatter(100, 0) if percent else StrMethodFormatter("{x:,.0f}"))
    save(fig, key)


def q_values(data):
    fig = chart("How closely does each agent estimate the win probabilities?",
                "Mean Q across 100 runs. Dashed lines mark the true probabilities. Untried arms start at zero.")
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(wspace=.16, top=.69)
    for ax, agent, label in zip(axes, AGENTS, LABELS):
        style(ax)
        ax.set_title(label, color=INK, fontsize=11)
        rows = data[agent]
        for key, arm, p, color in zip(("q_a", "q_b", "q_c"), "ABC", PROBABILITIES,
                                      ("#784ab1", "#00796b", "#c65419")):
            ax.axhline(p, color=color, ls="--", alpha=.65)
            ax.plot(values(rows, "pull"), values(rows, key), lw=2, color=color,
                    label=f"Arm {arm}  ({p:.0%})")
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1k", "10k"])
        ax.set_ylim(0, .8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .80),
               frameon=False, ncol=3)
    fig.supxlabel("Pulls per run (log scale)", fontsize=10, y=.035)
    save(fig, "q_value_convergence")


def comparison(runs):
    fig = chart("Final win rates across 100 runs per agent",
                "Each dot represents one run of 10,000 pulls. Diamonds and labels show the mean win rate.")
    ax = fig.subplots()
    fig.subplots_adjust(left=.22, top=.79)
    style(ax)
    rng = np.random.default_rng(42)
    for i, (agent, color) in enumerate(zip(AGENTS, COLORS)):
        rates = 100 * values(runs[agent], "average_reward")
        ax.scatter(rates, i + rng.uniform(-.21, .21, len(rates)), s=20, alpha=.48, color=color)
        ax.scatter(rates.mean(), i, marker="D", color=INK, edgecolor="white", s=85)
        ax.text(78, i, f"{rates.mean():.2f}%", ha="right", va="center", weight="bold", color=INK)
    ax.set_yticks(range(3), LABELS)
    ax.set(xlim=(0, 80), ylim=(2.5, -.5), xlabel="Win rate")
    ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    save(fig, "algorithm_comparison")


def main():
    data = read_data(RESULTS / "training.csv")
    runs = read_data(RESULTS / "runs.csv")
    curves(data, "cumulative_reward", "Total wins over time",
           "Mean cumulative reward across 100 runs. Legend values show final wins per run.")
    curves(data, "average_reward", "Running win rate",
           "Mean win rate across 100 runs. Legend values show the final rates.", percent=True, log=True)
    curves(data, "optimal_action_pct", "How often did each agent choose arm B?",
           "Mean share of pulls on the best arm across 100 runs. Legend values show the final shares.", percent=True, log=True)
    curves(data, "cumulative_regret", "Expected wins lost to suboptimal choices",
           "Mean cumulative regret across 100 runs. Lower is better. Legend values show final regret.")
    q_values(data)
    comparison(runs)


if __name__ == "__main__":
    main()
