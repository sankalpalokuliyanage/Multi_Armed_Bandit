"""Run from the project root with python -m experiments.probability_convergence."""

import random
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from bandit import Bandit


CHECKPOINTS = (10, 100, 1_000, 10_000, 100_000)
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "probability_convergence.png"


def simulate(machine, pulls):
    wins = 0
    rates = []
    for count in range(1, pulls + 1):
        wins += machine.pull()
        rates.append(wins / count)
        if count in CHECKPOINTS:
            print(f"{count:>7,} pulls | {wins:>6,} wins | {rates[-1]:.3%}")
    return rates


def save_plot(rates, probability):
    fig = Figure(figsize=(9, 4.6), layout="constrained")
    ax = fig.subplots()
    ax.set_title("Running win rate over 100,000 pulls", loc="left", weight="bold", pad=15)
    ax.set_xscale("log")
    ax.set_xticks([1, *CHECKPOINTS], ["1", *[f"{n:,}" for n in CHECKPOINTS]])
    ax.set_xlabel("Number of pulls (log scale)")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(min(rates + [probability]) - 0.09, 1.03)
    ax.grid(axis="y", color="#e2e8f0")
    ax.spines[["right", "top"]].set_visible(False)
    ax.plot(range(1, len(rates) + 1), rates, color="#006d77", label="Observed win rate")
    ax.axhline(probability, color="#c35119", ls="--", label=f"True probability ({probability:.0%})")
    ax.scatter(CHECKPOINTS, [rates[n - 1] for n in CHECKPOINTS], color="#006d77", zorder=3)
    ax.legend(loc="lower right", frameon=False)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=150)


if __name__ == "__main__":
    random.seed(42)  # Repeat the same sequence for the README example.
    bandit = Bandit(probability=0.7)
    rates = simulate(bandit, CHECKPOINTS[-1])
    save_plot(rates, bandit.probability)
