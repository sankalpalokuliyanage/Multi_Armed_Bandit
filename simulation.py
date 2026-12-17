"""Compare three bandit policies over repeated, independently seeded runs."""

import csv
import random
from pathlib import Path

from agents import EpsilonGreedyAgent, GreedyAgent, RandomAgent
from bandit import MultiArmedBandit

PROBABILITIES = (0.2, 0.7, 0.4)
RUNS = 100
PULLS = 10_000
SEED = 42
RESULTS = Path(__file__).resolve().parent / "results"
POLICIES = {
    "random": RandomAgent,
    "greedy": GreedyAgent,
    "epsilon-greedy": lambda n: EpsilonGreedyAgent(n, epsilon=0.1),
}
METRICS = ["cumulative_reward", "average_reward", "optimal_action_pct",
           "cumulative_regret", "q_a", "q_b", "q_c"]


def train(agent, env, probabilities, pulls):
    """Yield a snapshot after each update. Only the evaluator sees true odds."""
    best = max(probabilities)
    wins = optimal = 0
    regret = 0.0
    for step in range(1, pulls + 1):
        action = agent.select_action()
        reward = env.pull(action)
        agent.update(action, reward)

        wins += reward
        optimal += probabilities[action] == best
        regret += best - probabilities[action]
        yield (wins, wins / step, 100 * optimal / step, regret, *agent.q_values)


def compare(curves, runs, run_count=RUNS, pulls=PULLS):
    curves.writerow(["agent", "pull", *METRICS])
    runs.writerow(["agent", "run", "seed", *METRICS])
    for name, create_agent in POLICIES.items():
        totals = [[0.0] * len(METRICS) for _ in range(pulls)]
        for run in range(1, run_count + 1):
            seed = f"{SEED}-{name}-{run}"
            random.seed(seed)
            env = MultiArmedBandit(PROBABILITIES)
            agent = create_agent(env.num_arms)
            for i, snapshot in enumerate(train(agent, env, PROBABILITIES, pulls)):
                for column, value in enumerate(snapshot):
                    totals[i][column] += value
            runs.writerow([name, run, seed, *snapshot])

        for step, row in enumerate(totals, start=1):
            means = [round(value / run_count, 8) for value in row]
            curves.writerow([name, step, *means])
        print(name, dict(zip(METRICS, means)))


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "training.csv").open("w", newline="") as curves, (
        RESULTS / "runs.csv"
    ).open("w", newline="") as runs:
        compare(csv.writer(curves, lineterminator="\n"), csv.writer(runs, lineterminator="\n"))
