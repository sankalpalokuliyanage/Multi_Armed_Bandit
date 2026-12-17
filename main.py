import argparse

from agents import EpsilonGreedyAgent, GreedyAgent, RandomAgent
from bandit import MultiArmedBandit


def main():
    parser = argparse.ArgumentParser(description="Run 30 bandit pulls.")
    parser.add_argument("--agent", choices=["greedy", "random", "epsilon-greedy"], default="greedy")
    parser.add_argument("--epsilon", type=float, help="Exploration probability for epsilon-greedy (default 0.1)")
    args = parser.parse_args()
    if args.epsilon is not None and args.agent != "epsilon-greedy":
        parser.error("--epsilon requires --agent epsilon-greedy")
    env = MultiArmedBandit([0.2, 0.7, 0.4])
    if args.agent == "epsilon-greedy":
        epsilon = 0.1 if args.epsilon is None else args.epsilon
        if not 0 <= epsilon <= 1:
            parser.error("--epsilon must be between 0 and 1")
        agent = EpsilonGreedyAgent(env.num_arms, epsilon)
        print(f"Epsilon: {agent.epsilon}")
    elif args.agent == "random":
        agent = RandomAgent(env.num_arms)
    else:
        agent = GreedyAgent(env.num_arms)
    print(f"Agent: {args.agent}")
    pulls = 30
    wins = [0] * env.num_arms

    for _ in range(pulls):
        action = agent.select_action()
        reward = env.pull(action)
        agent.update(action, reward)
        wins[action] += reward

    for action, count in enumerate(agent.counts):
        rate = f"{wins[action] / count:.1%}" if count else "untried"
        estimate = f"{agent.q_values[action]:.4f}" if count else "N/A"
        print(f"Action {action}: {wins[action]}/{count} wins ({rate}), Q = {estimate}")
    print(f"Total reward: {sum(wins)}/{pulls}")


if __name__ == "__main__":
    main()
