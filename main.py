from agents import RandomAgent
from bandit import MultiArmedBandit


def main():
    env = MultiArmedBandit([0.2, 0.7, 0.4])
    agent = RandomAgent(env.num_arms)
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
