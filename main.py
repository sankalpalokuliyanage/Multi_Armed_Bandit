from agents import RandomAgent
from bandit import MultiArmedBandit


def main():
    env = MultiArmedBandit([0.2, 0.7, 0.4])
    agent = RandomAgent(env.num_arms)
    pulls = 30
    attempts = [0] * env.num_arms
    wins = [0] * env.num_arms

    for _ in range(pulls):
        action = agent.select_action()
        reward = env.pull(action)
        attempts[action] += 1
        wins[action] += reward

    for action, count in enumerate(attempts):
        rate = f"{wins[action] / count:.1%}" if count else "untried"
        print(f"Action {action}: {wins[action]}/{count} wins ({rate})")
    print(f"Total reward: {sum(wins)}/{pulls}")


if __name__ == "__main__":
    main()
