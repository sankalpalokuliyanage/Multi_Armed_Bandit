from bandit import MultiArmedBandit


def main():
    env = MultiArmedBandit([0.2, 0.7, 0.4])
    rounds = 10
    wins = [0] * env.num_arms

    # Try every arm once per round, regardless of previous rewards.
    for _ in range(rounds):
        for action in range(env.num_arms):
            reward = env.pull(action)
            wins[action] += reward

    for action, count in enumerate(wins):
        print(f"Action {action}: {count}/{rounds} wins ({count / rounds:.0%})")


if __name__ == "__main__":
    main()
