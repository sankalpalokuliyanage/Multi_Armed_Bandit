from bandit import Bandit


def main():
    machine = Bandit(probability=0.7)
    pulls = 10
    total_reward = 0

    for attempt in range(1, pulls + 1):
        reward = machine.pull()
        total_reward += reward
        print(f"Pull {attempt}: reward = {reward}")

    print(f"Total wins: {total_reward}/{pulls}")


if __name__ == "__main__":
    main()
