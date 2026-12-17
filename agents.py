import random


class RandomAgent:
    """Choose each arm with equal probability, regardless of past rewards."""

    def __init__(self, num_arms: int):
        if type(num_arms) is not int or num_arms < 1:
            raise ValueError("num_arms must be a positive integer.")
        self.num_arms = num_arms
        self.counts = [0] * num_arms
        self.q_values = [0.0] * num_arms

    def select_action(self) -> int:
        return random.randrange(self.num_arms)

    def update(self, action: int, reward: int) -> None:
        """Update the selected arm's average after one Bernoulli reward."""
        if type(action) is not int or not 0 <= action < self.num_arms:
            raise ValueError("Choose a valid arm index.")
        if reward not in (0, 1):
            raise ValueError("Reward must be 0 or 1.")

        self.counts[action] += 1
        n = self.counts[action]
        self.q_values[action] += (reward - self.q_values[action]) / n
