import random


class RandomAgent:
    """Choose each arm with equal probability, regardless of past rewards."""

    def __init__(self, num_arms: int):
        if type(num_arms) is not int or num_arms < 1:
            raise ValueError("num_arms must be a positive integer.")
        self.num_arms = num_arms

    def select_action(self) -> int:
        return random.randrange(self.num_arms)
