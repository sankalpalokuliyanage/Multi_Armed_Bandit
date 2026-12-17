import random


class Bandit:
    """A single machine that pays either 1 or 0 on each pull."""

    def __init__(self, probability: float):
        if not 0 <= probability <= 1:
            raise ValueError("Probability must be between 0 and 1.")
        self.probability = probability

    def pull(self) -> int:
        # Each pull draws a fresh number from 0 (inclusive) to 1 (exclusive).
        if random.random() < self.probability:
            return 1
        return 0
