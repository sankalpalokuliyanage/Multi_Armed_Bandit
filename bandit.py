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


class MultiArmedBandit:
    """Each action selects one independent Bernoulli arm."""

    def __init__(self, probabilities):
        self._arms = [Bandit(p) for p in probabilities]
        if not self._arms:
            raise ValueError("Provide at least one arm.")

    @property
    def num_arms(self) -> int:
        return len(self._arms)

    def pull(self, action: int) -> int:
        if not isinstance(action, int) or isinstance(action, bool):
            raise TypeError("Action must be an integer.")
        if not 0 <= action < self.num_arms:
            raise IndexError(f"Choose an action from 0 to {self.num_arms - 1}.")
        return self._arms[action].pull()
