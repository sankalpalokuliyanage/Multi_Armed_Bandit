import random


class BanditAgent:
    """Track per-arm counts and sample averages for different policies."""

    def __init__(self, num_arms: int):
        if type(num_arms) is not int or num_arms < 1:
            raise ValueError("num_arms must be a positive integer.")
        self.num_arms = num_arms
        self.counts = [0] * num_arms
        self.q_values = [0.0] * num_arms

    def update(self, action: int, reward: int) -> None:
        """Update the selected arm's average after one Bernoulli reward."""
        if type(action) is not int or not 0 <= action < self.num_arms:
            raise ValueError("Choose a valid arm index.")
        if reward not in (0, 1):
            raise ValueError("Reward must be 0 or 1.")

        self.counts[action] += 1
        n = self.counts[action]
        self.q_values[action] += (reward - self.q_values[action]) / n


class RandomAgent(BanditAgent):
    def select_action(self) -> int:
        return random.randrange(self.num_arms)


class GreedyAgent(BanditAgent):
    """Choose a highest-valued arm, breaking ties uniformly at random."""

    def select_action(self) -> int:
        best_value = max(self.q_values)
        best_actions = [
            action for action, value in enumerate(self.q_values)
            if value == best_value
        ]
        return random.choice(best_actions)


class EpsilonGreedyAgent(GreedyAgent):
    """Explore uniformly with probability epsilon, otherwise act greedily."""

    def __init__(self, num_arms: int, epsilon: float = 0.1):
        super().__init__(num_arms)
        if not 0 <= epsilon <= 1:
            raise ValueError("Epsilon must be between 0 and 1.")
        self.epsilon = epsilon

    def select_action(self) -> int:
        if random.random() < self.epsilon:
            return random.randrange(self.num_arms)
        return super().select_action()
