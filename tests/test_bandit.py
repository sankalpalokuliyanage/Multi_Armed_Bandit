import unittest
from unittest.mock import patch

from bandit import MultiArmedBandit


class EnvironmentTests(unittest.TestCase):
    def test_selected_arm_uses_its_own_probability(self):
        env = MultiArmedBandit([0.2, 0.7, 0.4])
        self.assertEqual(env.num_arms, 3)
        with patch("bandit.random.random", side_effect=[0.5, 0.5, 0.5, 0.3]):
            self.assertEqual([env.pull(i) for i in (0, 1, 2, 2)], [0, 1, 0, 1])

    def test_invalid_configuration(self):
        for probabilities in ([], [-0.1], [0.5, 1.1]):
            with self.assertRaises(ValueError):
                MultiArmedBandit(probabilities)

    def test_invalid_actions(self):
        env = MultiArmedBandit([0, 1])
        for action in (-1, 2):
            with self.assertRaises(IndexError):
                env.pull(action)
        for action in (True, 0.5, "1"):
            with self.assertRaises(TypeError):
                env.pull(action)
