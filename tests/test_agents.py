import unittest
from unittest.mock import patch

from agents import EpsilonGreedyAgent, GreedyAgent, RandomAgent


class EpsilonGreedyAgentTests(unittest.TestCase):
    def test_default_threshold(self):
        agent = EpsilonGreedyAgent(3)
        agent.update(1, 1)
        with patch("agents.random.random", side_effect=[0.09, 0.1]):
            with patch("agents.random.randrange", return_value=2) as draw:
                self.assertEqual(agent.select_action(), 2)
                self.assertEqual(agent.select_action(), 1)
                draw.assert_called_once_with(3)

    def test_zero_always_exploits(self):
        agent = EpsilonGreedyAgent(3, 0)
        agent.update(2, 1)
        with patch("agents.random.random", return_value=0):
            self.assertEqual(agent.select_action(), 2)

    def test_one_always_explores(self):
        agent = EpsilonGreedyAgent(3, 1)
        agent.update(2, 1)
        with patch("agents.random.randrange", return_value=0):
            self.assertEqual(agent.select_action(), 0)

    def test_invalid_epsilon(self):
        for epsilon in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                EpsilonGreedyAgent(3, epsilon)


class GreedyAgentTests(unittest.TestCase):
    @patch("agents.random.choice", return_value=2)
    def test_initial_tie_includes_every_arm(self, choose):
        agent = GreedyAgent(3)
        self.assertEqual(agent.select_action(), 2)
        choose.assert_called_once_with([0, 1, 2])

    @patch("agents.random.choice", return_value=1)
    def test_only_maxima_enter_tie(self, choose):
        agent = GreedyAgent(3)
        agent.update(1, 1)
        agent.update(2, 1)
        self.assertEqual(agent.select_action(), 1)
        choose.assert_called_once_with([1, 2])

    def test_follows_updated_estimates(self):
        agent = GreedyAgent(3)
        agent.update(2, 1)
        agent.update(2, 0)
        self.assertEqual(agent.select_action(), 2)
        agent.update(1, 1)
        self.assertEqual(agent.select_action(), 1)


class RandomAgentTests(unittest.TestCase):
    def test_running_means_are_independent(self):
        agent = RandomAgent(3)
        agent.update(1, 1)
        self.assertEqual(agent.q_values, [0.0, 1.0, 0.0])
        agent.update(0, 0)
        agent.update(1, 0)
        self.assertEqual(agent.q_values[1], 0.5)
        agent.update(1, 1)
        self.assertEqual(agent.counts, [1, 3, 0])
        self.assertAlmostEqual(agent.q_values[1], 2 / 3)
        self.assertEqual(agent.q_values[0], 0.0)

    def test_invalid_feedback_preserves_estimates(self):
        agent = RandomAgent(2)
        for action, reward in [(-1, 1), (2, 0), (0, 2)]:
            with self.assertRaises(ValueError):
                agent.update(action, reward)
        self.assertEqual(agent.counts, [0, 0])
        self.assertEqual(agent.q_values, [0.0, 0.0])

    def test_single_arm(self):
        self.assertEqual(RandomAgent(1).select_action(), 0)

    def test_new_draw_for_every_pull(self):
        agent = RandomAgent(3)
        with patch("agents.random.randrange", side_effect=[2, 2, 0]) as draw:
            self.assertEqual([agent.select_action() for _ in range(3)], [2, 2, 0])
            draw.assert_called_with(3)

    def test_invalid_arm_count(self):
        for count in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                RandomAgent(count)
