import unittest
from unittest.mock import patch

from agents import RandomAgent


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
