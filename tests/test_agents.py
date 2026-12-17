import unittest
from unittest.mock import patch

from agents import RandomAgent


class RandomAgentTests(unittest.TestCase):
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
