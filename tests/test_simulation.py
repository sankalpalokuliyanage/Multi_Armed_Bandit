import unittest
from unittest.mock import Mock

from agents import RandomAgent
from simulation import train


class TrackingTests(unittest.TestCase):
    def test_metrics_and_q_snapshots(self):
        agent = RandomAgent(3)
        agent.select_action = Mock(side_effect=[0, 1, 0])
        env = Mock()
        env.pull.side_effect = [1, 0, 0]
        history = list(train(agent, env, [0.25, 0.75, 0.5], 3))
        self.assertEqual(history[0], (1, 1, 0, 0.5, 1, 0, 0))
        self.assertEqual(history[1], (1, 0.5, 50, 0.5, 1, 0, 0))
        self.assertEqual(history[2], (1, 1/3, 100/3, 1, 0.5, 0, 0))

    def test_tied_best_actions_both_count(self):
        agent = RandomAgent(2)
        agent.select_action = Mock(side_effect=[0, 1])
        env = Mock()
        env.pull.return_value = 0
        for row in train(agent, env, [0.7, 0.7], 2):
            self.assertEqual(row[2:4], (100, 0))
