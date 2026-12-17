import unittest

from experiments.epsilon_decay import schedules, trial


class DecayTests(unittest.TestCase):
    def test_equal_expected_exploration(self):
        for curve in schedules(10000).values():
            self.assertAlmostEqual(sum(curve), 500)
            self.assertTrue(all(0 <= e <= 1 for e in curve))

    def test_decay_shapes(self):
        curves = schedules(10000)
        self.assertTrue(all(curves["Fixed"] == .05))
        for name in ("Linear", "Exponential"):
            curve = curves[name]
            self.assertTrue(all(curve[1:] < curve[:-1]))
            self.assertAlmostEqual(curve[-1], .01)
        self.assertAlmostEqual(curves["Linear"][0], .09)
        self.assertGreater(curves["Exponential"][0], .20)

    def test_repeatable_checkpoints(self):
        curve = schedules(10000)["Linear"]
        rows = list(trial("Linear", curve, 1))
        self.assertEqual(rows, list(trial("Linear", curve, 1)))
        self.assertEqual([r["pulls"] for r in rows], [100, 1000, 10000])
        for row in rows:
            self.assertEqual(row["epsilon"], curve[row["pulls"] - 1])
