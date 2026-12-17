import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from simulator import MODES, PULLS, Simulator, W


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.window = Simulator()
        self.addCleanup(self.window.close)

    def test_controls(self):
        w = self.window
        w.eps.setValue(25)
        self.assertEqual(w.session.agent.epsilon, .25)
        w.step.click()
        self.assertEqual(w.session.n, 1)
        w.start.click()
        self.assertTrue(w.timer.isActive())
        self.assertFalse(w.step.isEnabled())
        w.speed.setValue(7)
        w.timer.timeout.emit()
        w.start.click()
        self.assertFalse(w.timer.isActive())
        self.assertEqual(w.session.n, 101)
        w.reset()
        self.assertTrue(w.mode.isEnabled())
        self.assertEqual(w.session.n, 0)

    def test_full_runs(self):
        w = self.window
        for mode in MODES:
            w.reset()
            w.mode.setCurrentText(mode)
            w.advance(PULLS + 1)
            s = w.session
            self.assertEqual(sum(s.agent.counts), PULLS)
            self.assertAlmostEqual(s.history[-1, 3], s.wins / PULLS)
            self.assertEqual(w.status.text(), "Complete")
            self.assertFalse(w.start.isEnabled())
            if mode.endswith("decay"):
                self.assertAlmostEqual(s.agent.epsilon, .01)
