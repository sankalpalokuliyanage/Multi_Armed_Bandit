"""Cross-check the published summaries against the individual run records."""

import csv
import unittest
from statistics import mean

from simulation import METRICS, POLICIES, PULLS, RESULTS, RUNS


def records(filename):
    with (RESULTS / filename).open(newline="") as source:
        yield from csv.DictReader(source)


class ResultsTests(unittest.TestCase):
    def check_means(self, rows, summary):
        self.assertEqual(len(rows), RUNS)
        self.assertEqual(len({r["seed"] for r in rows}), RUNS)
        for key in METRICS:
            value = mean(float(r[key]) for r in rows)
            self.assertAlmostEqual(value, float(summary[key]), places=7, msg=key)

    def test_final_training_metrics(self):
        runs = list(records("runs.csv"))
        final = {}
        counts = dict.fromkeys(POLICIES, 0)
        for row in records("training.csv"):
            name = row["agent"]
            counts[name] += 1
            self.assertEqual(int(row["pull"]), counts[name])
            final[name] = row
        for name in POLICIES:
            self.assertEqual(counts[name], PULLS)
            self.check_means([r for r in runs if r["agent"] == name], final[name])

    def test_experiment_checkpoints(self):
        for prefix, key, size in [("epsilon", "epsilon", 8), ("decay", "schedule", 3)]:
            runs = list(records(f"{prefix}_runs.csv"))
            summaries = list(records(f"{prefix}_summary.csv"))
            self.assertEqual(len(summaries), size * 3)
            self.assertEqual(len(runs), len(summaries) * RUNS)
            for summary in summaries:
                with self.subTest(setting=summary[key], pulls=summary["pulls"]):
                    group = [r for r in runs if r[key] == summary[key]
                             and r["pulls"] == summary["pulls"]]
                    self.check_means(group, summary)
