"""Reproduce decision 26 with frozen synthetic results and no provider calls."""

import csv
import unittest
from pathlib import Path


class TestReplay(unittest.TestCase):
    def test_limited_upgrades(self):
        path = Path(__file__).resolve().parents[1] / "eval" / "queue_replay.csv"
        with path.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 300)
        self.assertEqual(len({r["id"] for r in rows}), len(rows))

        def matches(ordered, limit):
            return sum(
                row["model" if index < limit else "local"] in row["gold"].split()
                for index, row in enumerate(ordered)
            )

        priority = sorted(rows, key=lambda row: row["placeholder"] != "1")
        self.assertEqual(matches(rows, 75), 195)
        self.assertEqual(matches(priority, 75), 206)
        self.assertEqual(matches(rows, 300), 259)
        self.assertEqual(matches(priority, 300), 259)
