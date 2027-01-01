"""Tests of the test plans, the measures and the ageing."""

import unittest

import numpy as np
import pandas as pd

from tests.test_detectors import make_windows
from tests.helpers import make_recording, make_wells
from well_monitor.ageing import false_alarms_by_age, learn_again
from well_monitor.detectors import FirstVersion
from well_monitor.evaluation import (Evaluator, KnownWellsByRecording, KnownWellsMixed, NewWells, measures,
                                     range_by_wells, rates)
from well_monitor.exceptions import TooFewWellsError


class TestPlanTest(unittest.TestCase):
    """Check what training and test may share."""

    @classmethod
    def setUpClass(cls):
        """Create six wells with one recording each."""
        cls.windows = make_windows(make_wells(6))

    def test_new_wells_share_no_well(self):
        """No well is in the training and in the test, and every window is tested once."""
        splits = NewWells(1, folds=3).splits(self.windows)
        for train, test in splits:
            shared = set(self.windows["well"].iloc[train]) & set(self.windows["well"].iloc[test])
            self.assertEqual(shared, set())
        self.assertEqual(sorted(np.concatenate([test for _, test in splits])), list(range(len(self.windows))))

    def test_separate_recordings_share_no_file(self):
        """No recording is in the training and in the test."""
        for train, test in KnownWellsByRecording(folds=3).splits(self.windows):
            self.assertFalse(set(self.windows["file"].iloc[train]) & set(self.windows["file"].iloc[test]))

    def test_mixed_windows_share_the_wells(self):
        """The mixed test knows every well, which is why it looks better."""
        for train, _ in KnownWellsMixed(folds=3).splits(self.windows):
            self.assertEqual(self.windows["well"].iloc[train].nunique(), 6)

    def test_too_few_wells(self):
        """Six wells cannot fill ten groups."""
        with self.assertRaises(TooFewWellsError) as caught:
            NewWells(1).splits(self.windows)
        self.assertEqual((caught.exception.wells, caught.exception.folds), (6, 10))

    def test_evaluator_judges_every_window(self):
        """Every window has a probability, a limit and a matching alarm."""
        judged = Evaluator(self.windows, self.windows, jobs=1).judge(
            NewWells(1, folds=3), lambda: FirstVersion(trees=5))
        self.assertFalse(judged.isna().any().any())
        self.assertTrue(((judged["probability"] > judged["alarm_limit"]) == judged["alarm"]).all())


class MeasuresTest(unittest.TestCase):
    """Check the measures on a table that can be counted by hand."""

    def setUp(self):
        """Well a has four windows, well b has ten."""
        self.windows = pd.DataFrame({
            "well": ["a"] * 4 + ["b"] * 10, "event": [0, 0, 3, 3] + [0] * 8 + [4] * 2, "scored": True})
        self.windows["fault"] = self.windows["event"] > 0
        self.alarm = pd.Series([True, False, True, False] + [False] * 8 + [True] * 2)

    def test_every_well_counts_the_same(self):
        """Well a has 50 % false alarms, well b none, so the mean is 25 %."""
        found = measures(self.alarm, self.windows)
        self.assertAlmostEqual(found["false_alarms"], 0.25)
        self.assertAlmostEqual(found["missed_faults"], 0.25)
        self.assertAlmostEqual(found["score"], 0.75)
        self.assertAlmostEqual(found["all_windows"], 12 / 14)

    def test_range_contains_the_gain(self):
        """Without a difference between two versions, the gain is exactly zero."""
        table = rates(self.alarm, self.windows)
        np.testing.assert_allclose(range_by_wells(table, table, draws=50)["gain"], 0)


class AgeingTest(unittest.TestCase):
    """Check learning again on a well that is recorded over several months."""

    def setUp(self):
        """Create four normal recordings with at least 38 days between them."""
        days = ("2020-01-01", "2020-02-10", "2020-03-20", "2020-07-15")
        self.windows = make_windows(pd.concat([make_recording(start=day, hours=24) for day in days]))
        last = self.windows["end"].where(self.windows["learn"]).max()
        self.windows["days"] = (self.windows["end"] - last).dt.total_seconds() / 86400

    def test_well_is_learned_again(self):
        """Later recordings get their own learning period, and no fault is ever used."""
        again = learn_again(self.windows, size=10)
        self.assertGreater(again["block"].nunique(), 1)
        self.assertGreater(again["learn"].sum(), self.windows["learn"].sum())
        self.assertFalse((again["learn"] & again["fault"]).any())

    def test_windows_use_only_earlier_learning(self):
        """A window is never compared with normal operation from its future."""
        again = learn_again(self.windows, size=10)
        finished = again["end"].where(again["learn"]).groupby(again["block"]).transform("max")
        self.assertTrue((again["end"] > finished)[~again["learn"]].all())

    def test_false_alarms_by_age(self):
        """Alarms only in the last recording appear only in the last age group."""
        alarm = self.windows["end"] > pd.Timestamp("2020-07-14")
        table = false_alarms_by_age(self.windows, alarm).set_index("age")["false_alarms"]
        self.assertEqual(table.iloc[-1], 1.0)
        self.assertEqual(table.iloc[0], 0.0)


if __name__ == "__main__":
    unittest.main()
