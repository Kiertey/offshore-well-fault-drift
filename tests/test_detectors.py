"""Tests of the detectors and their alarm limits."""

import unittest

import numpy as np
import pandas as pd

from tests.helpers import make_recording, make_wells
from well_monitor.detectors import (CombinedDetector, Detector, FirstVersion, OwnNormal, RecentPast, alarm_limits,
                                    balanced_weights)
from well_monitor.exceptions import NotTrainedError
from well_monitor.features import compare_with_own_normal, describe_recording, find_learning_period


def make_windows(minutes: pd.DataFrame) -> pd.DataFrame:
    """Return the windows of artificial recordings with all features."""
    table = pd.concat([describe_recording(part) for _, part in minutes.groupby("file")], ignore_index=True)
    table["fault"] = table["event"] > 0
    table["learn"], table["scored"] = find_learning_period(table)
    return compare_with_own_normal(table, table["well"], table["learn"])


class DetectorTest(unittest.TestCase):
    """Check training, judgement and limits on artificial wells."""

    @classmethod
    def setUpClass(cls):
        """Create six wells for the training and one new well."""
        cls.wells = make_windows(make_wells(6))
        cls.new = make_windows(make_recording("WELL-00099", fault_from=8, level=5000.0, seed=99))

    def test_relative_features_work_on_a_new_pressure_level(self):
        """A doubled pressure is found although the new well has a level never seen before."""
        for kind in (RecentPast, OwnNormal):
            detector = kind(use_simulated=False, trees=20).train(self.wells, self.wells)
            found = detector.probability(self.new) > 0.5
            late = self.new["end"] >= self.new.loc[self.new["fault"], "end"].min() + pd.Timedelta(hours=1)
            self.assertGreater(found[late & self.new["fault"]].mean(), 0.9, kind.name)
            self.assertLess(found[~self.new["fault"]].mean(), 0.1, kind.name)

    def test_untrained_detector(self):
        """A detector without training raises an error of this package."""
        with self.assertRaises(NotTrainedError):
            FirstVersion().probability(self.new)

    def test_training_needs_both_classes(self):
        """Training on normal windows alone is a wrong value."""
        with self.assertRaises(ValueError):
            FirstVersion().train(self.wells[~self.wells["fault"]], self.wells)

    def test_abstract_class_cannot_be_used(self):
        """The common interface has no behaviour of its own."""
        with self.assertRaises(TypeError):
            Detector()

    def test_combined_detector_returns_the_mean(self):
        """The combined probability is the mean of both members."""
        members = [RecentPast(trees=5), OwnNormal(trees=5)]
        combined = CombinedDetector(members).train(self.wells, self.wells)
        expected = (members[0].probability(self.new) + members[1].probability(self.new)) / 2
        np.testing.assert_allclose(combined.probability(self.new), expected)
        with self.assertRaises(ValueError):
            CombinedDetector([])

    def test_wells_and_classes_count_the_same(self):
        """A long recording does not weigh more than a short one."""
        table = pd.DataFrame({"event": [0] * 10 + [0] * 2 + [4] * 3, "well": ["a"] * 10 + ["b"] * 2 + ["a"] * 3})
        table["fault"] = table["event"] > 0
        weight = pd.Series(balanced_weights(table))
        total = weight.groupby([table["event"], table["well"]]).sum()
        self.assertAlmostEqual(total[0, "a"], total[0, "b"])
        self.assertAlmostEqual(weight[table["fault"]].sum(), weight[~table["fault"]].sum())

    def test_own_limit(self):
        """A restless well gets a higher limit, a calm well keeps the basic limit."""
        probability = pd.Series([0.7, 0.8, 0.9, 0.1, 0.1, 0.9])
        well = pd.Series(["restless"] * 3 + ["calm"] * 3)
        learn = pd.Series([True, True, False, True, True, False])
        limits = alarm_limits(probability, well, learn)
        self.assertAlmostEqual(limits[2], 0.795)
        self.assertEqual(limits[5], 0.5)


if __name__ == "__main__":
    unittest.main()
