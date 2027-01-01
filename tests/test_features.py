"""Tests of the windows, the learning period and the comparison with normal operation."""

import unittest

import numpy as np
import pandas as pd

from tests.helpers import make_recording
from well_monitor.features import compare_with_own_normal, describe_recording, find_learning_period


class DescribeRecordingTest(unittest.TestCase):
    """Check the features of single recordings."""

    def test_one_window_every_half_hour(self):
        """Twelve hours give 23 windows, because the first one needs a full hour."""
        self.assertEqual(len(describe_recording(make_recording(hours=12))), 23)

    def test_features_never_look_ahead(self):
        """Changing the future does not change the description of the past."""
        recording = make_recording(hours=12)
        changed = recording.copy()
        changed.loc[6 * 60:, "P-TPT"] = 999.0
        before, after = describe_recording(recording), describe_recording(changed)
        past = before["end"] < recording["timestamp"].iloc[6 * 60]
        pd.testing.assert_frame_equal(before[past], after[past])
        self.assertFalse(before[~past].equals(after[~past]))

    def test_developing_fault_keeps_its_event(self):
        """The label 104 stands for a developing fault of event 4."""
        recording = make_recording(hours=3)
        recording["class"] = 104.0
        self.assertEqual(set(describe_recording(recording)["event"]), {4})

    def test_recording_without_labels(self):
        """Nothing can be learned or tested without labels."""
        self.assertIsNone(describe_recording(make_recording(hours=3).assign(**{"class": np.nan})))

    def test_missing_sensor_stays_missing(self):
        """A missing sensor is not replaced by an invented value."""
        recording = make_recording(hours=3).assign(QGL=np.nan)
        self.assertTrue(describe_recording(recording)["QGL|raw_level"].isna().all())


class OwnNormalTest(unittest.TestCase):
    """Check the learning period and the comparison with it."""

    def setUp(self):
        """Describe one recording of 48 hours with a fault after 40 hours."""
        windows = describe_recording(make_recording(hours=48, fault_from=40))
        self.windows = windows.assign(fault=windows["event"] > 0)
        self.learn, self.scored = find_learning_period(self.windows)

    def test_learning_uses_at_most_half_of_the_normal_windows(self):
        """Normal windows must remain for the test."""
        normal = (~self.windows["fault"]).sum()
        self.assertEqual(self.learn.sum(), normal // 2)

    def test_learning_never_overlaps_with_scoring(self):
        """No window is used for learning and for scoring, and no fault is used for learning."""
        self.assertFalse((self.learn & self.scored).any())
        self.assertFalse((self.learn & self.windows["fault"]).any())

    def test_doubled_value_gives_a_relative_difference_of_one(self):
        """The fault doubles the level, so the difference equals the normal level."""
        table = compare_with_own_normal(self.windows, self.windows["well"], self.learn)
        self.assertAlmostEqual(table["P-TPT|own_level"].iloc[-1], 1.0, places=1)
        self.assertAlmostEqual(table["P-TPT|own_level"][self.learn].median(), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
