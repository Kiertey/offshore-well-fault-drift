"""Tests of the dashboard."""

import unittest

import pandas as pd

from dashboard import Dashboard, DashboardData
from tests.helpers import make_recording


def make_data() -> DashboardData:
    """Return one artificial well: learned until 06:00, a fault from 08:00, and one false alarm at 07:00."""
    minutes = make_recording(hours=12, fault_from=8)
    ends = pd.date_range("2020-01-01 01:00", "2020-01-01 11:30", freq="30min")
    windows = pd.DataFrame({"window_id": range(len(ends)), "well": "WELL-00001", "file": minutes["file"].iloc[0],
                            "end": ends, "state": 0.0})
    windows["event"] = (ends > "2020-01-01 08:00") * 4
    windows["learn"] = ends <= "2020-01-01 06:00"
    windows["scored"] = ~windows["learn"]
    windows["days"] = (ends - pd.Timestamp("2020-01-01 06:00")).total_seconds() / 86400
    alarm = (windows["event"] > 0) | (ends == "2020-01-01 07:00")
    judgements = pd.concat([pd.DataFrame({
        "window_id": windows["window_id"], "detector": name, "probability": alarm * 0.8 + 0.1,
        "alarm_limit": 0.5, "alarm": alarm}) for name in ("First version", "Improved")])
    names = ["false_alarms", "missed_faults", "score"]
    results = pd.DataFrame([[test, name, 0.1, 0.2, 0.85] for name in ("First version", "Improved") for test in
                            ("New wells, grouping 1", "Known wells, hours mixed", "Known wells, recordings separate")],
                           columns=["test", "detector", *names])
    tables = {"results": results,
              "found_by_event": pd.DataFrame({"event": [4], "first_version": [0.5], "improved": [0.8], "wells": [1]}),
              "false_alarms_by_age": pd.DataFrame({"age": ["1 day"], "false_alarms": [0.1], "windows": [9], "wells": [1]}),
              "by_well": pd.DataFrame({"well": ["WELL-00001"], "once": [0.2], "again": [0.1]})}
    return DashboardData(windows, judgements, minutes, tables)


class DashboardTest(unittest.TestCase):
    """Check the content of the page on an artificial well."""

    def setUp(self):
        """Create the page."""
        self.page = Dashboard(make_data())

    def test_finished_recording(self):
        """A paused recording is shown completely, with a correct summary."""
        self.assertIn("1 of 4", self.page._summary.object)
        self.assertIn("7 of 7", self.page._summary.object)
        self.assertEqual(self.page._status.label, "Alarm")

    def test_largest_change(self):
        """The artificial fault doubles all values, which is a change of about 100 %."""
        _, change = self.page.data.largest_change("WELL-00001", self.page.recording, pd.Timestamp("2020-01-01 11:30"))
        self.assertAlmostEqual(change, 1.0, places=1)

    def test_replay_hides_the_future_and_the_label(self):
        """During the replay, later windows and the label are not shown."""
        self.page.restart = True
        self.assertTrue(self.page.running)
        for _ in range(3):
            self.page._tick()
        shown = self.page._plot.select_one({"name": "judgements"}).data["end"]
        self.assertEqual(len(shown), 4)
        self.assertEqual(self.page._tiles["label"].object, "Hidden during the replay")
        self.assertEqual(self.page._tiles["age"].object, "Learning period")

    def test_replay_stops_at_the_end(self):
        """The clock stops after the last window."""
        self.page.restart = True
        for _ in range(30):
            self.page._tick()
        self.assertFalse(self.page.running)
        self.assertEqual(self.page.position, 22)


if __name__ == "__main__":
    unittest.main()
