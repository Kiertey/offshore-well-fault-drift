"""Tests of the database and the charts."""

import unittest

import pandas as pd

from well_monitor.charts import Visualizer
from well_monitor.database import DatabaseManager
from well_monitor.exceptions import DatabaseError


class DatabaseManagerTest(unittest.TestCase):
    """Check saving and reading in a database in memory."""

    def setUp(self):
        """Create an empty database."""
        self.database = DatabaseManager("sqlite://", create=True)
        self.addCleanup(self.database.close)
        self.database.save("events", pd.DataFrame({"event": [0, 4], "name": ["Normal", "Flow instability"]}))

    def test_save_and_query(self):
        """A parameter selects the matching row."""
        found = self.database.query("SELECT name FROM events WHERE event = :event", event=4)
        self.assertEqual(found["name"].tolist(), ["Flow instability"])

    def test_duplicate_key(self):
        """A failed transaction raises an error and leaves the table unchanged."""
        with self.assertRaises(DatabaseError):
            self.database.save("events", pd.DataFrame({"event": [5, 0], "name": ["new", "old"]}))
        self.assertEqual(len(self.database.query("SELECT * FROM events")), 2)

    def test_unknown_event(self):
        """A foreign key protects against results for unknown events."""
        with self.assertRaises(DatabaseError):
            self.database.save("found_by_event", pd.DataFrame(
                {"event": [99], "first_version": [0.1], "improved": [0.2], "wells": [1]}))

    def test_missing_table(self):
        """The error tells the user what to do."""
        with self.assertRaisesRegex(DatabaseError, "run main.py first"):
            self.database.query("SELECT * FROM nothing")


class VisualizerTest(unittest.TestCase):
    """Check the preparation of chart data."""

    def test_periods(self):
        """Two separate runs of alarms give two periods, each starting one step earlier."""
        table = pd.DataFrame({"end": pd.date_range("2020-01-01 01:00", periods=5, freq="30min"),
                              "alarm": [True, True, False, False, True]})
        periods = Visualizer.periods(table, "alarm")
        self.assertEqual(len(periods), 2)
        self.assertEqual(periods[0], (pd.Timestamp("2020-01-01 00:30"), pd.Timestamp("2020-01-01 01:30")))


if __name__ == "__main__":
    unittest.main()
