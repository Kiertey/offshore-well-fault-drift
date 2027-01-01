"""Tests of reading the data files."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from tests.helpers import make_wells
from well_monitor.exceptions import RecordingFormatError
from well_monitor.recordings import RealWells, SimulatedWells


class RecordingSourceTest(unittest.TestCase):
    """Check correct and damaged files."""

    def setUp(self):
        """Create an empty data folder."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_real_wells(self):
        """Every well has learning windows, scored windows and its own comparison."""
        make_wells(3).to_parquet(self.folder / RealWells.FILE_NAME)
        windows = RealWells(self.folder).windows()
        self.assertEqual(windows["well"].nunique(), 3)
        self.assertTrue(windows.groupby("well")["learn"].any().all())
        self.assertIn("P-TPT|own_unusual_level", windows)

    def test_simulated_wells_keep_every_second_window(self):
        """Half of the 23 windows of each recording are enough."""
        make_wells(2).to_parquet(self.folder / SimulatedWells.FILE_NAME)
        self.assertEqual(len(SimulatedWells(self.folder).windows()), 23)

    def test_overlapping_recordings_count_once(self):
        """The same hours of a well in two files are kept once."""
        wells = make_wells(1)
        pd.concat([wells, wells.assign(file="0/copy")]).to_parquet(self.folder / RealWells.FILE_NAME)
        self.assertFalse(RealWells(self.folder).windows().duplicated(["well", "end"]).any())

    def test_missing_file(self):
        """The standard exception is kept for a missing file."""
        with self.assertRaises(FileNotFoundError):
            RealWells(self.folder).minutes()

    def test_damaged_file(self):
        """An unreadable file raises an error of this package."""
        (self.folder / RealWells.FILE_NAME).write_text("not a parquet file")
        with self.assertRaises(RecordingFormatError):
            RealWells(self.folder).minutes()

    def test_missing_column(self):
        """The error names the missing column."""
        make_wells(1).drop(columns="P-TPT").to_parquet(self.folder / RealWells.FILE_NAME)
        with self.assertRaisesRegex(RecordingFormatError, "P-TPT"):
            RealWells(self.folder).minutes()


if __name__ == "__main__":
    unittest.main()
