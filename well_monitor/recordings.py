"""Read the recordings of real and simulated wells and turn them into windows with features."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from well_monitor.config import DATA_DIR, SENSORS, WINDOW_MIN
from well_monitor.exceptions import RecordingFormatError
from well_monitor.features import compare_with_own_normal, describe_recording, find_learning_period


class RecordingSource(ABC):
    """A file with many recordings, one value per minute."""

    FILE_NAME = ""
    REQUIRED = {"timestamp", "class", "file", "well", *SENSORS}

    def __init__(self, folder: Path = DATA_DIR):
        """Remember where the file is."""
        self.path = Path(folder) / self.FILE_NAME

    def minutes(self) -> pd.DataFrame:
        """Return the recorded values, or raise an error that names the problem."""
        try:
            table = pd.read_parquet(self.path)
        except FileNotFoundError:
            raise  # the message of Python already names the missing file
        except (OSError, ValueError) as error:
            raise RecordingFormatError(f"{self.path.name} could not be read: {error}") from error
        missing = self.REQUIRED - set(table.columns)
        if missing:
            raise RecordingFormatError(f"{self.path.name} lacks the columns {sorted(missing)}")
        return table

    def windows(self) -> pd.DataFrame:
        """Return one row per window with features, event, and the role of the window."""
        recordings = self.minutes().groupby("file", observed=True, sort=False)
        parts = Parallel(n_jobs=-1)(delayed(describe_recording)(recording)
                                    for _, recording in recordings if len(recording) >= WINDOW_MIN)
        parts = [part for part in parts if part is not None]
        if not parts:
            raise RecordingFormatError(f"{self.path.name} holds no labelled recording of one hour or more")
        table = self._select(pd.concat(parts, ignore_index=True)).reset_index(drop=True)
        return self._add_own_normal(table.assign(fault=table["event"] > 0))

    @abstractmethod
    def _select(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return the windows that are kept."""

    @abstractmethod
    def _add_own_normal(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Compare every window with the normal operation that belongs to it."""


class RealWells(RecordingSource):
    """Recordings of real wells. The first normal windows of each well are its learning period."""

    FILE_NAME = "real_minutes.parquet"

    def _select(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Keep each moment of a well once, because some recordings overlap."""
        return windows.drop_duplicates(["well", "end"])

    def _add_own_normal(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Use the learning period of the well as its normal operation."""
        windows["learn"], windows["scored"] = find_learning_period(windows)
        learned = windows["end"].where(windows["learn"]).groupby(windows["well"]).transform("max")
        windows["days"] = (windows["end"] - learned).dt.total_seconds() / 86400
        return compare_with_own_normal(windows, windows["well"], windows["learn"])


class SimulatedWells(RecordingSource):
    """Simulated recordings. They support the training and are never used for a test."""

    FILE_NAME = "simulated_minutes.parquet"

    def _select(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Keep every second window, which is enough for the training."""
        return windows.iloc[::2]

    def _add_own_normal(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Use the normal windows of the recording, or its first window if it has none."""
        normal = ~windows["fault"]
        has_normal = normal.groupby(windows["file"]).transform("any")
        return compare_with_own_normal(windows, windows["file"],
                                       normal.where(has_normal, ~windows["file"].duplicated()))
