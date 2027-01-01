"""Exceptions that are specific to this package."""


class WellMonitorError(Exception):
    """Parent class of all errors raised by this package."""


class RecordingFormatError(WellMonitorError):
    """Raised when a data file is unreadable or lacks columns."""


class TooFewWellsError(WellMonitorError):
    """Raised when there are fewer wells than test groups."""

    def __init__(self, wells: int, folds: int):
        """Store how many wells exist and how many groups were asked for."""
        self.wells = wells
        self.folds = folds
        super().__init__(f"{wells} wells cannot be divided into {folds} test groups")


class NotTrainedError(WellMonitorError):
    """Raised when a detector is used before it was trained."""


class DatabaseError(WellMonitorError):
    """Raised when results cannot be saved to or read from the database."""
