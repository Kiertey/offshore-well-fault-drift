"""Store all windows, judgements and results in an SQLite database."""

from __future__ import annotations

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.exc import SQLAlchemyError

from well_monitor.exceptions import DatabaseError


class DatabaseManager:
    """Create the SQLite database and handle saving and reading."""

    def __init__(self, url: str, create: bool = False):
        """Connect to the database. With ``create``, all tables are created again and are empty."""
        self.engine = sa.create_engine(url)
        sa.event.listen(self.engine, "connect", self._check_foreign_keys)
        self.metadata = sa.MetaData()
        self._define_tables()
        if create:
            try:
                self.metadata.drop_all(self.engine)
                self.metadata.create_all(self.engine)
            except SQLAlchemyError as error:
                raise DatabaseError(f"the database could not be created: {error}") from error

    @staticmethod
    def _check_foreign_keys(connection, _record) -> None:
        """Let SQLite check foreign keys, which it does not do by default."""
        connection.execute("PRAGMA foreign_keys = ON")

    def _define_tables(self) -> None:
        """Describe the seven tables."""
        integer, text, number, yes_no = sa.Integer, sa.String, sa.Float, sa.Boolean
        sa.Table("events", self.metadata,
                 sa.Column("event", integer, primary_key=True),
                 sa.Column("name", text, nullable=False))
        sa.Table("windows", self.metadata,
                 sa.Column("window_id", integer, primary_key=True),
                 sa.Column("well", text, nullable=False),
                 sa.Column("file", text, nullable=False),
                 sa.Column("end", sa.DateTime, nullable=False),
                 sa.Column("event", integer, sa.ForeignKey("events.event"), nullable=False),
                 sa.Column("state", number),
                 sa.Column("learn", yes_no, nullable=False),
                 sa.Column("scored", yes_no, nullable=False),
                 sa.Column("days", number))
        sa.Table("results", self.metadata,
                 sa.Column("run_id", integer, primary_key=True),
                 sa.Column("test", text, nullable=False),
                 sa.Column("detector", text, nullable=False),
                 *(sa.Column(name, number, nullable=False) for name in
                   ("false_alarms", "missed_faults", "score", "all_windows", "fault_types_equal")),
                 sa.UniqueConstraint("test", "detector"))
        sa.Table("judgements", self.metadata,
                 sa.Column("run_id", integer, sa.ForeignKey("results.run_id"), primary_key=True),
                 sa.Column("window_id", integer, sa.ForeignKey("windows.window_id"), primary_key=True),
                 sa.Column("probability", number, nullable=False),
                 sa.Column("alarm_limit", number, nullable=False),
                 sa.Column("alarm", yes_no, nullable=False),
                 sqlite_with_rowid=False)
        sa.Table("found_by_event", self.metadata,
                 sa.Column("event", integer, sa.ForeignKey("events.event"), primary_key=True),
                 sa.Column("first_version", number, nullable=False),
                 sa.Column("improved", number, nullable=False),
                 sa.Column("wells", integer, nullable=False))
        sa.Table("false_alarms_by_age", self.metadata,
                 sa.Column("age", text, primary_key=True),
                 sa.Column("false_alarms", number, nullable=False),
                 sa.Column("windows", integer, nullable=False),
                 sa.Column("wells", integer, nullable=False))
        sa.Table("fair_choice", self.metadata,
                 sa.Column("test_group", integer, primary_key=True),
                 sa.Column("method", text, nullable=False),
                 sa.Column("own_limit", yes_no, nullable=False),
                 sa.Column("score_on_training_wells", number, nullable=False),
                 sa.Column("score_on_test_wells", number, nullable=False))

    def save(self, table: str, data: pd.DataFrame) -> int:
        """Add rows to a table in one transaction and return their number."""
        rows = data.astype(object).where(data.notna(), None).to_dict("records")
        try:
            with self.engine.begin() as connection:
                connection.execute(self.metadata.tables[table].insert(), rows)
        except SQLAlchemyError as error:
            raise DatabaseError(f"table '{table}' could not be saved: {error}") from error
        return len(rows)

    def query(self, sql: str, **parameters) -> pd.DataFrame:
        """Return the result of a SQL query as a DataFrame."""
        try:
            with self.engine.connect() as connection:
                result = connection.execute(sa.text(sql), parameters)
                return pd.DataFrame(result.all(), columns=list(result.keys()))
        except SQLAlchemyError as error:
            raise DatabaseError(f"the query failed, run main.py first: {error}") from error

    def compact(self) -> None:
        """Release the space of deleted rows, so that the file stays small."""
        with self.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
            connection.execute(sa.text("VACUUM"))

    def close(self) -> None:
        """Release the database file."""
        self.engine.dispose()
