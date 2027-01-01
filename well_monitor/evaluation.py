"""Test plans, measures, and the evaluation of detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from well_monitor.config import FOLDS, SEED
from well_monitor.detectors import Detector
from well_monitor.exceptions import TooFewWellsError


class TestPlan(ABC):
    """A way to divide the windows into training and test windows."""

    __test__ = False  # tells test tools that this class is not a unit test

    def __init__(self, name: str, folds: int = FOLDS):
        """Store the name and the number of test groups."""
        self.name = name
        self.folds = folds

    @abstractmethod
    def splits(self, windows: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return pairs of training positions and test positions."""


class NewWells(TestPlan):
    """All windows of a well are either in the training or in the test."""

    def __init__(self, grouping: int, folds: int = FOLDS):
        """The grouping number sets the random division of the wells."""
        super().__init__(f"New wells, grouping {grouping}", folds)
        self.grouping = grouping

    def splits(self, windows: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Divide the wells at random into groups."""
        wells = windows["well"].unique()
        if len(wells) < self.folds:
            raise TooFewWellsError(len(wells), self.folds)
        groups = np.array_split(np.random.default_rng(self.grouping).permutation(wells), self.folds)
        inside = [windows["well"].isin(group).to_numpy() for group in groups]
        return [(np.flatnonzero(~test), np.flatnonzero(test)) for test in inside]


class KnownWellsMixed(TestPlan):
    """Windows are divided at random, so neighbouring hours can be in training and test."""

    def __init__(self, folds: int = FOLDS):
        """Name the plan."""
        super().__init__("Known wells, hours mixed", folds)

    def splits(self, windows: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Divide the windows at random with equal shares of faults."""
        plan = StratifiedKFold(self.folds, shuffle=True, random_state=SEED)
        return list(plan.split(windows, windows["fault"]))


class KnownWellsByRecording(TestPlan):
    """A recording is either in the training or in the test, but its well can be in both."""

    def __init__(self, folds: int = FOLDS):
        """Name the plan."""
        super().__init__("Known wells, recordings separate", folds)

    def splits(self, windows: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Divide the recordings at random with similar shares of faults."""
        plan = StratifiedGroupKFold(self.folds, shuffle=True, random_state=SEED)
        return list(plan.split(windows, windows["fault"], windows["file"]))


def rates(alarm: pd.Series, windows: pd.DataFrame, where: pd.Series | None = None) -> pd.Series:
    """Return the share of correctly judged windows for every event and well."""
    where = windows["scored"] if where is None else where
    right = (alarm == windows["fault"])[where]
    return right.groupby([windows["fault"], windows["event"], windows["well"]]).mean()


def score(table: pd.Series) -> float:
    """Return the mean of two shares: normal windows without alarm and fault windows found."""
    return float((table[False].mean() + table[True].mean()) / 2)


def measures(alarm: pd.Series, windows: pd.DataFrame, where: pd.Series | None = None) -> dict[str, float]:
    """Return all measures of one test."""
    where = windows["scored"] if where is None else where
    table = rates(alarm, windows, where)
    return {"false_alarms": 1 - table[False].mean(), "missed_faults": 1 - table[True].mean(),
            "score": score(table), "all_windows": (alarm == windows["fault"])[where].mean(),
            "fault_types_equal": table[True].groupby("event").mean().mean()}


def range_by_wells(before: pd.Series, after: pd.Series, draws: int = 3000) -> dict[str, np.ndarray]:
    """Estimate how much score and gain depend on the wells, by drawing the wells again and again."""
    first, second = before.unstack(), after.unstack()

    def total(table: pd.DataFrame) -> float:
        return (np.nanmean(table.loc[False].to_numpy()) + np.nanmean(table.loc[True].to_numpy())) / 2

    rng = np.random.default_rng(SEED)
    chosen = [rng.choice(second.columns, len(second.columns)) for _ in range(draws)]
    scores = np.array([total(second[wells]) for wells in chosen])
    gains = scores - [total(first[wells]) for wells in chosen]
    return {"score": np.percentile(scores, [2.5, 97.5]), "gain": np.percentile(gains, [2.5, 97.5])}


def _train_and_judge(make: Callable[[], Detector], real: pd.DataFrame, simulated: pd.DataFrame,
                     train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Train a fresh detector and return the fault probabilities of the test windows."""
    return make().train(real.iloc[train], simulated).probability(real.iloc[test])


class Evaluator:
    """Judge every window by a detector that did not see the test group of this window."""

    def __init__(self, real: pd.DataFrame, simulated: pd.DataFrame, jobs: int = -1):
        """Store the windows and the number of parallel processes."""
        self.real = real
        self.simulated = simulated
        self.jobs = jobs

    def probabilities(self, plan: TestPlan, make: Callable[[], Detector]) -> pd.Series:
        """Return one fault probability per window. ``make`` creates an untrained detector."""
        splits = plan.splits(self.real)
        found = Parallel(n_jobs=self.jobs)(
            delayed(_train_and_judge)(make, self.real, self.simulated, train, test) for train, test in splits)
        result = np.full(len(self.real), np.nan)
        for (_, test), values in zip(splits, found):
            result[test] = values
        return pd.Series(result, index=self.real.index)

    def judge(self, plan: TestPlan, make: Callable[[], Detector]) -> pd.DataFrame:
        """Return probability, limit and alarm of every window."""
        probability = self.probabilities(plan, make)
        limit = make().limits(probability, self.real)
        return pd.DataFrame({"probability": probability, "alarm_limit": limit, "alarm": probability > limit})
